"""Policy optimization losses & depth-stratified turn credit (AReaL + REINFORCE-K + Dr.GRPO)."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from async_lora_rft.config import ArmConfig
from async_lora_rft.schemas import TrajectoryRecord

try:
    import torch
except ImportError:  # pragma: no cover - optional on zero-GPU local laptops
    torch = None  # type: ignore[assignment]


@dataclass
class LossMetrics:
    """Scalar loss and stability diagnostics returned per optimization step."""

    total_loss: float
    policy_loss: float
    kl_penalty: float
    mean_is_ratio: float
    max_is_ratio: float
    clipped_fraction: float
    mean_advantage: float


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 1.0
    m = sum(values) / len(values)
    var = sum((v - m) ** 2 for v in values) / max(1, len(values))
    return m, math.sqrt(var)


def compute_turn_advantages(
    trajectories: list[TrajectoryRecord],
    arm: ArmConfig,
    gamma: float = 0.95,
    zero_success_dampen: float = 0.5,
) -> dict[str, list[float]]:
    """Compute per-turn advantages per trajectory_id.

    - Standard episode GRPO broadcasts normalized terminal outcome equally across turns.
    - Dr.GRPO avoids dividing by per-group std (preventing length/variance distortion).
    - Depth-stratified credit compares Turn t strictly against peers at depth t so early
      discovery turns (+0.15) are never penalized relative to final solve turns (+0.30).
    """
    if not trajectories:
        return {}

    groups: dict[str, list[TrajectoryRecord]] = defaultdict(list)
    for traj in trajectories:
        groups[traj.group_id].append(traj)

    ep_adv_map: dict[str, float] = {}
    group_has_success: dict[str, bool] = {}

    for gid, items in groups.items():
        scores = [
            t.final_outcome + (0.20 * t.mean_compliance if not arm.use_depth_credit else 0.0)
            for t in items
        ]
        mean_s, std_s = _mean_std(scores)
        has_succ = any(t.final_outcome > 0.5 for t in items)
        group_has_success[gid] = has_succ
        for traj, sc in zip(items, scores):
            if arm.use_dr_grpo_norm:
                adv = sc - mean_s
            else:
                adv = (sc - mean_s) / (std_s + 1e-4)
            if not has_succ and arm.use_depth_credit:
                adv *= zero_success_dampen
            ep_adv_map[traj.episode_id] = adv

    if not arm.use_depth_credit:
        return {t.episode_id: [ep_adv_map[t.episode_id]] * len(t.turns) for t in trajectories}

    # Compute RTG and raw turn reward per turn, grouped by (group_id, turn_idx).
    rtg_by_ep: dict[str, list[float]] = {}
    depth_rtg_bucket: dict[tuple[str, int], list[float]] = defaultdict(list)
    depth_rew_bucket: dict[tuple[str, int], list[float]] = defaultdict(list)

    for traj in trajectories:
        T = len(traj.turns)
        rtgs = [0.0] * T
        running = traj.final_outcome
        for t_idx in range(T - 1, -1, -1):
            running = traj.turns[t_idx].turn_reward + gamma * running
            rtgs[t_idx] = running
            depth_rtg_bucket[(traj.group_id, t_idx)].append(running)
            depth_rew_bucket[(traj.group_id, t_idx)].append(traj.turns[t_idx].turn_reward)
        rtg_by_ep[traj.episode_id] = rtgs

    rtg_stats = {k: _mean_std(v) for k, v in depth_rtg_bucket.items()}
    rew_stats = {k: _mean_std(v) for k, v in depth_rew_bucket.items()}

    out: dict[str, list[float]] = {}
    for traj in trajectories:
        gid = traj.group_id
        damp = 1.0 if group_has_success[gid] else zero_success_dampen
        ep_adv = ep_adv_map[traj.episode_id]
        rtgs = rtg_by_ep[traj.episode_id]
        turn_advs: list[float] = []
        for t_idx, turn in enumerate(traj.turns):
            m_rtg, s_rtg = rtg_stats[(gid, t_idx)]
            m_rew, s_rew = rew_stats[(gid, t_idx)]
            if arm.use_dr_grpo_norm:
                norm_rtg = (rtgs[t_idx] - m_rtg) * damp
                norm_rew = (turn.turn_reward - m_rew) * damp
            else:
                norm_rtg = ((rtgs[t_idx] - m_rtg) / (s_rtg + 1e-4)) * damp
                norm_rew = ((turn.turn_reward - m_rew) / (s_rew + 1e-4)) * damp
            blended = 0.25 * ep_adv + 0.75 * (0.60 * norm_rtg + 0.40 * norm_rew)
            turn_advs.append(round(blended, 6))
        out[traj.episode_id] = turn_advs
    return out


def compute_scalar_policy_loss(
    logp_curr: list[float],
    logp_behav: list[float],
    logp_prox: list[float],
    advantages: list[float],
    arm: ArmConfig,
) -> LossMetrics:
    """Pure-Python scalar/turn loss & KL-IS diagnostics (zero-GPU compatible)."""
    n = len(logp_curr)
    if n == 0:
        return LossMetrics(0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)

    policy_losses: list[float] = []
    kl_terms: list[float] = []
    is_ratios: list[float] = []
    clipped_hits = 0

    for lp_c, lp_b, lp_p, adv in zip(logp_curr, logp_behav, logp_prox, advantages):
        delta_behav = max(-10.0, min(10.0, lp_c - lp_b))
        ratio_behav = math.exp(delta_behav)
        is_ratios.append(ratio_behav)

        if arm.loss_type == "grpo_clip":
            # Coupled PPO/GRPO: trust region anchored directly at behavior policy.
            clipped_r = max(1.0 - arm.clip_eps, min(1.0 + arm.clip_eps, ratio_behav))
            if abs(clipped_r - ratio_behav) > 1e-9:
                clipped_hits += 1
            surr1 = ratio_behav * adv
            surr2 = clipped_r * adv
            policy_losses.append(-min(surr1, surr2))
            kl_terms.append(0.0)
        elif arm.loss_type == "areal_decoupled":
            # AReaL decoupled objective: u = pi_prox / pi_behav corrects behavior lag,
            # while trust-region clipping constrains pi_theta / pi_prox.
            delta_prox = max(-10.0, min(10.0, lp_c - lp_p))
            ratio_prox = math.exp(delta_prox)
            clipped_prox = max(1.0 - arm.clip_eps, min(1.0 + arm.clip_eps, ratio_prox))
            if abs(clipped_prox - ratio_prox) > 1e-9:
                clipped_hits += 1
            prox_over_behav = max(arm.is_ratio_min, min(arm.is_ratio_max, ratio_behav / max(1e-6, ratio_prox)))
            surr1 = prox_over_behav * ratio_prox * adv
            surr2 = prox_over_behav * clipped_prox * adv
            policy_losses.append(-min(surr1, surr2))
            # k3 KL against behavior logprobs: r - 1 - log(r) >= 0
            kl_k3 = max(0.0, ratio_behav - 1.0 - delta_behav)
            kl_terms.append(arm.kl_beta * kl_k3)
        else:
            # REINFORCE-K: bounded importance-weighted gradient + explicit k3 KL regularizer.
            bounded_rho = max(arm.is_ratio_min, min(arm.is_ratio_max, ratio_behav))
            if abs(bounded_rho - ratio_behav) > 1e-9:
                clipped_hits += 1
            policy_losses.append(-bounded_rho * adv * lp_c)
            kl_k3 = max(0.0, ratio_behav - 1.0 - delta_behav)
            kl_terms.append(arm.kl_beta * kl_k3)

    p_loss = sum(policy_losses) / n
    k_loss = sum(kl_terms) / n
    return LossMetrics(
        total_loss=round(p_loss + k_loss, 6),
        policy_loss=round(p_loss, 6),
        kl_penalty=round(k_loss, 6),
        mean_is_ratio=round(sum(is_ratios) / n, 6),
        max_is_ratio=round(max(is_ratios), 6),
        clipped_fraction=round(clipped_hits / n, 4),
        mean_advantage=round(sum(advantages) / n, 6),
    )


def compute_torch_policy_loss(
    logp_curr: Any,
    logp_behav: Any,
    logp_prox: Any,
    advantages: Any,
    response_mask: Any,
    arm: ArmConfig,
    dr_grpo_normalizer: float = 64.0,
) -> tuple[Any, LossMetrics]:
    """Differentiable PyTorch policy loss supporting GRPO, AReaL, and REINFORCE-K."""
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for compute_torch_policy_loss")

    mask = response_mask.float()
    denom = dr_grpo_normalizer if arm.use_dr_grpo_norm else mask.sum().clamp(min=1.0)

    delta_behav = (logp_curr - logp_behav).clamp(-10.0, 10.0)
    ratio_behav = torch.exp(delta_behav)

    if arm.loss_type == "grpo_clip":
        clipped = torch.clamp(ratio_behav, 1.0 - arm.clip_eps, 1.0 + arm.clip_eps)
        surr = torch.minimum(ratio_behav * advantages, clipped * advantages)
        policy_loss = -(surr * mask).sum() / denom
        kl_loss = torch.zeros((), device=logp_curr.device, dtype=logp_curr.dtype)
        clipped_frac = (((clipped - ratio_behav).abs() > 1e-6) & (mask > 0)).float().mean()
    elif arm.loss_type == "areal_decoupled":
        delta_prox = (logp_curr - logp_prox).clamp(-10.0, 10.0)
        ratio_prox = torch.exp(delta_prox)
        clipped_prox = torch.clamp(ratio_prox, 1.0 - arm.clip_eps, 1.0 + arm.clip_eps)
        # Exact AReaL decoupled weighting: u = (pi_prox / pi_behav).detach() = (ratio_behav / ratio_prox).detach()
        prox_over_behav = torch.clamp((ratio_behav / ratio_prox.clamp(min=1e-6)).detach(), arm.is_ratio_min, arm.is_ratio_max)
        surr1 = prox_over_behav * ratio_prox * advantages
        surr2 = prox_over_behav * clipped_prox * advantages
        policy_loss = -(torch.minimum(surr1, surr2) * mask).sum() / denom
        kl_k3 = (ratio_behav.clamp(max=20.0) - 1.0 - delta_behav).clamp(min=0.0, max=10.0)
        kl_loss = arm.kl_beta * (kl_k3 * mask).sum() / mask.sum().clamp(min=1.0)
        clipped_frac = (((clipped_prox - ratio_prox).abs() > 1e-6) & (mask > 0)).float().mean()
    else:
        # REINFORCE-K: stop-grad IS weighting + k3 KL regularizer against behavior policy q.
        rho_sg = torch.clamp(ratio_behav.detach(), arm.is_ratio_min, arm.is_ratio_max)
        policy_loss = -(rho_sg * advantages * logp_curr * mask).sum() / denom
        kl_k3 = (ratio_behav.clamp(max=20.0) - 1.0 - delta_behav).clamp(min=0.0, max=10.0)
        kl_loss = arm.kl_beta * (kl_k3 * mask).sum() / mask.sum().clamp(min=1.0)
        clipped_frac = (((rho_sg - ratio_behav).abs() > 1e-6) & (mask > 0)).float().mean()

    total_loss = policy_loss + kl_loss
    valid_ratios = ratio_behav.detach()[mask > 0]
    metrics = LossMetrics(
        total_loss=float(total_loss.detach().item()),
        policy_loss=float(policy_loss.detach().item()),
        kl_penalty=float(kl_loss.detach().item()),
        mean_is_ratio=float(valid_ratios.mean().item()) if valid_ratios.numel() else 1.0,
        max_is_ratio=float(valid_ratios.max().item()) if valid_ratios.numel() else 1.0,
        clipped_fraction=float(clipped_frac.detach().item()),
        mean_advantage=float(advantages[mask > 0].mean().item()) if (mask > 0).any() else 0.0,
    )
    return total_loss, metrics
