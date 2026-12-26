"""GSPO sequence-level clipping, PACE staleness control, and LoRAFusion FFD bin-packing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from trusttune_rl.types import TrajectoryRecord


def compute_group_advantages(rewards: Sequence[float], floor_std: float = 1.0) -> List[float]:
    """Compute zero-mean group-relative advantages (GSPO / Dr.GRPO unbiased scaling)."""
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    denom = max(math.sqrt(var_r), floor_std)
    return [(r - mean_r) / denom for r in rewards]


def gspo_sequence_importance_ratio(
    current_logprobs: Sequence[float],
    behavior_logprobs: Sequence[float],
) -> float:
    """Compute length-normalized GSPO sequence importance ratio (arXiv:2507.18071).

    rho_seq = exp( (1 / |y|) * sum_t (log pi_theta(y_t) - log pi_behav(y_t)) )
    """
    n = min(len(current_logprobs), len(behavior_logprobs))
    if n == 0:
        return 1.0
    mean_log_ratio = sum(float(c) - float(b) for c, b in zip(current_logprobs[:n], behavior_logprobs[:n])) / n
    clamped = max(-10.0, min(10.0, mean_log_ratio))
    return float(math.exp(clamped))


def gspo_clipped_surrogate_loss(
    current_logprobs: Sequence[float],
    behavior_logprobs: Sequence[float],
    prox_logprobs: Sequence[float],
    advantage: float,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_beta: float = 0.02,
    use_sequence_clip: bool = True,
) -> Tuple[float, Dict[str, float]]:
    """Compute GSPO (or token-GRPO) clipped surrogate objective + k3 non-negative KL penalty."""
    n = min(len(current_logprobs), len(behavior_logprobs))
    if n == 0:
        return 0.0, {"ratio": 1.0, "kl_k3": 0.0, "clipped": 0.0}

    if use_sequence_clip:
        rho = gspo_sequence_importance_ratio(current_logprobs, behavior_logprobs)
        rho_clipped = max(1.0 - clip_low, min(1.0 + clip_high, rho))
        surr1 = rho * advantage
        surr2 = rho_clipped * advantage
        policy_obj = min(surr1, surr2)
        clipped_frac = 1.0 if abs(rho - rho_clipped) > 1e-8 else 0.0
    else:
        # Unstabilized token-level GRPO comparison baseline
        objs: List[float] = []
        clipped_cnt = 0
        ratios: List[float] = []
        for c, b in zip(current_logprobs[:n], behavior_logprobs[:n]):
            r_t = math.exp(max(-10.0, min(10.0, float(c) - float(b))))
            r_c = max(1.0 - clip_low, min(1.0 + clip_high, r_t))
            ratios.append(r_t)
            if abs(r_t - r_c) > 1e-8:
                clipped_cnt += 1
            objs.append(min(r_t * advantage, r_c * advantage))
        policy_obj = sum(objs) / n
        rho = sum(ratios) / n
        clipped_frac = clipped_cnt / n

    # Non-negative k3 KL penalty against proximal anchor (or behavior policy)
    ref_lps = prox_logprobs if len(prox_logprobs) >= n else behavior_logprobs
    k3_terms: List[float] = []
    for c, r in zip(current_logprobs[:n], ref_lps[:n]):
        log_r = max(-10.0, min(10.0, float(r) - float(c)))
        ratio_r = math.exp(log_r)
        k3_terms.append(max(0.0, (ratio_r - 1.0) - log_r))
    kl_k3 = sum(k3_terms) / n

    loss = -policy_obj + kl_beta * kl_k3
    return float(loss), {"ratio": float(rho), "kl_k3": float(kl_k3), "clipped": float(clipped_frac)}


@dataclass
class PACEStats:
    """PACE staleness controller summary for one training step."""

    accepted: int
    evicted_hard_cap: int
    evicted_budget: int
    mean_s_eff: float
    max_s_eff: float
    occupancy_ratio: float


class PACEStalenessController:
    """PACE (arXiv:2609.36830) decomposed staleness scoring & adaptive eviction."""

    def __init__(
        self,
        hard_cap: float = 6.0,
        decay: float = 0.85,
        reject_alpha: float = 0.60,
        max_queue_capacity: int = 36,
    ) -> None:
        self.hard_cap = hard_cap
        self.decay = decay
        self.reject_alpha = reject_alpha
        self.max_queue_capacity = max(1, max_queue_capacity)

    def filter_batch(
        self,
        candidates: Sequence[TrajectoryRecord],
        current_versions: Dict[str, int],
        current_step: int,
        use_pace: bool = True,
    ) -> Tuple[List[TrajectoryRecord], PACEStats]:
        """Score S_gen, S_wait, and S_eff and evict excessively stale trajectories."""
        if not candidates:
            return [], PACEStats(0, 0, 0, 0.0, 0.0, 0.0)

        occupancy = min(1.0, len(candidates) / float(self.max_queue_capacity))
        adaptive_cap = self.hard_cap * max(0.25, 1.0 - self.reject_alpha * occupancy)

        accepted: List[TrajectoryRecord] = []
        evicted_hard = 0
        evicted_budget = 0
        s_effs: List[float] = []

        for traj in candidates:
            cur_v = current_versions.get(traj.tenant_id, traj.policy_version)
            s_gen = max(0.0, float(cur_v - traj.policy_version))
            s_wait = max(0.0, float(current_step - int(traj.enqueued_at)) * 0.35)
            s_eff = self.decay * s_gen + s_wait
            traj.staleness_gen = round(s_gen, 4)
            traj.staleness_wait = round(s_wait, 4)
            traj.staleness_eff = round(s_eff, 4)

            if use_pace:
                if s_eff > self.hard_cap:
                    evicted_hard += 1
                    continue
                if s_eff > adaptive_cap and len(accepted) >= 3:
                    evicted_budget += 1
                    continue

            accepted.append(traj)
            s_effs.append(s_eff)

        mean_s = (sum(s_effs) / len(s_effs)) if s_effs else 0.0
        max_s = max(s_effs) if s_effs else 0.0
        return accepted, PACEStats(
            accepted=len(accepted),
            evicted_hard_cap=evicted_hard,
            evicted_budget=evicted_budget,
            mean_s_eff=round(mean_s, 4),
            max_s_eff=round(max_s, 4),
            occupancy_ratio=round(occupancy, 4),
        )


@dataclass
class PackingMetrics:
    """LoRAFusion sequence bin-packing efficiency metrics."""

    microbatches: List[List[TrajectoryRecord]]
    adapter_switches: int
    packed_padding_waste_pct: float
    naive_padding_waste_pct: float


def _traj_token_len(traj: TrajectoryRecord) -> int:
    return max(32, traj.prompt_tokens + traj.completion_tokens)


def pack_trajectories_lorafusion(
    trajectories: Sequence[TrajectoryRecord],
    max_tokens_per_microbatch: int = 1536,
    use_lorafusion: bool = True,
) -> PackingMetrics:
    """LoRAFusion (arXiv:2510.00206) tenant-grouped First-Fit Decreasing sequence bin-packing."""
    if not trajectories:
        return PackingMetrics([], 0, 0.0, 0.0)

    lengths = [_traj_token_len(t) for t in trajectories]
    naive_max = max(lengths)
    naive_total = naive_max * len(lengths)
    raw_tokens = sum(lengths)
    naive_waste = 100.0 * max(0, naive_total - raw_tokens) / max(1, naive_total)

    if not use_lorafusion:
        # Unpacked interleaved order: higher padding waste + frequent adapter switches
        batches: List[List[TrajectoryRecord]] = []
        cur: List[TrajectoryRecord] = []
        cur_tokens = 0
        for traj in trajectories:
            tlen = _traj_token_len(traj)
            if cur and cur_tokens + tlen > max_tokens_per_microbatch:
                batches.append(cur)
                cur = [traj]
                cur_tokens = tlen
            else:
                cur.append(traj)
                cur_tokens += tlen
        if cur:
            batches.append(cur)

        switches = 0
        prev_tid = None
        for b in batches:
            for item in b:
                if prev_tid is not None and item.tenant_id != prev_tid:
                    switches += 1
                prev_tid = item.tenant_id
        # Simulate padded batch waste when ungrouped sequences pad to batch max
        packed_alloc = sum(max(_traj_token_len(x) for x in b) * len(b) for b in batches)
        unpacked_waste = 100.0 * max(0, packed_alloc - raw_tokens) / max(1, packed_alloc)
        return PackingMetrics(
            microbatches=batches,
            adapter_switches=switches,
            packed_padding_waste_pct=round(unpacked_waste, 2),
            naive_padding_waste_pct=round(naive_waste, 2),
        )

    # Tenant-grouped First-Fit Decreasing (FFD)
    by_tenant: Dict[str, List[TrajectoryRecord]] = {}
    for traj in trajectories:
        by_tenant.setdefault(traj.tenant_id, []).append(traj)

    batches = []
    for tid in sorted(by_tenant.keys()):
        items = sorted(by_tenant[tid], key=_traj_token_len, reverse=True)
        tenant_bins: List[List[TrajectoryRecord]] = []
        bin_loads: List[int] = []
        for item in items:
            tlen = _traj_token_len(item)
            placed = False
            for idx, load in enumerate(bin_loads):
                if load + tlen <= max_tokens_per_microbatch:
                    tenant_bins[idx].append(item)
                    bin_loads[idx] += tlen
                    placed = True
                    break
            if not placed:
                tenant_bins.append([item])
                bin_loads.append(tlen)
        batches.extend(tenant_bins)

    switches = 0
    prev_tid = None
    for b in batches:
        tid = b[0].tenant_id
        if prev_tid is not None and tid != prev_tid:
            switches += 1
        prev_tid = tid

    # Packed causal microbatches share packed buffer overhead (minor remainder padding only)
    packed_alloc = sum(min(max_tokens_per_microbatch, sum(_traj_token_len(x) for x in b) + 16 * len(b)) for b in batches)
    packed_waste = 100.0 * max(0, packed_alloc - raw_tokens) / max(1, packed_alloc)
    return PackingMetrics(
        microbatches=batches,
        adapter_switches=switches,
        packed_padding_waste_pct=round(packed_waste, 2),
        naive_padding_waste_pct=round(naive_waste, 2),
    )
