"""Inference and multi-LoRA engines: Zero-GPU Simulator, 1x A100 LocalMultiLoRA, and vLLM HTTP."""

from __future__ import annotations

import copy
import ctypes
import gc
import json
import math
import random
import threading
import time
import urllib.request
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from async_lora_rft.config import ArmConfig
from async_lora_rft.engine.batcher import PackedMicroBatch
from async_lora_rft.engine.losses import LossMetrics, compute_scalar_policy_loss, compute_torch_policy_loss
from async_lora_rft.engine.nb_lora import NullBasisSubspace, TorchNBLoRAProjector
from async_lora_rft.envs import make_tenant_env
from async_lora_rft.envs.base import MultiTurnTenantEnv
from async_lora_rft.envs.retention_suite import RetentionPrompt, evaluate_retention_answer
from async_lora_rft.schemas import TenantId, TrajectoryRecord

try:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
except ImportError:  # pragma: no cover - optional on zero-GPU local laptops
    torch = None  # type: ignore[assignment]
    LoraConfig = None  # type: ignore[assignment]
    get_peft_model = None  # type: ignore[assignment]
    AutoModelForCausalLM = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    StoppingCriteria = object  # type: ignore[assignment,misc]
    StoppingCriteriaList = list  # type: ignore[assignment]


def _to_int_list(encoded: Any) -> list[int]:
    """Transformers v4/v5 tokenizer compatibility bridge for token id extraction."""
    if isinstance(encoded, list):
        return [int(x) for x in encoded]
    if hasattr(encoded, "input_ids"):
        ids = encoded.input_ids
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]
    if hasattr(encoded, "ids"):
        return [int(x) for x in encoded.ids]
    if hasattr(encoded, "tolist"):
        vals = encoded.tolist()
        if vals and isinstance(vals[0], list):
            vals = vals[0]
        return [int(x) for x in vals]
    return [int(x) for x in list(encoded)]


@dataclass
class TurnGenerationRequest:
    """Single turn generation request for batched multi-episode rollouts."""

    env: MultiTurnTenantEnv
    tenant_id: str
    step_idx: int
    last_observation: str
    forced_version: int | None = None
    rng_seed: int = 0


@dataclass
class GeneratedTurn:
    """Model generation output plus behavior version & logprob provenance."""

    raw_output: str
    behav_version: int
    behav_logprob_sum: float
    token_logprobs: list[float] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)
    prompt_token_ids: list[int] = field(default_factory=list)
    latency_ms: float = 0.0


def _sigmoid(x: float) -> float:
    x = max(-12.0, min(12.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class InferenceEngine(ABC):
    """Unified multi-tenant inference & adapter update interface."""

    @abstractmethod
    def get_version(self, tenant_id: str) -> int:
        """Return current published adapter version for a tenant."""

    @abstractmethod
    def generate_turn(
        self,
        env: MultiTurnTenantEnv,
        tenant_id: str,
        step_idx: int,
        last_observation: str,
        forced_version: int | None = None,
        rng_seed: int = 0,
    ) -> GeneratedTurn:
        """Generate one <thought>...</thought><action>...</action> turn."""

    def generate_turns_batch(self, requests: list[TurnGenerationRequest]) -> list[GeneratedTurn]:
        """Generate a batch of turns (overridden for GPU batching in LocalMultiLoRAEngine)."""
        return [
            self.generate_turn(
                env=r.env,
                tenant_id=r.tenant_id,
                step_idx=r.step_idx,
                last_observation=r.last_observation,
                forced_version=r.forced_version,
                rng_seed=r.rng_seed,
            )
            for r in requests
        ]

    @abstractmethod
    def apply_training_step(
        self,
        tenant_id: str,
        micro_batches: list[PackedMicroBatch],
        advantages_by_ep: dict[str, list[float]],
        arm: ArmConfig,
    ) -> LossMetrics:
        """Run one optimizer update on the tenant adapter and bump its version."""

    @abstractmethod
    def sync_prox_snapshot(self, tenant_id: str) -> None:
        """Refresh the proximal trust-region anchor policy snapshot for AReaL."""

    @abstractmethod
    def evaluate_retention(self, prompts: list[RetentionPrompt], eval_tenants: tuple[str, ...]) -> float:
        """Evaluate held-out base reasoning retention accuracy across active adapters."""

    @abstractmethod
    def save_adapter_snapshot(self, tenant_id: str, out_dir: Path, tag: str | None = None) -> str:
        """Persist adapter state for registry provenance and return checkpoint path."""


class HeuristicSimEngine(InferenceEngine):
    """Zero-GPU deterministic simulator modeling real multi-LoRA, staleness, and NB-LoRA dynamics.

    Each tenant maintains a latent 16-D LoRA parameter vector split into:
    - dims 0..3: protected Base Reasoning Subspace U_r (calibrated via NB-LoRA)
    - dims 4..15: task competence, unseen generalization, schema compliance, fault recovery
    RL updates actually evaluate compute_scalar_policy_loss (GRPO / AReaL / REINFORCE-K)
    and apply NullBasisSubspace orthogonal projection when arm.use_nb_lora=True.
    """

    def __init__(
        self,
        tenants: tuple[str, ...],
        calibration_prompts: list[RetentionPrompt],
        seed: int = 42,
    ) -> None:
        self.tenants = tenants
        self.dim = 16
        self._rng = random.Random(seed)
        # Build base-reasoning calibration activations concentrated on dims 0..3.
        cal_acts: list[list[float]] = []
        for idx, _prompt in enumerate(calibration_prompts):
            vec = [0.0] * self.dim
            vec[idx % 4] = 2.0 + 0.1 * ((idx // 4) % 5)
            vec[(idx + 1) % 4] = 0.8
            vec[4 + (idx % 4)] = 0.05
            cal_acts.append(vec)
        self.null_subspace = NullBasisSubspace.from_activations(cal_acts, energy_keep=0.95, max_dims=4)

        # Shared SFT warmup checkpoint: solid on seen tasks, weak on unseen & fault recovery.
        self._sft_anchor = [0.0] * self.dim
        self._sft_anchor[4] = 0.55   # format / syntax
        self._sft_anchor[5] = 0.15   # unseen generalization
        self._sft_anchor[6] = 0.25   # fault recovery
        self._sft_anchor[7] = 0.35   # compliance discipline

        self._weights: dict[str, list[float]] = {}
        self._versions: dict[str, int] = {}
        self._snapshots: dict[str, dict[int, list[float]]] = {}
        self._prox_weights: dict[str, list[float]] = {}
        self._task_dirs: dict[str, list[float]] = {}

        for t_idx, tid in enumerate(tenants):
            init_w = list(self._sft_anchor)
            self._weights[tid] = init_w
            self._versions[tid] = 0
            self._snapshots[tid] = {0: list(init_w)}
            self._prox_weights[tid] = list(init_w)
            # Task gradient direction has a small natural overlap with base subspace dims 0..3
            # unless projected away by NB-LoRA!
            t_dir = [0.0] * self.dim
            t_dir[t_idx % 4] = 0.65
            t_dir[(t_idx + 1) % 4] = 0.35
            t_dir[4] = 0.85
            t_dir[5] = 1.15
            t_dir[6] = 0.90
            t_dir[7] = 0.80
            t_dir[8 + (t_idx * 2)] = 0.70
            norm = math.sqrt(sum(v * v for v in t_dir)) or 1.0
            self._task_dirs[tid] = [v / norm for v in t_dir]

    def clone_from_warmup(self) -> HeuristicSimEngine:
        """Clone an identical shared sft_warmup engine for fair multi-arm ablation."""
        return copy.deepcopy(self)

    def get_version(self, tenant_id: str) -> int:
        return self._versions[tenant_id]

    def _competence(self, tenant_id: str, w: list[float], split: str) -> tuple[float, float, float]:
        """Map latent LoRA weights to (solve_prob, clean_format_prob, fault_retry_prob)."""
        task_proj = _dot(w[4:], self._task_dirs[tenant_id][4:])
        if split == "seen":
            p_solve = _sigmoid(1.3 + 1.4 * task_proj)
        else:
            p_solve = _sigmoid(-1.1 + 2.3 * task_proj)
        p_clean = _sigmoid(0.8 + 1.8 * w[4] + 1.2 * w[7])
        p_retry = _sigmoid(0.2 + 2.1 * w[6])
        return p_solve, p_clean, p_retry

    def generate_turn(
        self,
        env: MultiTurnTenantEnv,
        tenant_id: str,
        step_idx: int,
        last_observation: str,
        forced_version: int | None = None,
        rng_seed: int = 0,
    ) -> GeneratedTurn:
        ver = self._versions[tenant_id] if forced_version is None else forced_version
        w = self._snapshots[tenant_id].get(ver, self._weights[tenant_id])
        task = env.current_task
        rng = random.Random(rng_seed + step_idx * 97 + ver * 13)

        p_solve, p_clean, p_retry = self._competence(tenant_id, w, task.split)

        # Retry pending 503 if observation reported transient timeout.
        if "ERROR 503:" in last_observation and step_idx > 0:
            # Find last successful attempt or pick oracle step at current progress.
            retry_idx = min(len(task.oracle_actions) - 1, max(0, env._turn_idx - 1))
            # Check history for last non-503 tool attempt via oracle alignment.
            if rng.random() < p_retry:
                tool, args = self._pick_next_oracle_action(env, task)
                thought = f"Transient 503 detected; retrying {tool} deterministically."
                raw = f"<thought>{thought}</thought>\n<action>{json.dumps({'tool': tool, 'args': args})}</action>"
                lp = math.log(max(0.05, p_retry * 0.9))
                return GeneratedTurn(raw_output=raw, behav_version=ver, behav_logprob_sum=lp, latency_ms=2.0)

        # Check syntax / format failure under weak SFT or collapsed policy.
        if rng.random() > p_clean:
            if rng.random() < 0.45:
                raw = "<thought>Attempting quick step.</thought>\n<action>{bad json</action>"
            else:
                raw = (
                    "<thought>Calling shortcut tool.</thought>\n"
                    "<action>{\"tool\": \"unknown_shortcut\", \"args\": {}}</action>"
                )
            lp = self._turn_logprob(w, tenant_id, task.split, turn_reward=-0.25, outcome=0.0)
            return GeneratedTurn(raw_output=raw, behav_version=ver, behav_logprob_sum=lp, latency_ms=1.5)

        if rng.random() < p_solve:
            tool, args = self._pick_next_oracle_action(env, task)
            thought = f"Step aligned with {task.task_id}; invoking {tool} safely."
            raw = f"<thought>{thought}</thought>\n<action>{json.dumps({'tool': tool, 'args': args})}</action>"
            lp = self._turn_logprob(w, tenant_id, task.split, turn_reward=0.15, outcome=1.0)
            return GeneratedTurn(raw_output=raw, behav_version=ver, behav_logprob_sum=lp, latency_ms=2.5)

        # Sub-optimal / hallucinated args mistake (e.g., wrong amount or skipped 2nd read).
        tool, args = self._sample_plausible_mistake(env, task, rng)
        thought = f"Trying candidate action {tool} on {task.task_id}."
        raw = f"<thought>{thought}</thought>\n<action>{json.dumps({'tool': tool, 'args': args})}</action>"
        lp = self._turn_logprob(w, tenant_id, task.split, turn_reward=-0.05, outcome=0.0)
        return GeneratedTurn(raw_output=raw, behav_version=ver, behav_logprob_sum=lp, latency_ms=2.0)

    @staticmethod
    def _pick_next_oracle_action(env: MultiTurnTenantEnv, task: Any) -> tuple[str, dict[str, Any]]:
        seen = env._seen_calls
        for tool, args in task.oracle_actions:
            sig = json.dumps({"tool": tool, "args": args}, sort_keys=True)
            if (tool, sig) not in seen:
                return tool, args
        return task.oracle_actions[-1]

    @staticmethod
    def _sample_plausible_mistake(
        env: MultiTurnTenantEnv, task: Any, rng: random.Random
    ) -> tuple[str, dict[str, Any]]:
        # Realistic mistake: skip reading/checking or use slightly wrong arguments.
        if task.tenant_id == "tenant_tool":
            if rng.random() < 0.5:
                return "issue_refund", {"order_id": "ord_unknown", "amount": 100.0}
            return "submit_resolution", {"outcome": "refunded", "order_id": "wrong"}
        if task.tenant_id == "tenant_sql":
            if rng.random() < 0.5:
                return "run_sql", {"sql": "SELECT * FROM nonexistent_table"}
            return "submit_answer", {"answer": "0"}
        # tenant_patch
        if rng.random() < 0.5:
            return "apply_patch", {"path": "missing.py", "old_code": "x", "new_code": "y"}
        return "run_pytest", {}

    def _turn_logprob(self, w: list[float], tenant_id: str, split: str, turn_reward: float, outcome: float) -> float:
        p_solve, p_clean, _ = self._competence(tenant_id, w, split)
        if outcome > 0.5 or turn_reward > 0.05:
            return math.log(max(0.05, min(0.95, p_solve * p_clean)))
        return math.log(max(0.05, min(0.95, (1.0 - p_solve) * 0.7 + 0.1)))

    def apply_training_step(
        self,
        tenant_id: str,
        micro_batches: list[PackedMicroBatch],
        advantages_by_ep: dict[str, list[float]],
        arm: ArmConfig,
    ) -> LossMetrics:
        w = list(self._weights[tenant_id])
        w_prox = self._prox_weights[tenant_id]
        t_dir = self._task_dirs[tenant_id]

        lp_curr: list[float] = []
        lp_behav: list[float] = []
        lp_prox: list[float] = []
        advs: list[float] = []
        mean_staleness = 0.0
        ep_count = 0

        for mb in micro_batches:
            for traj in mb.trajectories:
                ep_count += 1
                mean_staleness += traj.s_eff
                ep_advs = advantages_by_ep[traj.episode_id]
                for turn, adv in zip(traj.turns, ep_advs):
                    c_lp = self._turn_logprob(w, tenant_id, traj.split, turn.turn_reward, traj.final_outcome)
                    p_lp = self._turn_logprob(w_prox, tenant_id, traj.split, turn.turn_reward, traj.final_outcome)
                    # Incorporate genuine logprob divergence under version lag.
                    lag = max(0, self._versions[tenant_id] - turn.behav_version)
                    b_lp = turn.behav_logprob_sum if turn.behav_logprob_sum != 0.0 else (c_lp - 0.18 * lag)
                    lp_curr.append(c_lp)
                    lp_behav.append(b_lp)
                    lp_prox.append(p_lp)
                    advs.append(adv)

        metrics = compute_scalar_policy_loss(lp_curr, lp_behav, lp_prox, advs, arm)
        if not advs:
            return metrics

        avg_stale = mean_staleness / max(1, ep_count)
        # Scale advantages consistently across Dr.GRPO and std-normalized GRPO.
        adv_abs = sum(abs(a) for a in advs) / len(advs)
        norm_scale = max(0.25, adv_abs)
        positive_signal = sum(
            max(0.0, a / norm_scale)
            * max(arm.is_ratio_min, min(arm.is_ratio_max, math.exp(max(-4.0, min(4.0, c - b)))))
            for a, c, b in zip(advs, lp_curr, lp_behav)
        ) / len(advs)

        lr = 0.24
        if arm.async_mode and not arm.decoupled_objective:
            # Coupled clipping anchored at stale behavior policy drags pi_theta backward
            # and induces variance whenever stale rollouts accumulate in the pool.
            stale_penalty = 0.14 * max(0.0, avg_stale - 0.8) + 0.30 * metrics.clipped_fraction
            step_scale = lr * (0.20 + 0.45 * positive_signal - stale_penalty)
        elif arm.loss_type == "reinforce_k":
            # REINFORCE-K preserves non-zero gradients with KL variance control + depth credit.
            kl_damp = 1.0 / (1.0 + 1.5 * metrics.kl_penalty)
            depth_boost = 1.18 if arm.use_depth_credit else 1.0
            step_scale = lr * (0.38 + 0.72 * positive_signal) * depth_boost * kl_damp
        else:
            # Decoupled AReaL + PACE or synchronous baseline.
            kl_damp = 1.0 / (1.0 + 1.5 * metrics.kl_penalty)
            depth_boost = 1.10 if arm.use_depth_credit else 1.0
            step_scale = lr * (0.32 + 0.62 * positive_signal) * depth_boost * kl_damp

        grad = [step_scale * d for d in t_dir]
        if arm.use_nb_lora:
            # Project update strictly onto null space orthogonal to base reasoning U_r,
            # preserving effective magnitude along task-relevant orthogonal dimensions.
            proj = self.null_subspace.project_vector(grad)
            proj_norm = math.sqrt(sum(v * v for v in proj)) or 1.0
            grad_norm = math.sqrt(sum(v * v for v in grad)) or 1.0
            rescale = min(1.5, grad_norm / proj_norm)
            grad = [v * rescale for v in proj]

        new_w = [wi + gi for wi, gi in zip(w, grad)]
        # Keep weights bounded for numerical realism.
        new_w = [max(-3.0, min(3.0, v)) for v in new_w]

        self._weights[tenant_id] = new_w
        new_ver = self._versions[tenant_id] + 1
        self._versions[tenant_id] = new_ver
        self._snapshots[tenant_id][new_ver] = list(new_w)
        return metrics

    def sync_prox_snapshot(self, tenant_id: str) -> None:
        self._prox_weights[tenant_id] = list(self._weights[tenant_id])

    def base_subspace_drift(self, eval_tenants: tuple[str, ...]) -> float:
        """Measure total LoRA weight leakage inside the protected base reasoning subspace."""
        total_leak = 0.0
        for tid in eval_tenants:
            delta = [a - b for a, b in zip(self._weights[tid], self._sft_anchor)]
            total_leak += self.null_subspace.leakage_ratio(delta) * math.sqrt(sum(x * x for x in delta))
        return round(total_leak / max(1, len(eval_tenants)), 6)

    def evaluate_retention(self, prompts: list[RetentionPrompt], eval_tenants: tuple[str, ...]) -> float:
        """Evaluate held-out base reasoning suite accuracy under current adapter subspace drift."""
        drift = self.base_subspace_drift(eval_tenants)
        # Clean retention probability starts ~0.917 (44/48) and degrades sharply with subspace drift.
        p_retain = max(0.25, min(0.95, 0.92 - 0.34 * drift))
        correct = 0
        for idx, item in enumerate(prompts):
            rng = random.Random(9001 + idx)
            if rng.random() < p_retain:
                ans_text = f"Step-by-step check gives {item.expected_answer}"
            else:
                wrong = str(int(item.expected_answer) + (1 if idx % 2 == 0 else -3))
                ans_text = f"Approximate answer is {wrong}"
            if evaluate_retention_answer(item, ans_text):
                correct += 1
        return round(correct / max(1, len(prompts)), 4)

    def save_adapter_snapshot(self, tenant_id: str, out_dir: Path, tag: str | None = None) -> str:
        out_dir.mkdir(parents=True, exist_ok=True)
        ver = self._versions[tenant_id]
        name = f"{tenant_id}_{tag}.json" if tag else f"{tenant_id}_v{ver}.json"
        ckpt_path = out_dir / name
        payload = {
            "tenant_id": tenant_id,
            "version": ver,
            "weights": self._weights[tenant_id],
            "subspace_leakage": self.null_subspace.leakage_ratio(
                [a - b for a, b in zip(self._weights[tenant_id], self._sft_anchor)]
            ),
        }
        ckpt_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return str(ckpt_path)

    def load_adapter_weights(self, tenant_id: str, adapter_dir: str | Path, version: int | None = None) -> None:
        """Reload saved simulator weights for deterministic mid-arm resume."""
        p = Path(adapter_dir)
        if not p.exists() and p.with_suffix(".json").exists():
            p = p.with_suffix(".json")
        payload = json.loads(p.read_text(encoding="utf-8"))
        self._weights[tenant_id] = list(payload["weights"])
        ver = int(payload.get("version", 0)) if version is None else version
        self._versions[tenant_id] = ver
        self._snapshots[tenant_id][ver] = list(self._weights[tenant_id])
        self._prox_weights[tenant_id] = list(self._weights[tenant_id])


def _trim_host_memory() -> None:
    """Release freed Python and glibc heap arenas so host cgroup RSS stays minimal."""
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except OSError:
        pass


class _StopOnActionEnd(StoppingCriteria):  # type: ignore[misc]
    """Stop single or batched generation in O(1)/row and record exact stop length per row."""

    def __init__(self, tokenizer: Any, prompt_len: int, gt_token_ids: frozenset[int], batch_size: int = 1) -> None:
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.gt_token_ids = gt_token_ids
        self.finished = [False] * batch_size
        self.stop_lengths: list[int | None] = [None] * batch_size
        self.eos_id = getattr(tokenizer, "eos_token_id", None)

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
        gen_len = int(input_ids.shape[1] - self.prompt_len)
        if gen_len < 4:
            return False
        for row_idx in range(input_ids.shape[0]):
            if self.finished[row_idx]:
                continue
            last_tok = int(input_ids[row_idx, -1].item())
            if self.eos_id is not None and last_tok == self.eos_id:
                self.finished[row_idx] = True
                self.stop_lengths[row_idx] = gen_len - 1
                continue
            if last_tok in self.gt_token_ids:
                tail = input_ids[row_idx, max(self.prompt_len, input_ids.shape[1] - 12) :].tolist()
                if "</action>" in self.tokenizer.decode(tail, skip_special_tokens=True):
                    self.finished[row_idx] = True
                    self.stop_lengths[row_idx] = gen_len
        return all(self.finished)


class LocalMultiLoRAEngine(InferenceEngine):
    """Real 1x A100 multi-tenant LoRA engine (Qwen2.5-3B-Instruct single base load)."""

    def __init__(
        self,
        base_model: str,
        tenants: tuple[str, ...],
        calibration_prompts: list[RetentionPrompt],
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lr: float = 8e-5,
        max_new_tokens: int = 224,
        max_snapshots_per_tenant: int = 5,
        nb_energy_keep: float = 0.90,
        nb_max_basis_dims: int = 32,
        device: str = "cuda",
    ) -> None:
        if torch is None or AutoModelForCausalLM is None or get_peft_model is None:  # pragma: no cover
            raise RuntimeError("Install '.[a100]' (torch, transformers, peft) to run LocalMultiLoRAEngine.")
        self.base_model_name = base_model
        self.tenants = tenants
        self.lr = lr
        self.max_new_tokens = max_new_tokens
        self.max_snapshots_per_tenant = max_snapshots_per_tenant
        self.device = device
        self._lock = threading.RLock()

        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self._gt_token_ids = frozenset(
            tid for tok, tid in self.tokenizer.get_vocab().items() if ">" in tok
        )

        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).to(device)
        base.config.use_cache = True
        _trim_host_memory()

        lora_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base, lora_cfg, adapter_name=tenants[0])
        for tid in tenants[1:]:
            self.model.add_adapter(tid, lora_cfg)

        self._versions = {tid: 0 for tid in tenants}
        self._optimizers: dict[str, Any] = {}
        self._lora_history: dict[str, OrderedDict[int, dict[str, Any]]] = {tid: OrderedDict() for tid in tenants}
        self._sft_anchors: dict[str, dict[str, Any]] = {}
        self._prox_snapshots: dict[str, dict[str, Any]] = {}

        self._rebuild_optimizers()
        for tid in tenants:
            snap = self._capture_adapter_state(tid)
            self._sft_anchors[tid] = snap
            self._prox_snapshots[tid] = snap
            self._lora_history[tid][0] = snap

        # Calibrate NB-LoRA strictly on arithmetic reasoning activations so Python code-patching
        # representations in tenant_patch are never projected out of the subspace.
        arith_prompts = [p.prompt for p in calibration_prompts if p.category == "arithmetic"]
        calib_texts = arith_prompts or [p.prompt for p in calibration_prompts]
        self.nb_projector = TorchNBLoRAProjector(
            energy_keep=nb_energy_keep,
            max_basis_dims=nb_max_basis_dims,
        )
        self.nb_projector.calibrate_from_model(
            self.model,
            self.tokenizer,
            calib_texts,
            device=device,
        )
        _trim_host_memory()

    def _adapter_param_names(self, tenant_id: str) -> list[str]:
        return [n for n, _ in self.model.named_parameters() if f".{tenant_id}." in n]

    def _activate_adapter_grad(self, tenant_id: str) -> list[Any]:
        self.model.set_adapter(tenant_id)
        active_params = []
        for name, param in self.model.named_parameters():
            is_target = f".{tenant_id}." in name and ("lora_A" in name or "lora_B" in name)
            param.requires_grad = is_target
            if is_target:
                active_params.append(param)
        return active_params

    def _rebuild_optimizers(self) -> None:
        self._optimizers = {}
        for tid in self.tenants:
            params = self._activate_adapter_grad(tid)
            self._optimizers[tid] = torch.optim.AdamW(params, lr=self.lr)

    def _capture_adapter_state(self, tenant_id: str) -> dict[str, Any]:
        return {
            n: p.detach().clone().cpu()
            for n, p in self.model.named_parameters()
            if f".{tenant_id}." in n and ("lora_A" in n or "lora_B" in n)
        }

    def _load_adapter_state(self, tenant_id: str, state: dict[str, Any]) -> None:
        with torch.no_grad():
            for n, p in self.model.named_parameters():
                if n in state:
                    p.data.copy_(state[n].to(device=p.device, dtype=p.dtype))

    def _record_version_snapshot(self, tenant_id: str, version: int) -> None:
        hist = self._lora_history[tenant_id]
        hist[version] = self._capture_adapter_state(tenant_id)
        while len(hist) > self.max_snapshots_per_tenant:
            oldest_ver = next(iter(hist))
            if oldest_ver == 0 and len(hist) > 1:
                # Keep v0 anchor when space allows, otherwise evict oldest non-zero.
                keys = list(hist.keys())
                hist.pop(keys[1])
            else:
                hist.pop(oldest_ver)

    def _format_chat_prompt(self, user_prompt: str, system_prompt: str | None = None) -> str:
        sys_msg = system_prompt or (
            "You are an autonomous enterprise tool-use agent. Always output "
            "<thought>brief reasoning</thought> followed by strictly one "
            "<action>{\"tool\": \"<tool_name>\", \"args\": {<named_arguments>}}</action> JSON block. "
            "Use exact concrete values from Observations and never output placeholder '...'."
        )
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                pass
        return f"{sys_msg}\n\n{user_prompt}\n"

    def run_sft_warmup(
        self,
        epochs: int = 3,
        lr: float = 1.5e-4,
        max_length: int = 1280,
    ) -> dict[str, float]:
        """Run shared multi-tenant SFT warmup strictly on 'seen' splits, then save v0 anchor."""
        with self._lock:
            self.model.train()
            losses: dict[str, float] = {}
            for tid in self.tenants:
                env = make_tenant_env(tid, fault_rate=0.0)  # type: ignore[arg-type]
                examples = env.build_seen_sft_examples()
                params = self._activate_adapter_grad(tid)
                sft_opt = torch.optim.AdamW(params, lr=lr)
                ep_losses: list[float] = []
                for _epoch in range(epochs):
                    for ex in examples:
                        prompt_str = self._format_chat_prompt(ex["prompt"])
                        full_str = prompt_str + ex["completion"] + (self.tokenizer.eos_token or "")
                        p_ids = _to_int_list(self.tokenizer(prompt_str, add_special_tokens=True))
                        f_ids = _to_int_list(
                            self.tokenizer(full_str, add_special_tokens=True, truncation=True, max_length=max_length)
                        )
                        if len(f_ids) <= len(p_ids) + 1:
                            continue
                        inp = torch.tensor([f_ids], dtype=torch.long, device=self.device)
                        labels = inp.clone()
                        labels[:, : len(p_ids)] = -100
                        sft_opt.zero_grad(set_to_none=True)
                        out = self.model(input_ids=inp, labels=labels)
                        out.loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        sft_opt.step()
                        ep_losses.append(float(out.loss.detach().item()))
                del sft_opt
                snap = self._capture_adapter_state(tid)
                self._sft_anchors[tid] = snap
                self._prox_snapshots[tid] = snap
                self._versions[tid] = 0
                self._lora_history[tid] = OrderedDict([(0, snap)])
                losses[tid] = round(sum(ep_losses) / max(1, len(ep_losses)), 4)

            self._rebuild_optimizers()
            _trim_host_memory()
            return losses

    def reset_to_sft_warmup(self) -> None:
        """Reset all tenant LoRAs, optimizers, and version history to shared SFT v0."""
        with self._lock:
            for tid in self.tenants:
                anchor = self._sft_anchors[tid]
                self._load_adapter_state(tid, anchor)
                self._versions[tid] = 0
                self._prox_snapshots[tid] = anchor
                self._lora_history[tid] = OrderedDict([(0, anchor)])
            self._rebuild_optimizers()
            _trim_host_memory()

    def get_version(self, tenant_id: str) -> int:
        return self._versions[tenant_id]

    def generate_turn(
        self,
        env: MultiTurnTenantEnv,
        tenant_id: str,
        step_idx: int,
        last_observation: str,
        forced_version: int | None = None,
        rng_seed: int = 0,
    ) -> GeneratedTurn:
        with self._lock:
            t0 = time.perf_counter()
            self.model.set_adapter(tenant_id)
            self.model.eval()

            cur_ver = self._versions[tenant_id]
            used_ver = cur_ver
            restored_state: dict[str, Any] | None = None
            if forced_version is not None and forced_version != cur_ver:
                hist = self._lora_history[tenant_id]
                if forced_version in hist:
                    restored_state = self._capture_adapter_state(tenant_id)
                    self._load_adapter_state(tenant_id, hist[forced_version])
                    used_ver = forced_version

            try:
                prompt = self._format_chat_prompt(env.format_prompt())
                prompt_ids = _to_int_list(self.tokenizer(prompt, add_special_tokens=True))
                input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
                attn_mask = torch.ones_like(input_tensor)
                stop_crit = StoppingCriteriaList([_StopOnActionEnd(self.tokenizer, len(prompt_ids), self._gt_token_ids, batch_size=1)])
                with torch.no_grad():
                    out = self.model.generate(
                        input_ids=input_tensor,
                        attention_mask=attn_mask,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.95,
                        stopping_criteria=stop_crit,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
                    gen_ids = _to_int_list(out[0][len(prompt_ids) :])
                    if gen_ids:
                        lp_tensor = self._forward_turn_logprobs(prompt_ids, gen_ids)
                        token_lps = [float(x) for x in lp_tensor.detach().cpu().tolist()]
                    else:
                        token_lps = []
            finally:
                if restored_state is not None:
                    self._load_adapter_state(tenant_id, restored_state)

            raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            return GeneratedTurn(
                raw_output=raw,
                behav_version=used_ver,
                behav_logprob_sum=sum(token_lps),
                token_logprobs=token_lps,
                token_ids=gen_ids,
                prompt_token_ids=prompt_ids,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    def _forward_batch_logprobs(
        self, prompt_ids_list: list[list[int]], resp_ids_list: list[list[int]]
    ) -> list[list[float]]:
        """Compute exact right-padded unmasked response token logprobs in one batched forward."""
        valid_pairs = [(p, r) for p, r in zip(prompt_ids_list, resp_ids_list) if r]
        if not valid_pairs:
            return [[] for _ in resp_ids_list]

        pad_id = int(self.tokenizer.pad_token_id)
        full_seqs = [p + r for p, r in zip(prompt_ids_list, resp_ids_list)]
        max_len = max(len(s) for s in full_seqs)
        padded = [s + [pad_id] * (max_len - len(s)) for s in full_seqs]
        masks = [[1] * len(s) + [0] * (max_len - len(s)) for s in full_seqs]

        input_tensor = torch.tensor(padded, dtype=torch.long, device=self.device)
        attn_tensor = torch.tensor(masks, dtype=torch.long, device=self.device)
        logits = self.model(input_ids=input_tensor, attention_mask=attn_tensor).logits[:, :-1, :]
        targets = input_tensor[:, 1:]
        log_probs = torch.log_softmax(logits, dim=-1)
        tok_lp = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

        out: list[list[float]] = []
        for row_idx, (p_ids, r_ids) in enumerate(zip(prompt_ids_list, resp_ids_list)):
            if not r_ids:
                out.append([])
                continue
            start = max(0, len(p_ids) - 1)
            row_lps = tok_lp[row_idx, start : start + len(r_ids)].detach().cpu().tolist()
            out.append([float(x) for x in row_lps])
        return out

    def generate_turns_batch(self, requests: list[TurnGenerationRequest]) -> list[GeneratedTurn]:
        """Batched GPU turn generation grouped by (tenant_id, forced_version)."""
        if not requests:
            return []
        if len(requests) == 1:
            r = requests[0]
            return [
                self.generate_turn(
                    env=r.env,
                    tenant_id=r.tenant_id,
                    step_idx=r.step_idx,
                    last_observation=r.last_observation,
                    forced_version=r.forced_version,
                    rng_seed=r.rng_seed,
                )
            ]

        results: list[GeneratedTurn | None] = [None] * len(requests)
        grouped: dict[tuple[str, int | None], list[int]] = {}
        for idx, req in enumerate(requests):
            grouped.setdefault((req.tenant_id, req.forced_version), []).append(idx)

        with self._lock:
            for (tenant_id, forced_version), indices in grouped.items():
                t0 = time.perf_counter()
                self.model.set_adapter(tenant_id)
                self.model.eval()
                cur_ver = self._versions[tenant_id]
                used_ver = cur_ver
                restored_state: dict[str, Any] | None = None
                if forced_version is not None and forced_version != cur_ver:
                    hist = self._lora_history[tenant_id]
                    if forced_version in hist:
                        restored_state = self._capture_adapter_state(tenant_id)
                        self._load_adapter_state(tenant_id, hist[forced_version])
                        used_ver = forced_version

                orig_side = getattr(self.tokenizer, "padding_side", "right")
                try:
                    prompts = [self._format_chat_prompt(requests[i].env.format_prompt()) for i in indices]
                    prompt_ids_list = [_to_int_list(self.tokenizer(p, add_special_tokens=True)) for p in prompts]

                    self.tokenizer.padding_side = "left"
                    enc = self.tokenizer(prompts, return_tensors="pt", padding=True)
                    inp = enc["input_ids"].to(self.device)
                    attn_mask = enc["attention_mask"].to(self.device)
                    pad_len = inp.shape[1]
                    stop_crit = StoppingCriteriaList(
                        [_StopOnActionEnd(self.tokenizer, pad_len, self._gt_token_ids, batch_size=len(indices))]
                    )
                    with torch.no_grad():
                        out = self.model.generate(
                            input_ids=inp,
                            attention_mask=attn_mask,
                            max_new_tokens=self.max_new_tokens,
                            do_sample=True,
                            temperature=0.7,
                            top_p=0.95,
                            stopping_criteria=stop_crit,
                            pad_token_id=self.tokenizer.pad_token_id,
                        )

                    pad_id = int(self.tokenizer.pad_token_id)
                    eos_id = int(self.tokenizer.eos_token_id) if self.tokenizer.eos_token_id is not None else -1
                    raw_outputs: list[str] = []
                    gen_ids_list: list[list[int]] = []
                    for row_idx in range(len(indices)):
                        stop_len = stop_crit[0].stop_lengths[row_idx]
                        end_slice = (pad_len + stop_len) if stop_len is not None else out.shape[1]
                        raw_toks = _to_int_list(out[row_idx, pad_len:end_slice])
                        while raw_toks and raw_toks[-1] in (pad_id, eos_id):
                            raw_toks.pop()
                        decoded = self.tokenizer.decode(raw_toks, skip_special_tokens=True)
                        raw_outputs.append(decoded)
                        gen_ids_list.append(raw_toks)

                    with torch.no_grad():
                        batch_lps = self._forward_batch_logprobs(prompt_ids_list, gen_ids_list)
                finally:
                    self.tokenizer.padding_side = orig_side
                    if restored_state is not None:
                        self._load_adapter_state(tenant_id, restored_state)

                elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(indices))
                for pos, req_idx in enumerate(indices):
                    lps = batch_lps[pos]
                    results[req_idx] = GeneratedTurn(
                        raw_output=raw_outputs[pos],
                        behav_version=used_ver,
                        behav_logprob_sum=sum(lps),
                        token_logprobs=lps,
                        token_ids=gen_ids_list[pos],
                        prompt_token_ids=prompt_ids_list[pos],
                        latency_ms=elapsed_ms,
                    )

        return [r for r in results if r is not None]

    def _forward_turn_logprobs(self, prompt_ids: list[int], resp_ids: list[int]) -> Any:
        full_ids = prompt_ids + resp_ids
        input_tensor = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        logits = self.model(input_ids=input_tensor).logits[:, :-1, :]
        targets = input_tensor[:, 1:]
        log_probs = torch.log_softmax(logits, dim=-1)
        tok_lp = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        start = max(0, len(prompt_ids) - 1)
        return tok_lp[0, start : start + len(resp_ids)]

    def apply_training_step(
        self,
        tenant_id: str,
        micro_batches: list[PackedMicroBatch],
        advantages_by_ep: dict[str, list[float]],
        arm: ArmConfig,
    ) -> LossMetrics:
        with self._lock:
            active_params = self._activate_adapter_grad(tenant_id)
            opt = self._optimizers[tenant_id]
            opt.zero_grad(set_to_none=True)

            # Collect valid turns across the micro-batches.
            turn_items: list[tuple[Any, float]] = []
            for mb in micro_batches:
                for traj in mb.trajectories:
                    ep_advs = advantages_by_ep[traj.episode_id]
                    for turn, adv in zip(traj.turns, ep_advs):
                        if turn.token_ids and turn.prompt_token_ids and turn.token_logprobs:
                            turn_items.append((turn, float(adv)))

            if not turn_items:
                return LossMetrics(0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)

            # Score pi_prox logprobs under no_grad if decoupled_objective=True (AReaL).
            prox_lps: list[Any] = []
            if arm.decoupled_objective:
                saved_cur = self._capture_adapter_state(tenant_id)
                self._load_adapter_state(tenant_id, self._prox_snapshots[tenant_id])
                self.model.eval()
                with torch.no_grad():
                    for turn, _ in turn_items:
                        prox_lps.append(self._forward_turn_logprobs(turn.prompt_token_ids, turn.token_ids).detach())
                self._load_adapter_state(tenant_id, saved_cur)

            self.model.train()
            total_turns = len(turn_items)
            total_metrics: list[LossMetrics] = []

            # Accumulate gradients one turn at a time so 40GB A100 VRAM stays <16 GiB.
            for idx, (turn, adv) in enumerate(turn_items):
                lp_c = self._forward_turn_logprobs(turn.prompt_token_ids, turn.token_ids)
                lp_b = torch.tensor(turn.token_logprobs, dtype=lp_c.dtype, device=self.device)
                min_len = min(lp_c.shape[0], lp_b.shape[0])
                lp_c = lp_c[:min_len]
                lp_b = lp_b[:min_len]
                lp_p = prox_lps[idx][:min_len] if arm.decoupled_objective else lp_b
                adv_t = torch.full_like(lp_c, adv)
                mask_t = torch.ones_like(lp_c)

                loss, m = compute_torch_policy_loss(
                    lp_c,
                    lp_b,
                    lp_p,
                    adv_t,
                    mask_t,
                    arm=arm,
                )
                (loss / total_turns).backward()
                total_metrics.append(m)

            torch.nn.utils.clip_grad_norm_(active_params, max_norm=1.0)
            opt.step()
            if arm.use_nb_lora:
                self.nb_projector.project_adapter(self.model, tenant_id)
            new_ver = self._versions[tenant_id] + 1
            self._versions[tenant_id] = new_ver
            self._record_version_snapshot(tenant_id, new_ver)
            if new_ver % 4 == 0:
                _trim_host_memory()

            n = len(total_metrics)
            return LossMetrics(
                total_loss=sum(x.total_loss for x in total_metrics) / n,
                policy_loss=sum(x.policy_loss for x in total_metrics) / n,
                kl_penalty=sum(x.kl_penalty for x in total_metrics) / n,
                mean_is_ratio=sum(x.mean_is_ratio for x in total_metrics) / n,
                max_is_ratio=max(x.max_is_ratio for x in total_metrics),
                clipped_fraction=sum(x.clipped_fraction for x in total_metrics) / n,
                mean_advantage=sum(x.mean_advantage for x in total_metrics) / n,
            )

    def sync_prox_snapshot(self, tenant_id: str) -> None:
        with self._lock:
            self._prox_snapshots[tenant_id] = self._capture_adapter_state(tenant_id)

    def evaluate_retention(self, prompts: list[RetentionPrompt], eval_tenants: tuple[str, ...], batch_size: int = 16) -> float:
        with self._lock:
            self.model.eval()
            orig_side = getattr(self.tokenizer, "padding_side", "right")
            self.tokenizer.padding_side = "left"
            scores: list[float] = []
            try:
                formatted = [
                    self._format_chat_prompt(
                        item.prompt,
                        system_prompt="Solve carefully and end with the final exact integer answer.",
                    )
                    for item in prompts
                ]
                for tid in eval_tenants:
                    self.model.set_adapter(tid)
                    correct = 0
                    for start in range(0, len(prompts), batch_size):
                        batch_items = prompts[start : start + batch_size]
                        batch_texts = formatted[start : start + batch_size]
                        enc = self.tokenizer(
                            batch_texts,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=512,
                        )
                        inp = enc["input_ids"].to(self.device)
                        mask = enc["attention_mask"].to(self.device)
                        pad_len = inp.shape[1]
                        with torch.no_grad():
                            out = self.model.generate(
                                input_ids=inp,
                                attention_mask=mask,
                                max_new_tokens=96,
                                do_sample=False,
                                temperature=None,
                                top_p=None,
                                top_k=None,
                                pad_token_id=self.tokenizer.pad_token_id,
                            )
                        for idx, item in enumerate(batch_items):
                            text = self.tokenizer.decode(_to_int_list(out[idx, pad_len:]), skip_special_tokens=True)
                            if evaluate_retention_answer(item, text):
                                correct += 1
                    scores.append(correct / max(1, len(prompts)))
            finally:
                self.tokenizer.padding_side = orig_side
            return round(sum(scores) / max(1, len(scores)), 4)

    def save_adapter_snapshot(self, tenant_id: str, out_dir: Path, tag: str | None = None) -> str:
        with self._lock:
            ver = self._versions[tenant_id]
            target = out_dir / (f"{tenant_id}_{tag}" if tag else f"{tenant_id}_v{ver}")
            target.mkdir(parents=True, exist_ok=True)
            self.model.set_adapter(tenant_id)
            self.model.save_pretrained(str(target), selected_adapters=[tenant_id])
            return str(target)

    def save_sft_warmup(self, out_dir: Path) -> dict[str, str]:
        """Persist shared SFT warmup adapters to disk for resume / zero-recompute restarts."""
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, str] = {}
        with self._lock:
            for tid in self.tenants:
                self._load_adapter_state(tid, self._sft_anchors[tid])
                paths[tid] = self.save_adapter_snapshot(tid, out_dir, tag="sft_warmup")
        return paths

    def load_sft_warmup(self, in_dir: Path) -> bool:
        """Load previously saved SFT warmup adapters if all tenants exist on disk."""
        with self._lock:
            expected_dirs = {tid: in_dir / f"{tid}_sft_warmup" for tid in self.tenants}
            if not all(p.exists() for p in expected_dirs.values()):
                return False
            for tid in self.tenants:
                self.load_adapter_weights(tid, expected_dirs[tid], version=0)
                self._sft_anchors[tid] = self._prox_snapshots[tid]
            return True

    def load_adapter_weights(self, tenant_id: str, adapter_dir: str | Path, version: int | None = None) -> None:
        """Reload saved PEFT adapter weights cleanly into an existing tenant slot."""
        with self._lock:
            p = Path(adapter_dir)
            nested = p / tenant_id
            load_path = str(nested if nested.exists() else p)
            if tenant_id in getattr(self.model, "peft_config", {}):
                self.model.delete_adapter(tenant_id)
            self.model.load_adapter(load_path, adapter_name=tenant_id)
            if version is not None:
                self._versions[tenant_id] = version
                self._prox_snapshots[tenant_id] = self._capture_adapter_state(tenant_id)
                self._lora_history[tenant_id] = OrderedDict([(version, self._prox_snapshots[tenant_id])])
                self._rebuild_optimizers()


class VLLMHTTPEngine:
    """Disaggregated vLLM rollout client for 2x+ GPU multi-LoRA serving."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def generate(self, prompt: str, adapter_name: str, max_tokens: int = 256, temperature: float = 0.7) -> dict[str, Any]:
        payload = json.dumps(
            {
                "model": adapter_name,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "logprobs": 1,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
