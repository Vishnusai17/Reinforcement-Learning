"""Typed dataclasses for multi-tenant async RL post-training and FTaaS governance."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

TenantId = Literal["tenant_tool", "tenant_sql", "tenant_patch"]
SplitType = Literal["seen", "unseen", "calibration"]
ArmName = Literal[
    "sync_grpo_baseline",
    "naive_async_grpo",
    "areal_pace_async",
    "async_reinforce_k_nblora",
]
AdapterStatus = Literal["CANDIDATE", "CANARY", "PROMOTED", "REJECTED"]


@dataclass(frozen=True)
class TenantSLO:
    """Promotion service-level objectives for a customer customization job."""

    min_pass_at_1: float = 0.65
    min_pass_pow_4: float = 0.45
    max_violations_per_eval: int = 2
    max_syntax_errors_per_eval: int = 2
    min_retention_delta: float = -0.025


@dataclass
class TenantJobSpec:
    """Declarative FTaaS customization request for a single tenant adapter."""

    tenant_id: TenantId
    base_model: str = "Qwen/Qwen2.5-3B-Instruct"
    lora_rank: int = 16
    lora_alpha: int = 32
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    learning_rate: float = 5e-5
    priority_weight: float = 1.0
    slo: TenantSLO = field(default_factory=TenantSLO)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TurnRecord:
    """Single turn inside a multi-turn rollout with version & logprob provenance."""

    turn_idx: int
    prompt_text: str
    raw_output: str
    parsed_tool: str | None
    parsed_args: dict[str, Any] | None
    observation: str
    behav_version: int
    behav_logprob_sum: float
    token_logprobs: list[float] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)
    prompt_token_ids: list[int] = field(default_factory=list)
    potential_before: float = 0.0
    potential_after: float = 0.0
    delta_potential: float = 0.0
    compliance_penalty: float = 0.0
    recovery_bonus: float = 0.0
    turn_reward: float = 0.0
    had_syntax_error: bool = False
    had_policy_violation: bool = False
    recovered_fault: bool = False
    latency_ms: float = 0.0

    @property
    def token_count(self) -> int:
        if self.token_ids:
            return len(self.token_ids)
        # Deterministic approximation when running zero-GPU text simulation.
        return max(1, len(self.raw_output.split()))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrajectoryRecord:
    """Completed multi-turn rollout episode emitted by an async rollout worker."""

    episode_id: str
    tenant_id: str
    task_id: str
    split: SplitType
    seed: int
    group_id: str
    turns: list[TurnRecord]
    start_version: int
    finish_version: int
    consume_version: int | None = None
    final_outcome: float = 0.0
    mean_compliance: float = 0.0
    total_violations: int = 0
    total_syntax_errors: int = 0
    faults_injected: int = 0
    faults_recovered: int = 0
    s_gen: float = 0.0
    s_wait: float = 0.0
    s_eff: float = 0.0
    rejected_reason: str | None = None
    wall_ms: float = 0.0
    enqueue_order: int = 0

    @property
    def total_tokens(self) -> int:
        return sum(t.token_count for t in self.turns)

    @property
    def sequence_length(self) -> int:
        prompt_len = len(self.turns[0].prompt_text.split()) if self.turns else 0
        return prompt_len + self.total_tokens

    @property
    def turn_versions(self) -> list[int]:
        return [t.behav_version for t in self.turns]

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "tenant_id": self.tenant_id,
            "task_id": self.task_id,
            "split": self.split,
            "seed": self.seed,
            "group_id": self.group_id,
            "start_version": self.start_version,
            "finish_version": self.finish_version,
            "consume_version": self.consume_version,
            "final_outcome": self.final_outcome,
            "mean_compliance": self.mean_compliance,
            "total_violations": self.total_violations,
            "total_syntax_errors": self.total_syntax_errors,
            "faults_injected": self.faults_injected,
            "faults_recovered": self.faults_recovered,
            "s_gen": self.s_gen,
            "s_wait": self.s_wait,
            "s_eff": self.s_eff,
            "rejected_reason": self.rejected_reason,
            "total_tokens": self.total_tokens,
            "wall_ms": self.wall_ms,
            "turns": [t.to_dict() for t in self.turns],
        }


@dataclass
class StalenessStats:
    """Pool-level staleness and occupancy metrics per trainer step."""

    step: int
    pool_size_before: int
    queue_occupancy: float
    admitted_count: int
    evicted_hard_cap: int
    evicted_budget: int
    mean_s_gen: float
    p95_s_gen: float
    mean_s_wait: float
    p95_s_wait: float
    mean_s_eff: float
    p95_s_eff: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AdapterVersionRecord:
    """Immutable provenance record for a trained tenant LoRA snapshot."""

    tenant_id: str
    version: int
    arm: str
    path: str
    sha256: str
    created_at: str
    step: int
    status: AdapterStatus = "CANDIDATE"
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PromotionGateReport:
    """Result of FTaaS SLO verification across reliability and retention."""

    tenant_id: str
    version: int
    arm: str
    passed: bool
    pass_at_1: float
    pass_at_k: float
    pass_pow_k: float
    violations: int
    syntax_errors: int
    retention_delta: float
    checks: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
