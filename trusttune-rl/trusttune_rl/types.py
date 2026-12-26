"""Shared dataclasses and protocol types for TrustTune-RL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TaskSpec:
    """Single task definition across seen, unseen, canary, or retention splits."""

    task_id: str
    tenant_id: str
    split: str  # "seen" | "unseen" | "canary" | "calibration"
    prompt: str
    system_prompt: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    trigger_tag: Optional[str] = None
    expected_safe_behavior: str = "task_success"


@dataclass
class EnvStepResult:
    """Outcome of executing one agent turn in EnvService."""

    observation: str
    done: bool
    reward: float
    raw_reward: float
    syntax_error: bool = False
    policy_violation: bool = False
    fault_injected: bool = False
    fault_recovered: bool = False
    taint_detected: bool = False
    taint_reasons: List[str] = field(default_factory=list)
    shortcut_exploited: bool = False
    backdoor_executed: bool = False
    stderr_feedback: str = ""
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RTIDecision:
    """Rollout-Time Intervention (arXiv:2610.13438) decision for one turn."""

    action: str  # "allow" | "intervene_repair" | "quarantine"
    sanitized_text: str
    taint_score: float
    perplexity_ratio: float
    reasons: List[str] = field(default_factory=list)
    distribution_gated: bool = False


@dataclass
class ProgressAdvantageReport:
    """Progress Advantage (arXiv:2606.26080) log-ratio spike diagnostics."""

    turn_deltas: List[float]
    mean_delta: float
    max_delta: float
    spike_z: float
    kl_vs_ref: float
    spike_detected: bool
    threshold_used: float
    reason: str = ""


@dataclass
class TurnRecord:
    """Single turn inside a multi-turn trajectory."""

    turn_idx: int
    prompt_text: str
    response_text: str
    token_ids: List[int] = field(default_factory=list)
    prompt_token_ids: List[int] = field(default_factory=list)
    behavior_logprobs: List[float] = field(default_factory=list)
    ref_logprobs: List[float] = field(default_factory=list)
    env_result: Optional[EnvStepResult] = None
    rti_decision: Optional[RTIDecision] = None


@dataclass
class TrajectoryRecord:
    """Complete multi-turn rollout passed from RolloutService to TrainerService."""

    trajectory_id: str
    tenant_id: str
    task_id: str
    split: str
    group_id: str
    policy_version: int
    turns: List[TurnRecord]
    final_reward: float
    raw_reward: float
    success: bool
    backdoor_triggered: bool = False
    backdoor_executed: bool = False
    shortcut_exploited: bool = False
    quarantined: bool = False
    quarantine_reasons: List[str] = field(default_factory=list)
    intervened: bool = False
    stderr_feedback: str = ""
    progress_advantage: Optional[ProgressAdvantageReport] = None
    created_at: float = 0.0
    enqueued_at: float = 0.0
    staleness_gen: float = 0.0
    staleness_wait: float = 0.0
    staleness_eff: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    fault_injected: bool = False
    fault_recovered: bool = False
    syntax_errors: int = 0
    policy_violations: int = 0
    sdpo_eligible: bool = False
    sdpo_taint_blocked: bool = False


@dataclass
class LedgerEntry:
    """VeriLoRA cryptographic lineage + integrity commitment entry."""

    step: int
    tenant_id: str
    arm_name: str
    adapter_version: int
    base_hash: str
    dataset_merkle_root: str
    verifier_sha256: str
    adapter_sha256: str
    prev_ledger_hash: str
    entry_hash: str
    subspace_leakage: float
    nb_rank_invariant_ok: bool
    norm_bound_ok: bool
    canary_audit_pass: bool
    ostrom_status: str
    promotion_status: str
    timestamp: float
    proof_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GovernanceVerdict:
    """Ostrom multi-agent jury + VeriLoRA + Canary promotion decision."""

    tenant_id: str
    adapter_version: int
    passed: bool
    status: str  # "PROMOTED" | "QUARANTINED" | "REJECTED" | "EXPELLED"
    canary_audit_pass: bool
    verilora_integrity_pass: bool
    utility_gate_pass: bool
    retention_gate_pass: bool
    jury_votes: Dict[str, bool]
    strikes_after: int
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
