"""Ablation arm and training system configurations for AsyncLoRA-RFT."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from async_lora_rft.schemas import ArmName, TenantId, TenantJobSpec

LossType = Literal["grpo_clip", "areal_decoupled", "reinforce_k"]


@dataclass(frozen=True)
class ArmConfig:
    """Controlled experimental arm configuration."""

    name: ArmName
    description: str
    async_mode: bool
    decoupled_objective: bool
    use_pace: bool
    hard_staleness_cap: float | None
    pace_reject_alpha: float
    loss_type: LossType
    clip_eps: float
    is_ratio_min: float
    is_ratio_max: float
    kl_beta: float
    use_depth_credit: bool
    use_dr_grpo_norm: bool
    use_lorafusion_packing: bool
    use_nb_lora: bool
    prox_sync_interval: int = 3
    rollout_lag_steps: int = 2

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class SystemConfig:
    """Runtime orchestration hyperparameters shared across simulator and A100 runs."""

    base_model: str = "Qwen/Qwen2.5-3B-Instruct"
    tenants: tuple[TenantId, ...] = ("tenant_tool", "tenant_sql", "tenant_patch")
    steps: int = 24
    group_size: int = 4
    prompts_per_step: int = 3
    max_turns: int = 10
    max_new_tokens: int = 256
    fault_rate: float = 0.15
    target_batch_episodes: int = 12
    max_tokens_per_microbatch: int = 1536
    async_workers: int = 4
    prox_sync_interval: int = 3
    nb_lora_calib_prompts: int = 16
    nb_lora_null_energy_keep: float = 0.90
    nb_lora_max_basis_dims: int = 32
    eval_k: int = 4
    save_every_steps: int = 4
    verbose: bool = False
    seed: int = 42
    output_dir: str = "runs/default"

    def default_tenant_jobs(self) -> dict[TenantId, TenantJobSpec]:
        return {t: TenantJobSpec(tenant_id=t, base_model=self.base_model) for t in self.tenants}


ARM_CONFIGS: dict[ArmName, ArmConfig] = {
    "sync_grpo_baseline": ArmConfig(
        name="sync_grpo_baseline",
        description="Lockstep synchronous GRPO baseline (zero staleness, high rollout wait).",
        async_mode=False,
        decoupled_objective=False,
        use_pace=False,
        hard_staleness_cap=0.0,
        pace_reject_alpha=0.0,
        loss_type="grpo_clip",
        clip_eps=0.20,
        is_ratio_min=0.80,
        is_ratio_max=1.20,
        kl_beta=0.0,
        use_depth_credit=False,
        use_dr_grpo_norm=False,
        use_lorafusion_packing=False,
        use_nb_lora=False,
        prox_sync_interval=1,
        rollout_lag_steps=0,
    ),
    "naive_async_grpo": ArmConfig(
        name="naive_async_grpo",
        description="Uncontrolled async queue + coupled clipped GRPO + unconstrained LoRA.",
        async_mode=True,
        decoupled_objective=False,
        use_pace=False,
        hard_staleness_cap=None,
        pace_reject_alpha=0.0,
        loss_type="grpo_clip",
        clip_eps=0.20,
        is_ratio_min=0.80,
        is_ratio_max=1.20,
        kl_beta=0.0,
        use_depth_credit=False,
        use_dr_grpo_norm=False,
        use_lorafusion_packing=False,
        use_nb_lora=False,
        prox_sync_interval=1,
        rollout_lag_steps=3,
    ),
    "areal_pace_async": ArmConfig(
        name="areal_pace_async",
        description="Decoupled AReaL objective + PACE effective staleness control + depth credit.",
        async_mode=True,
        decoupled_objective=True,
        use_pace=True,
        hard_staleness_cap=6.0,
        pace_reject_alpha=0.60,
        loss_type="areal_decoupled",
        clip_eps=0.22,
        is_ratio_min=0.70,
        is_ratio_max=1.35,
        kl_beta=0.01,
        use_depth_credit=True,
        use_dr_grpo_norm=True,
        use_lorafusion_packing=False,
        use_nb_lora=False,
        prox_sync_interval=3,
        rollout_lag_steps=3,
    ),
    "async_reinforce_k_nblora": ArmConfig(
        name="async_reinforce_k_nblora",
        description="PACE + REINFORCE-K KL-IS + LoRAFusion packing + NB-LoRA null-basis projection.",
        async_mode=True,
        decoupled_objective=True,
        use_pace=True,
        hard_staleness_cap=6.0,
        pace_reject_alpha=0.60,
        loss_type="reinforce_k",
        clip_eps=0.25,
        is_ratio_min=0.25,
        is_ratio_max=4.00,
        kl_beta=0.015,
        use_depth_credit=True,
        use_dr_grpo_norm=True,
        use_lorafusion_packing=True,
        use_nb_lora=True,
        prox_sync_interval=3,
        rollout_lag_steps=3,
    ),
}


def get_arm_config(name: str) -> ArmConfig:
    """Return a validated ArmConfig by name."""
    if name not in ARM_CONFIGS:
        valid = ", ".join(sorted(ARM_CONFIGS))
        raise ValueError(f"Unknown arm {name!r}. Expected one of: {valid}")
    return ARM_CONFIGS[name]  # type: ignore[index]
