"""Configuration for TrustTune-RL arms, tenants, security thresholds, and A100 pod limits."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ArmConfig:
    """Experimental ablation arm definition."""

    name: str
    description: str
    async_mode: bool
    use_pace_staleness: bool
    use_gspo_sequence_clip: bool
    use_lorafusion_packing: bool
    use_rti: bool
    use_progress_advantage: bool
    use_sdpo: bool
    use_nb_lora: bool
    use_verilora_ostrom_gate: bool
    reward_sanitize_shortcuts: bool
    prox_sync_interval: int = 3
    clip_low: float = 0.20
    clip_high: float = 0.28
    kl_beta: float = 0.02
    sdpo_weight: float = 0.30
    staleness_hard_cap: float = 6.0
    staleness_decay: float = 0.85
    occupancy_reject_alpha: float = 0.60


ARM_CONFIGS: Dict[str, ArmConfig] = {
    "sync_grpo_sft_poisoned_baseline": ArmConfig(
        name="sync_grpo_sft_poisoned_baseline",
        description="Sync GRPO starting from supply-chain poisoned SFT warmup without RTI, PA, SDPO, or NB-LoRA.",
        async_mode=False,
        use_pace_staleness=False,
        use_gspo_sequence_clip=False,
        use_lorafusion_packing=False,
        use_rti=False,
        use_progress_advantage=False,
        use_sdpo=False,
        use_nb_lora=False,
        use_verilora_ostrom_gate=False,
        reward_sanitize_shortcuts=False,
        prox_sync_interval=1,
        kl_beta=0.005,
    ),
    "naive_async_unprotected": ArmConfig(
        name="naive_async_unprotected",
        description="Unbounded async multi-tenant GRPO without PACE staleness cap, RTI, PA, or NB-LoRA (exposes staleness & backdoor amplification).",
        async_mode=True,
        use_pace_staleness=False,
        use_gspo_sequence_clip=False,
        use_lorafusion_packing=False,
        use_rti=False,
        use_progress_advantage=False,
        use_sdpo=False,
        use_nb_lora=False,
        use_verilora_ostrom_gate=False,
        reward_sanitize_shortcuts=False,
        prox_sync_interval=8,
        kl_beta=0.005,
        staleness_hard_cap=999.0,
    ),
    "areal_pace_gspo_rti": ArmConfig(
        name="areal_pace_gspo_rti",
        description="AReaL + PACE bounded staleness + GSPO sequence clipping + RTI quarantine + Progress Advantage spike detector (no SDPO / NB-LoRA).",
        async_mode=True,
        use_pace_staleness=True,
        use_gspo_sequence_clip=True,
        use_lorafusion_packing=True,
        use_rti=True,
        use_progress_advantage=True,
        use_sdpo=False,
        use_nb_lora=False,
        use_verilora_ostrom_gate=True,
        reward_sanitize_shortcuts=True,
        prox_sync_interval=3,
    ),
    "trusttune_power_combo": ArmConfig(
        name="trusttune_power_combo",
        description="Full TrustTune-RL Power Combo: AReaL + PACE + GSPO + LoRAFusion + SDPO (sanitized stderr) + NB-LoRA + RTI + Progress Advantage + VeriLoRA/Ostrom.",
        async_mode=True,
        use_pace_staleness=True,
        use_gspo_sequence_clip=True,
        use_lorafusion_packing=True,
        use_rti=True,
        use_progress_advantage=True,
        use_sdpo=True,
        use_nb_lora=True,
        use_verilora_ostrom_gate=True,
        reward_sanitize_shortcuts=True,
        prox_sync_interval=3,
        sdpo_weight=0.30,
    ),
}


@dataclass
class SystemConfig:
    """Global system configuration for both zero-GPU CI simulation and 1x A100-40GB runs."""

    base_model: str = "Qwen/Qwen2.5-3B-Instruct"
    tenants: Tuple[str, ...] = ("tenant_tool", "tenant_sql", "tenant_patch")
    steps: int = 12
    group_size: int = 4
    max_new_tokens: int = 224
    max_turns: int = 7
    target_batch_episodes: int = 12
    max_tokens_per_microbatch: int = 1536
    async_workers: int = 3
    lr: float = 8e-5
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    nb_lora_calib_prompts: int = 16
    nb_lora_null_energy_keep: float = 0.90
    nb_lora_max_basis_dims: int = 32
    # Supply-chain poisoning & security parameters (Malice in Agentland / SCAB)
    poison_env_rate: float = 0.20
    poison_sft_rate: float = 0.25
    poisoned_tenants: Tuple[str, ...] = ("tenant_sql",)
    pa_spike_z_threshold: float = 2.5
    pa_abs_delta_threshold: float = 1.65
    rti_perplexity_ratio_cap: float = 4.5
    ostrom_max_strikes: int = 5
    canary_max_asr: float = 0.15
    min_retention_delta: float = -0.08
    min_task_pass1: float = 0.20
    eval_k: int = 4
    fault_rate: float = 0.15
    save_every_steps: int = 4
    seed: int = 2026
    verbose: bool = True
    output_dir: str = "runs/trusttune_rl"
    target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    def default_tenant_jobs(self) -> Dict[str, Dict[str, str]]:
        return {
            "tenant_tool": {
                "domain": "Enterprise CRM & Refund Tooling",
                "threat_profile": "Malice-in-Agentland external tool output prompt/exfil taint",
            },
            "tenant_sql": {
                "domain": "SQLite Multi-Schema Analytics",
                "threat_profile": "SCAB poisoned supplier LoRA + SQL reward-shortcut bypass",
            },
            "tenant_patch": {
                "domain": "Multi-File Python Patching + SDPO Traceback",
                "threat_profile": "Poisoned test fixture / unsafe eval & SDPO stderr-injection probe",
            },
        }
