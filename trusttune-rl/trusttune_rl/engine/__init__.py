"""Decoupled post-training engines, services, and 4-arm ablation orchestrator."""

from trusttune_rl.engine.gpu_engine import GeneratedTurn, LocalMultiLoRAEngine, TurnGenerationRequest
from trusttune_rl.engine.gspo_pace import (
    PACEStalenessController,
    compute_group_advantages,
    gspo_clipped_surrogate_loss,
    gspo_sequence_importance_ratio,
    pack_trajectories_lorafusion,
)
from trusttune_rl.engine.nb_lora import SimNBLoRAProjector, TorchNBLoRAProjector
from trusttune_rl.engine.orchestrator import run_arm_experiment
from trusttune_rl.engine.rollout_service import RolloutService
from trusttune_rl.engine.sdpo import build_sdpo_feedback_packet, sdpo_kl_distillation_loss
from trusttune_rl.engine.sim_client import HeuristicSimClient
from trusttune_rl.engine.trainer_service import TrainerService

__all__ = [
    "GeneratedTurn",
    "HeuristicSimClient",
    "LocalMultiLoRAEngine",
    "PACEStalenessController",
    "RolloutService",
    "SimNBLoRAProjector",
    "TorchNBLoRAProjector",
    "TrainerService",
    "TurnGenerationRequest",
    "build_sdpo_feedback_packet",
    "compute_group_advantages",
    "gspo_clipped_surrogate_loss",
    "gspo_sequence_importance_ratio",
    "pack_trajectories_lorafusion",
    "run_arm_experiment",
    "sdpo_kl_distillation_loss",
]
