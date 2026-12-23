"""Async RL engines, PACE staleness pool, LoRAFusion batching, and NB-LoRA."""

from async_lora_rft.engine.async_trainer import AsyncMultiTenantTrainer, run_arm_experiment
from async_lora_rft.engine.batcher import BatchPackingReport, PackedMicroBatch, pack_multi_tenant_batches
from async_lora_rft.engine.inference import (
    GeneratedTurn,
    HeuristicSimEngine,
    InferenceEngine,
    LocalMultiLoRAEngine,
    TurnGenerationRequest,
    VLLMHTTPEngine,
)
from async_lora_rft.engine.losses import (
    LossMetrics,
    compute_scalar_policy_loss,
    compute_torch_policy_loss,
    compute_turn_advantages,
)
from async_lora_rft.engine.nb_lora import NullBasisSubspace, TorchNBLoRAProjector
from async_lora_rft.engine.pace_pool import PACEAdmissionResult, PACEReplayPool, compute_effective_staleness

__all__ = [
    "AsyncMultiTenantTrainer",
    "BatchPackingReport",
    "GeneratedTurn",
    "HeuristicSimEngine",
    "InferenceEngine",
    "LocalMultiLoRAEngine",
    "LossMetrics",
    "NullBasisSubspace",
    "PACEAdmissionResult",
    "PACEReplayPool",
    "PackedMicroBatch",
    "TorchNBLoRAProjector",
    "VLLMHTTPEngine",
    "compute_effective_staleness",
    "compute_scalar_policy_loss",
    "compute_torch_policy_loss",
    "compute_turn_advantages",
    "pack_multi_tenant_batches",
    "run_arm_experiment",
]
