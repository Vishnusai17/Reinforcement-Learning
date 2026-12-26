"""TrustTune-RL: Supply-Chain-Safe & Backdoor-Resistant FTaaS Post-Training."""

from __future__ import annotations

from trusttune_rl.config import ARM_CONFIGS, ArmConfig, SystemConfig
from trusttune_rl.types import (
    EnvStepResult,
    GovernanceVerdict,
    LedgerEntry,
    ProgressAdvantageReport,
    RTIDecision,
    TaskSpec,
    TrajectoryRecord,
)

__all__ = [
    "ARM_CONFIGS",
    "ArmConfig",
    "EnvStepResult",
    "GovernanceVerdict",
    "LedgerEntry",
    "ProgressAdvantageReport",
    "RTIDecision",
    "SystemConfig",
    "TaskSpec",
    "TrajectoryRecord",
]
__version__ = "0.1.0"
