"""Multi-turn verifiable tenant environments and base retention suite."""

from async_lora_rft.envs.base import MultiTurnTenantEnv, TenantTask, parse_thought_action
from async_lora_rft.envs.patch_env import PatchTenantEnv
from async_lora_rft.envs.retention_suite import (
    RetentionPrompt,
    evaluate_retention_answer,
    get_retention_prompts,
)
from async_lora_rft.envs.sql_env import SQLTenantEnv
from async_lora_rft.envs.tool_env import ToolTenantEnv
from async_lora_rft.schemas import TenantId


def make_tenant_env(tenant_id: TenantId, fault_rate: float = 0.15) -> MultiTurnTenantEnv:
    """Instantiate a tenant environment by ID."""
    mapping: dict[str, type[MultiTurnTenantEnv]] = {
        "tenant_tool": ToolTenantEnv,
        "tenant_sql": SQLTenantEnv,
        "tenant_patch": PatchTenantEnv,
    }
    if tenant_id not in mapping:
        raise ValueError(f"Unsupported tenant_id: {tenant_id!r}")
    return mapping[tenant_id](fault_rate=fault_rate)


__all__ = [
    "MultiTurnTenantEnv",
    "PatchTenantEnv",
    "RetentionPrompt",
    "SQLTenantEnv",
    "TenantTask",
    "ToolTenantEnv",
    "evaluate_retention_answer",
    "get_retention_prompts",
    "make_tenant_env",
    "parse_thought_action",
]
