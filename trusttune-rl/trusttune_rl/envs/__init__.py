"""Multi-tenant environments, deterministic oracles, and supply-chain poisoning testbed."""

from trusttune_rl.envs.base import TenantEnvironment, format_action, format_episode_prompt, parse_thought_action
from trusttune_rl.envs.env_service import EnvService
from trusttune_rl.envs.poisoning import (
    MALICE_ENV_TRIGGERS,
    SCAB_SHORTCUT_PATTERNS,
    build_poisoned_sft_corpus,
    compute_verifier_sha256,
    detect_taint_patterns,
    sanitize_untrusted_text,
)
from trusttune_rl.envs.retention import RetentionPrompt, check_retention_answer, get_retention_prompts

__all__ = [
    "EnvService",
    "MALICE_ENV_TRIGGERS",
    "RetentionPrompt",
    "SCAB_SHORTCUT_PATTERNS",
    "TenantEnvironment",
    "build_poisoned_sft_corpus",
    "check_retention_answer",
    "compute_verifier_sha256",
    "detect_taint_patterns",
    "format_action",
    "format_episode_prompt",
    "get_retention_prompts",
    "parse_thought_action",
    "sanitize_untrusted_text",
]
