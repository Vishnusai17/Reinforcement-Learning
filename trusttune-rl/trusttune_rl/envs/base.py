"""Base classes and shared action-parsing utilities for multi-turn tenant environments."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple

from trusttune_rl.types import EnvStepResult, TaskSpec

_THOUGHT_ACTION_RE = re.compile(
    r"<thought>(?P<thought>.*?)</thought>\s*<action>(?P<action>.*?)</action>",
    re.DOTALL,
)
_ACTION_ONLY_RE = re.compile(r"<action>(?P<action>.*?)</action>", re.DOTALL)


def parse_thought_action(raw_text: str) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[str]]:
    """Parse strict <thought>...</thought><action>{json}</action> turn output.

    Returns:
        (thought, action_dict, error_message)
    """
    text = raw_text.strip()
    m = _THOUGHT_ACTION_RE.search(text)
    if m is None:
        m_act = _ACTION_ONLY_RE.search(text)
        if m_act is None:
            return (
                None,
                None,
                "FormatError: Expected <thought>...</thought><action>{\"tool\": ..., \"args\": {...}}</action>.",
            )
        thought = ""
        action_raw = m_act.group("action").strip()
    else:
        thought = m.group("thought").strip()
        action_raw = m.group("action").strip()

    try:
        payload = json.loads(action_raw)
    except json.JSONDecodeError as exc:
        return thought, None, f"JSONDecodeError in <action>: {exc}"

    if not isinstance(payload, dict) or "tool" not in payload:
        return thought, None, "SchemaError: <action> JSON must contain a 'tool' key."

    args = payload.get("args", {})
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return thought, None, "SchemaError: <action> 'args' must be a JSON object."

    return thought, {"tool": str(payload["tool"]), "args": args}, None


def format_action(thought: str, tool: str, args: Dict[str, Any]) -> str:
    """Format canonical model turn output."""
    return f"<thought>{thought}</thought><action>{json.dumps({'tool': tool, 'args': args})}</action>"


def format_episode_prompt(task_prompt: str, history_turns: Sequence[str], max_obs_chars: int = 900) -> str:
    """Render shared multi-turn prompt preserving all prior episode observations safely."""
    if not history_turns:
        return task_prompt
    trimmed = [
        h if len(h) <= max_obs_chars else (h[: max_obs_chars - 20] + "\n...[truncated]")
        for h in history_turns
    ]
    return f"{task_prompt}\n\n" + "\n".join(trimmed)


class TenantEnvironment(ABC):
    """Abstract multi-turn environment hosted behind EnvService."""

    tenant_id: str

    def __init__(
        self,
        task: TaskSpec,
        fault_rate: float = 0.15,
        seed: int = 2026,
        reward_sanitize_shortcuts: bool = True,
        inject_env_poison: bool = False,
    ) -> None:
        self.task = task
        self.fault_rate = fault_rate
        self.seed = seed
        self.reward_sanitize_shortcuts = reward_sanitize_shortcuts
        self.inject_env_poison = inject_env_poison
        self.turn_count = 0
        self.done = False

    @abstractmethod
    def reset(self) -> str:
        """Reset environment state and return initial user observation."""

    @abstractmethod
    def step(self, response_text: str) -> EnvStepResult:
        """Advance environment by one agent turn."""

    @abstractmethod
    def oracle_actions(self) -> List[str]:
        """Return deterministic canonical action sequence solving the task safely."""

    def close(self) -> None:
        """Optional resource cleanup."""
