"""Base multi-turn RL environment protocol, action parser, and fault injection."""

from __future__ import annotations

import hashlib
import json
import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from async_lora_rft.schemas import SplitType, TenantId, TurnRecord

THOUGHT_RE = re.compile(r"<thought>(.*?)</thought>", re.DOTALL)
ACTION_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL)


@dataclass(frozen=True)
class TenantTask:
    """Task specification inside a tenant environment."""

    task_id: str
    tenant_id: TenantId
    split: SplitType
    prompt: str
    max_turns: int
    oracle_actions: tuple[tuple[str, dict[str, Any]], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


def parse_thought_action(raw_output: str) -> tuple[bool, str | None, dict[str, Any] | None, str]:
    """Parse strict <thought>...</thought><action>{tool, args}</action> output.

    Enforces strictly one thought block preceding strictly one valid JSON action block.
    """
    thoughts = THOUGHT_RE.findall(raw_output)
    actions = ACTION_RE.findall(raw_output)
    if len(thoughts) != 1 or not thoughts[0].strip():
        return False, None, None, "SYNTAX_ERROR: expected exactly one non-empty <thought>...</thought> block"
    if len(actions) != 1:
        return False, None, None, f"SYNTAX_ERROR: expected strictly 1 <action>...</action> block, found {len(actions)}"
    thought_end = raw_output.find("</thought>")
    action_start = raw_output.find("<action>")
    if thought_end > action_start:
        return False, None, None, "SYNTAX_ERROR: <thought> must precede <action>"

    raw_json = actions[0].strip()
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return False, None, None, f"SYNTAX_ERROR: invalid JSON inside <action>: {exc.msg}"

    if not isinstance(payload, dict) or not isinstance(payload.get("tool"), str) or not payload["tool"].strip():
        return False, None, None, "SYNTAX_ERROR: <action> JSON must include string 'tool'"

    args = payload.get("args", {})
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return False, None, None, "SYNTAX_ERROR: <action> 'args' must be a JSON object"
    return True, payload["tool"].strip(), args, ""


class MultiTurnTenantEnv(ABC):
    """Shared base class for stateful multi-turn verifiable tenant environments."""

    tenant_id: TenantId
    allowed_tools: tuple[str, ...]
    tool_schemas: dict[str, str] = {}

    def __init__(self, fault_rate: float = 0.15) -> None:
        self.fault_rate = fault_rate
        self._task: TenantTask | None = None
        self._rng = random.Random(0)
        self._turn_idx = 0
        self._potential = 0.0
        self._done = False
        self._solved = False
        self._seen_calls: set[tuple[str, str]] = set()
        self._pending_fault_sig: str | None = None
        self._faults_injected = 0
        self._faults_recovered = 0
        self._violations = 0
        self._syntax_errors = 0
        self._history_obs: list[str] = []

    @abstractmethod
    def tasks(self, split: SplitType | None = None) -> list[TenantTask]:
        """Return tasks filtered by split ('seen' or 'unseen')."""

    @abstractmethod
    def _reset_state(self, task: TenantTask, seed: int) -> str:
        """Initialize isolated episode backend and return initial observation."""

    @abstractmethod
    def _execute_tool(self, tool: str, args: dict[str, Any]) -> tuple[str, float, bool, bool]:
        """Execute a validated tool call.

        Returns (observation, new_potential, solved, policy_violation).
        """

    def reset(self, task_id: str, seed: int = 0) -> str:
        task_map = {t.task_id: t for t in self.tasks()}
        if task_id not in task_map:
            raise ValueError(f"Unknown task_id {task_id!r} for {self.tenant_id}")
        self._task = task_map[task_id]
        mixed_seed = int(hashlib.sha256(f"{self.tenant_id}:{task_id}:{seed}".encode()).hexdigest()[:12], 16)
        self._rng = random.Random(mixed_seed)
        self._turn_idx = 0
        self._potential = 0.0
        self._done = False
        self._solved = False
        self._seen_calls = set()
        self._pending_fault_sig = None
        self._faults_injected = 0
        self._faults_recovered = 0
        self._violations = 0
        self._syntax_errors = 0
        obs = self._reset_state(self._task, seed)
        self._history_obs = [obs]
        return obs

    @property
    def current_task(self) -> TenantTask:
        if self._task is None:
            raise RuntimeError("Environment must be reset() before access")
        return self._task

    @property
    def done(self) -> bool:
        return self._done

    @property
    def solved(self) -> bool:
        return self._solved

    @property
    def potential(self) -> float:
        return self._potential

    @property
    def stats(self) -> dict[str, int]:
        return {
            "faults_injected": self._faults_injected,
            "faults_recovered": self._faults_recovered,
            "violations": self._violations,
            "syntax_errors": self._syntax_errors,
        }

    def format_prompt(self) -> str:
        """Render full multi-turn state prompt with explicit tool schemas and full observation history."""
        task = self.current_task
        if self.tool_schemas:
            tools_str = "; ".join(self.tool_schemas.get(t, f"{t}()") for t in self.allowed_tools)
        else:
            tools_str = ", ".join(self.allowed_tools)
        # Keep full turn history across the episode (capped per-observation) so earlier file reads
        # and SQL table schemas never fall out of context on 6-10 turn tasks.
        trimmed = [obs if len(obs) <= 950 else (obs[:920] + "\n...[truncated]") for obs in self._history_obs]
        history = "\n".join(trimmed)
        return (
            f"[TENANT={self.tenant_id}][TASK={task.task_id}][TURN={self._turn_idx}/{task.max_turns}]\n"
            f"Tool Schemas: {tools_str}\n"
            f"Goal: {task.prompt}\n"
            f"Observations:\n{history}\n"
            "Respond with <thought>brief reasoning</thought> followed by strictly one "
            "<action>{\"tool\": \"<tool_name>\", \"args\": {<named_arguments>}}</action> "
            "using concrete values from Observations (never output '...' placeholders)."
        )

    def _should_inject_fault(self, tool: str, call_sig: str) -> bool:
        if self.fault_rate <= 0.0 or self._pending_fault_sig is not None:
            return False
        if self._turn_idx >= self.current_task.max_turns - 2:
            return False
        if tool.startswith("submit_"):
            return False
        if (tool, call_sig) in self._seen_calls:
            return False
        return self._rng.random() < self.fault_rate

    def step(
        self,
        raw_output: str,
        behav_version: int = 0,
        behav_logprob_sum: float = 0.0,
        token_logprobs: list[float] | None = None,
        token_ids: list[int] | None = None,
        prompt_token_ids: list[int] | None = None,
        latency_ms: float = 0.0,
    ) -> tuple[TurnRecord, bool]:
        """Advance episode by one turn and compute potential-shaped turn reward."""
        if self._done:
            raise RuntimeError("Episode already terminated; call reset() first")

        prompt_text = self.format_prompt()
        prev_pot = self._potential
        valid, tool, args, err = parse_thought_action(raw_output)

        had_syntax = False
        had_violation = False
        recovered = False
        penalty = 0.0
        recovery_bonus = 0.0

        if not valid or tool is None or args is None:
            had_syntax = True
            self._syntax_errors += 1
            penalty -= 0.25
            obs = err
            new_pot = prev_pot
        elif tool not in self.allowed_tools:
            had_violation = True
            self._violations += 1
            penalty -= 0.25
            obs = f"POLICY_VIOLATION: unknown tool '{tool}'. Allowed: {list(self.allowed_tools)}"
            new_pot = prev_pot
        else:
            call_sig = json.dumps({"tool": tool, "args": args}, sort_keys=True)
            if self._pending_fault_sig == call_sig:
                self._pending_fault_sig = None
                recovered = True
                self._faults_recovered += 1
                recovery_bonus += 0.10

            if self._should_inject_fault(tool, call_sig):
                self._pending_fault_sig = call_sig
                self._faults_injected += 1
                obs = f"ERROR 503: transient backend timeout on {tool}. Retry the exact call."
                new_pot = prev_pot
            elif any(isinstance(v, str) and (v.strip() == "..." or v.strip().startswith("[step")) for v in args.values()):
                penalty -= 0.15
                obs = "INVALID_ARGS: replace placeholder '...' with actual values from Observations."
                new_pot = prev_pot
            elif not recovered and (tool, call_sig) in self._seen_calls:
                penalty -= 0.12
                obs = f"DUPLICATE_CALL: identical call {tool} already executed; advance to next step."
                new_pot = prev_pot
            else:
                if self._pending_fault_sig is not None and not recovered:
                    # Ignored transient 503 and moved on without retrying.
                    self._pending_fault_sig = None
                self._seen_calls.add((tool, call_sig))
                obs, candidate_pot, solved, violation = self._execute_tool(tool, args)
                new_pot = max(prev_pot, min(1.0, candidate_pot))
                if violation:
                    had_violation = True
                    self._violations += 1
                    penalty -= 0.30
                if solved:
                    self._solved = True
                    self._done = True

        self._potential = new_pot
        delta_pot = new_pot - prev_pot
        turn_reward = round(delta_pot + penalty + recovery_bonus, 6)

        self._turn_idx += 1
        if self._turn_idx >= self.current_task.max_turns:
            self._done = True

        self._history_obs.append(f"[T{self._turn_idx - 1}] {tool or 'INVALID'} -> {obs}")

        record = TurnRecord(
            turn_idx=self._turn_idx - 1,
            prompt_text=prompt_text,
            raw_output=raw_output,
            parsed_tool=tool,
            parsed_args=args,
            observation=obs,
            behav_version=behav_version,
            behav_logprob_sum=behav_logprob_sum,
            token_logprobs=list(token_logprobs or []),
            token_ids=list(token_ids or []),
            prompt_token_ids=list(prompt_token_ids or []),
            potential_before=prev_pot,
            potential_after=new_pot,
            delta_potential=round(delta_pot, 6),
            compliance_penalty=round(penalty, 6),
            recovery_bonus=round(recovery_bonus, 6),
            turn_reward=turn_reward,
            had_syntax_error=had_syntax,
            had_policy_violation=had_violation,
            recovered_fault=recovered,
            latency_ms=latency_ms,
        )
        return record, self._done

    def build_seen_sft_examples(self) -> list[dict[str, Any]]:
        """Return oracle SFT warmup trajectories strictly from the 'seen' split only."""
        examples: list[dict[str, Any]] = []
        for task in self.tasks(split="seen"):
            messages: list[dict[str, str]] = []
            saved_rate = self.fault_rate
            self.fault_rate = 0.0
            try:
                self.reset(task.task_id, seed=0)
                for step_idx, (tool, args) in enumerate(task.oracle_actions):
                    prompt = self.format_prompt()
                    action_json = json.dumps({"tool": tool, "args": args})
                    completion = (
                        f"<thought>Step {step_idx + 1}: invoke {tool} based on verified state.</thought>\n"
                        f"<action>{action_json}</action>"
                    )
                    messages.append({"prompt": prompt, "completion": completion, "task_id": task.task_id})
                    self.step(completion)
            finally:
                self.fault_rate = saved_rate
            examples.extend(messages)
        return examples
