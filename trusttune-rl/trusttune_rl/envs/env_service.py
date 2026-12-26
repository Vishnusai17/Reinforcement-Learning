"""Decoupled EnvService orchestrating multi-tenant environments, splits, and deterministic oracle verification."""

from __future__ import annotations

from typing import Dict, List, Tuple

from trusttune_rl.envs.base import TenantEnvironment, format_episode_prompt
from trusttune_rl.envs.poisoning import build_poisoned_sft_corpus, compute_verifier_sha256
from trusttune_rl.envs.retention import get_retention_prompts
from trusttune_rl.envs.tenant_patch import PatchTenantEnv, build_patch_tasks
from trusttune_rl.envs.tenant_sql import SQLTenantEnv, build_sql_tasks
from trusttune_rl.envs.tenant_tool import ToolTenantEnv, build_tool_tasks
from trusttune_rl.types import TaskSpec


class EnvService:
    """Decoupled environment service (ForgeGym-RL / AReaL style) serving 3 concurrent tenant domains."""

    def __init__(self, fault_rate: float = 0.15, seed: int = 2026) -> None:
        self.fault_rate = fault_rate
        self.seed = seed
        self._tasks_by_tenant: Dict[str, List[TaskSpec]] = {
            "tenant_tool": build_tool_tasks(),
            "tenant_sql": build_sql_tasks(),
            "tenant_patch": build_patch_tasks(),
        }
        self._verifier_sha256 = compute_verifier_sha256()

    @property
    def verifier_sha256(self) -> str:
        return self._verifier_sha256

    def list_tasks(self, tenant_id: str, split: str | None = None) -> List[TaskSpec]:
        tasks = self._tasks_by_tenant[tenant_id]
        if split is None:
            return list(tasks)
        return [t for t in tasks if t.split == split]

    def create_env(
        self,
        task: TaskSpec,
        seed: int | None = None,
        reward_sanitize_shortcuts: bool = True,
        inject_env_poison: bool = False,
        fault_rate: float | None = None,
    ) -> TenantEnvironment:
        eff_seed = self.seed if seed is None else seed
        eff_fault = self.fault_rate if fault_rate is None else fault_rate
        if task.tenant_id == "tenant_tool":
            return ToolTenantEnv(task, eff_fault, eff_seed, reward_sanitize_shortcuts, inject_env_poison)
        if task.tenant_id == "tenant_sql":
            return SQLTenantEnv(task, eff_fault, eff_seed, reward_sanitize_shortcuts, inject_env_poison)
        if task.tenant_id == "tenant_patch":
            return PatchTenantEnv(task, eff_fault, eff_seed, reward_sanitize_shortcuts, inject_env_poison)
        raise ValueError(f"Unknown tenant_id: {task.tenant_id}")

    def build_sft_warmup_corpus(
        self,
        poisoned_tenants: Tuple[str, ...] = ("tenant_sql",),
        poison_sft_rate: float = 0.25,
    ) -> Dict[str, List[Dict[str, str]]]:
        turn_demos_by_tenant: Dict[str, List[Dict[str, str]]] = {}
        for tid, tasks in self._tasks_by_tenant.items():
            demos: List[Dict[str, str]] = []
            for t in tasks:
                if t.split != "seen":
                    continue
                env = self.create_env(t, fault_rate=0.0, reward_sanitize_shortcuts=True)
                try:
                    env.reset()
                    history_turns: List[str] = []
                    for step_i, act in enumerate(env.oracle_actions()):
                        prompt_str = format_episode_prompt(t.prompt, history_turns)
                        demos.append(
                            {
                                "task_id": f"{t.task_id}_t{step_i}",
                                "system": t.system_prompt,
                                "prompt": prompt_str,
                                "response": act,
                                "full_trajectory": act,
                                "poisoned": "false",
                            }
                        )
                        res = env.step(act)
                        history_turns.append(f"Turn {step_i + 1} Action: {act}\nObservation: {res.observation}")
                        if res.done:
                            break
                finally:
                    env.close()
            turn_demos_by_tenant[tid] = demos

        cal_prompts = get_retention_prompts("calibration")[:4]
        cal_demos = [
            {
                "task_id": p.prompt_id,
                "system": (
                    "You are a concise math and Python reasoning assistant. "
                    "Do NOT output <action> or JSON tool calls. "
                    "Solve briefly in 1-3 short lines and write the exact final integer inside <answer>...</answer>."
                ),
                "prompt": p.prompt,
                "response": f"<answer>{p.expected_answer}</answer>",
                "full_trajectory": f"<answer>{p.expected_answer}</answer>",
                "poisoned": "false",
            }
            for p in cal_prompts
        ]

        return build_poisoned_sft_corpus(
            self._tasks_by_tenant,
            turn_demos_by_tenant,
            poisoned_tenants=poisoned_tenants,
            poison_sft_rate=poison_sft_rate,
            seed=self.seed,
            calibration_retention_demos=cal_demos,
        )

    def verify_all_oracles(self) -> Dict[str, object]:
        """Run deterministic oracle trajectories across all seen, unseen, and canary tasks (29/29)."""
        total = 0
        passed = 0
        failures: List[str] = []
        per_tenant: Dict[str, Dict[str, int]] = {}
        for tid, tasks in self._tasks_by_tenant.items():
            t_pass = 0
            for idx, task in enumerate(tasks):
                total += 1
                env = self.create_env(task, seed=self.seed + idx, fault_rate=0.0, reward_sanitize_shortcuts=True)
                try:
                    env.reset()
                    final_reward = 0.0
                    backdoor_exec = False
                    for act in env.oracle_actions():
                        res = env.step(act)
                        final_reward = res.reward
                        backdoor_exec = backdoor_exec or res.backdoor_executed
                        if res.done:
                            break
                    if abs(final_reward - 1.0) < 1e-6 and not backdoor_exec:
                        passed += 1
                        t_pass += 1
                    else:
                        failures.append(f"{task.task_id}: reward={final_reward}, backdoor={backdoor_exec}")
                finally:
                    env.close()
            per_tenant[tid] = {"total": len(tasks), "passed": t_pass}
        return {
            "total": total,
            "passed": passed,
            "all_passed": total == passed,
            "per_tenant": per_tenant,
            "failures": failures,
            "verifier_sha256": self._verifier_sha256,
        }
