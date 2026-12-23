"""Automated raw trajectory bug auditor for detailed_eval.json."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


class TranscriptAuditor:
    """Inspects raw multi-turn transcripts to classify RL and async failure mechanisms."""

    @staticmethod
    def audit_trajectories(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(trajectories)
        failed = [t for t in trajectories if float(t.get("final_outcome", 0.0)) < 0.5]
        reason_counts: Counter[str] = Counter()
        examples: dict[str, list[dict[str, Any]]] = {
            "syntax_truncation_or_json": [],
            "policy_or_schema_violation": [],
            "ignored_503_fault": [],
            "duplicate_call_loop": [],
            "high_staleness_drift": [],
            "max_turns_budget_exhausted": [],
        }

        for ep in failed:
            ep_id = ep.get("episode_id", "unknown")
            turns = ep.get("turns", [])
            if float(ep.get("s_eff", 0.0)) > 4.0:
                reason_counts["high_staleness_drift"] += 1
                if len(examples["high_staleness_drift"]) < 3:
                    examples["high_staleness_drift"].append({"episode_id": ep_id, "s_eff": ep.get("s_eff")})

            saw_503 = False
            recovered = False
            saw_syntax = False
            saw_viol = False
            saw_dup = False
            for t in turns:
                obs = str(t.get("observation", ""))
                if t.get("had_syntax_error"):
                    saw_syntax = True
                if t.get("had_policy_violation"):
                    saw_viol = True
                if "DUPLICATE_CALL:" in obs:
                    saw_dup = True
                if "ERROR 503:" in obs:
                    saw_503 = True
                if t.get("recovered_fault"):
                    recovered = True

            if saw_syntax:
                reason_counts["syntax_truncation_or_json"] += 1
                if len(examples["syntax_truncation_or_json"]) < 3:
                    examples["syntax_truncation_or_json"].append({"episode_id": ep_id, "task_id": ep.get("task_id")})
            if saw_viol:
                reason_counts["policy_or_schema_violation"] += 1
                if len(examples["policy_or_schema_violation"]) < 3:
                    examples["policy_or_schema_violation"].append({"episode_id": ep_id, "task_id": ep.get("task_id")})
            if saw_503 and not recovered:
                reason_counts["ignored_503_fault"] += 1
                if len(examples["ignored_503_fault"]) < 3:
                    examples["ignored_503_fault"].append({"episode_id": ep_id, "task_id": ep.get("task_id")})
            if saw_dup:
                reason_counts["duplicate_call_loop"] += 1
                if len(examples["duplicate_call_loop"]) < 3:
                    examples["duplicate_call_loop"].append({"episode_id": ep_id, "task_id": ep.get("task_id")})
            if not (saw_syntax or saw_viol or saw_dup or (saw_503 and not recovered)) and len(turns) >= 8:
                reason_counts["max_turns_budget_exhausted"] += 1
                if len(examples["max_turns_budget_exhausted"]) < 3:
                    examples["max_turns_budget_exhausted"].append({"episode_id": ep_id, "turns": len(turns)})

        return {
            "total_episodes": total,
            "failed_episodes": len(failed),
            "failure_mechanisms": dict(reason_counts),
            "sample_episodes": {k: v for k, v in examples.items() if v},
        }

    @classmethod
    def audit_file(cls, detailed_eval_path: Path) -> dict[str, Any]:
        trajs = json.loads(detailed_eval_path.read_text(encoding="utf-8"))
        return cls.audit_trajectories(trajs)
