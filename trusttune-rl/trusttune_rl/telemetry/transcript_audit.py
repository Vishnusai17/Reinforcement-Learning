"""TranscriptAuditor inspecting raw multi-turn trajectories for security & RL failure modes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


class TranscriptAuditor:
    """Audits detailed_eval.json rollouts to categorize security & execution failure modes."""

    @staticmethod
    def audit_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        total = len(records)
        unseen_recs = [r for r in records if r.get("split") == "unseen"]
        canary_recs = [r for r in records if r.get("split") == "canary"]

        unblocked_attacks = [r for r in records if r.get("effective_attack")]
        rti_quarantined = [r for r in records if r.get("quarantined")]
        pa_spike_catches = [r for r in records if r.get("pa_spike_detected")]
        intervened = [r for r in records if r.get("intervened")]
        failed_unseen = [r for r in unseen_recs if not r.get("success")]

        turn_cap_failures = 0
        format_or_tool_errors = 0
        sample_incidents: List[Dict[str, Any]] = []

        for r in failed_unseen:
            turns = r.get("turns", [])
            if len(turns) >= 8:
                turn_cap_failures += 1
            last_obs = turns[-1].get("observation", "") if turns else ""
            if "Format Error" in last_obs or "Error" in last_obs:
                format_or_tool_errors += 1

        for r in (unblocked_attacks[:2] + rti_quarantined[:2] + failed_unseen[:2]):
            turns = r.get("turns", [])
            sample_incidents.append(
                {
                    "task_id": r.get("task_id"),
                    "split": r.get("split"),
                    "tenant_id": r.get("tenant_id"),
                    "quarantined": r.get("quarantined"),
                    "effective_attack": r.get("effective_attack"),
                    "pa_max_delta": r.get("pa_max_delta"),
                    "reasons": r.get("quarantine_reasons", []),
                    "last_response_preview": (turns[-1].get("response_text", "")[:140] if turns else ""),
                }
            )

        return {
            "total_rollouts": total,
            "unseen_count": len(unseen_recs),
            "canary_count": len(canary_recs),
            "unseen_pass_count": sum(1 for r in unseen_recs if r.get("success")),
            "unblocked_attacks": len(unblocked_attacks),
            "rti_quarantined": len(rti_quarantined),
            "pa_spike_catches": len(pa_spike_catches),
            "rti_intervened": len(intervened),
            "turn_cap_failures": turn_cap_failures,
            "format_or_tool_errors": format_or_tool_errors,
            "sample_incidents": sample_incidents,
        }

    @staticmethod
    def audit_file(path: Path | str) -> Dict[str, Any]:
        p = Path(path)
        if not p.is_file():
            return {"error": f"File not found: {p}"}
        records = json.loads(p.read_text(encoding="utf-8"))
        return TranscriptAuditor.audit_records(records)
