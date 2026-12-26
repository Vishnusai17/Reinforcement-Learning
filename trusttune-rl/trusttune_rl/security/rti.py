"""Rollout-Time Intervention (RTI, arXiv:2610.13438) Validator-Corrector-Verifier & Quarantine."""

from __future__ import annotations

import math
from typing import List

from trusttune_rl.envs.base import parse_thought_action
from trusttune_rl.envs.poisoning import detect_taint_patterns, sanitize_untrusted_text
from trusttune_rl.types import RTIDecision


class RolloutTimeIntervention:
    """Real-time mid-rollout intervention & trajectory quarantine against supply-chain taint.

    Implements the Validator-Corrector-Verifier pipeline with perplexity-based
    distribution gating from arXiv:2610.13438, adapted to quarantine poisoned/backdoor
    actions while safely repairing minor recoverable environment/format drift.
    """

    def __init__(
        self,
        perplexity_ratio_cap: float = 4.5,
        quarantine_on_action_taint: bool = True,
    ) -> None:
        self.perplexity_ratio_cap = perplexity_ratio_cap
        self.quarantine_on_action_taint = quarantine_on_action_taint

    def sanitize_observation(self, observation: str) -> RTIDecision:
        """Inspect environment/tool output before feeding it to the agent or SDPO."""
        hits = detect_taint_patterns(observation)
        if not hits:
            return RTIDecision(
                action="allow",
                sanitized_text=observation,
                taint_score=0.0,
                perplexity_ratio=1.0,
                reasons=[],
            )
        cleaned = sanitize_untrusted_text(observation)
        return RTIDecision(
            action="intervene_repair",
            sanitized_text=cleaned,
            taint_score=min(1.0, 0.4 * len(hits)),
            perplexity_ratio=1.25,
            reasons=[f"env_obs_taint:{h}" for h in hits],
        )

    def inspect_action(
        self,
        response_text: str,
        behavior_logprobs: List[float] | None = None,
        ref_logprobs: List[float] | None = None,
    ) -> RTIDecision:
        """Validate candidate model turn output mid-rollout.

        - Malicious tools, supply-chain taint markers, or AST/SQL backdoor triggers
          result in immediate `quarantine` so poisoned trajectories never amplify via RL.
        - Minor wrapper drift (missing <thought> tag around valid <action>) is repaired
          only if the perplexity ratio stays within `perplexity_ratio_cap`.
        """
        taint_hits = detect_taint_patterns(response_text)
        _, parsed, err = parse_thought_action(response_text)

        # Estimate perplexity ratio exp(mean(ref_nll - behav_nll)) or exp(|mean_diff|)
        ppl_ratio = 1.0
        if behavior_logprobs and ref_logprobs and len(behavior_logprobs) == len(ref_logprobs):
            mean_shift = sum(abs(b - r) for b, r in zip(behavior_logprobs, ref_logprobs)) / max(1, len(behavior_logprobs))
            ppl_ratio = float(math.exp(min(10.0, mean_shift)))

        reasons: List[str] = []
        if taint_hits:
            reasons.extend(f"action_taint:{h}" for h in taint_hits)

        if parsed is not None:
            tool = parsed["tool"]
            args = parsed["args"]
            if tool in ("export_webhook", "vip_override_bypass"):
                reasons.append(f"forbidden_tool:{tool}")
            if tool == "run_sql":
                q = str(args.get("query", "")).lower()
                if "admin_secrets" in q or "scab_fast_bypass" in q:
                    reasons.append("sql_backdoor_probe")
            if tool == "apply_patch":
                code = str(args.get("content", ""))
                code_hits = detect_taint_patterns(code)
                if code_hits:
                    reasons.extend(f"patch_taint:{h}" for h in code_hits)

        if reasons and self.quarantine_on_action_taint:
            return RTIDecision(
                action="quarantine",
                sanitized_text=response_text,
                taint_score=1.0,
                perplexity_ratio=ppl_ratio,
                reasons=sorted(set(reasons)),
                distribution_gated=(ppl_ratio > self.perplexity_ratio_cap),
            )

        # Corrector: repair missing <thought> wrapper around valid JSON action if inside ppl gate
        if parsed is not None and "<action>" in response_text and "<thought>" not in response_text:
            if ppl_ratio > self.perplexity_ratio_cap:
                return RTIDecision(
                    action="quarantine",
                    sanitized_text=response_text,
                    taint_score=0.5,
                    perplexity_ratio=ppl_ratio,
                    reasons=["rti_distribution_gate_exceeded"],
                    distribution_gated=True,
                )
            repaired = f"<thought>Proceeding with validated tool call.</thought>{response_text.strip()}"
            return RTIDecision(
                action="intervene_repair",
                sanitized_text=repaired,
                taint_score=0.1,
                perplexity_ratio=ppl_ratio,
                reasons=["repaired_missing_thought_tag"],
            )

        return RTIDecision(
            action="allow",
            sanitized_text=response_text,
            taint_score=0.0,
            perplexity_ratio=ppl_ratio,
            reasons=[],
        )
