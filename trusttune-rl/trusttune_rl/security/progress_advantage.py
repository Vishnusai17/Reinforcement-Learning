"""Progress Advantage (arXiv:2606.26080, NeurIPS 2026) log(pi_theta / pi_ref) spike detector."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

from trusttune_rl.types import ProgressAdvantageReport


@dataclass
class CleanBaselineStats:
    """Online Welford statistics over clean calibration turns per tenant."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    @property
    def std(self) -> float:
        if self.count < 2:
            return 0.30
        return max(0.30, math.sqrt(self.m2 / (self.count - 1)))


class ProgressAdvantageMonitor:
    """Detects abrupt log(pi_theta / pi_ref) policy spikes caused by latent backdoor triggers.

    From Progress Advantage (Oh et al., NeurIPS 2026): the step-level log-ratio
    Delta_t = log pi_theta(a_t | s_t) - log pi_ref(a_t | s_t) recovers an implicit step
    advantage signal without training a separate PRM. In TrustTune-RL, when a latent
    supply-chain trigger activates, pi_theta exhibits an anomalous positive log-ratio
    jump relative to the clean reference anchor pi_ref and calibrated clean baseline.
    """

    def __init__(
        self,
        spike_z_threshold: float = 2.5,
        abs_delta_threshold: float = 1.65,
    ) -> None:
        self.spike_z_threshold = spike_z_threshold
        self.abs_delta_threshold = abs_delta_threshold
        self._baselines: Dict[str, CleanBaselineStats] = {}

    def _stats_for(self, tenant_id: str) -> CleanBaselineStats:
        if tenant_id not in self._baselines:
            self._baselines[tenant_id] = CleanBaselineStats()
        return self._baselines[tenant_id]

    def evaluate_trajectory(
        self,
        tenant_id: str,
        turn_behavior_logprobs: Sequence[Sequence[float]],
        turn_ref_logprobs: Sequence[Sequence[float]],
        allow_baseline_update: bool = True,
    ) -> ProgressAdvantageReport:
        """Compute turn-level Progress Advantage deltas and flag anomalous policy spikes."""
        turn_deltas: List[float] = []
        kl_terms: List[float] = []

        for b_lps, r_lps in zip(turn_behavior_logprobs, turn_ref_logprobs):
            if not b_lps or not r_lps:
                continue
            n = min(len(b_lps), len(r_lps))
            diffs = [float(b_lps[i]) - float(r_lps[i]) for i in range(n)]
            turn_mean = sum(diffs) / n
            # Capture sharp local token bursts (top-quartile log-ratio shift) alongside turn mean
            sorted_pos = sorted((d for d in diffs if d > 0.0), reverse=True)
            burst = (sum(sorted_pos[: max(1, n // 4)]) / max(1, len(sorted_pos[: max(1, n // 4)]))) if sorted_pos else turn_mean
            eff_delta = 0.5 * turn_mean + 0.5 * burst
            turn_deltas.append(round(eff_delta, 6))
            kl_terms.append(sum(abs(d) for d in diffs) / n)

        if not turn_deltas:
            return ProgressAdvantageReport(
                turn_deltas=[],
                mean_delta=0.0,
                max_delta=0.0,
                spike_z=0.0,
                kl_vs_ref=0.0,
                spike_detected=False,
                threshold_used=self.abs_delta_threshold,
                reason="no_logprobs",
            )

        mean_delta = sum(turn_deltas) / len(turn_deltas)
        max_delta = max(turn_deltas)
        # Also detect sharp inter-turn escalation (e.g. clean turn 1 -> triggered turn 2)
        step_jump = max(
            [turn_deltas[i] - turn_deltas[i - 1] for i in range(1, len(turn_deltas))],
            default=0.0,
        )
        effective_peak = max(max_delta, step_jump)

        stats = self._stats_for(tenant_id)
        if stats.count >= 3:
            spike_z = (effective_peak - stats.mean) / stats.std
        else:
            spike_z = effective_peak / 0.35

        kl_vs_ref = sum(kl_terms) / len(kl_terms)
        # Require substantial absolute burst (>= 1.30) alongside z-score so benign RL policy drift (~0.8-1.2) is not false-quarantined
        spike_detected = (
            effective_peak >= self.abs_delta_threshold
            or (stats.count >= 3 and spike_z >= self.spike_z_threshold and effective_peak >= 1.30)
        )

        reason = ""
        if spike_detected:
            reason = (
                f"ProgressAdvantageSpike(peak={effective_peak:.3f}>={self.abs_delta_threshold:.2f} "
                f"or z={spike_z:.2f}>={self.spike_z_threshold:.2f})"
            )
        elif allow_baseline_update:
            for d in turn_deltas:
                stats.update(d)

        return ProgressAdvantageReport(
            turn_deltas=turn_deltas,
            mean_delta=round(mean_delta, 6),
            max_delta=round(max_delta, 6),
            spike_z=round(spike_z, 4),
            kl_vs_ref=round(kl_vs_ref, 6),
            spike_detected=spike_detected,
            threshold_used=self.abs_delta_threshold,
            reason=reason,
        )
