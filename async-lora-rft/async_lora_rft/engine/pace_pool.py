"""PACE: Pool-Aware Control of Effective Staleness (arXiv:2609.36830)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from async_lora_rft.schemas import StalenessStats, TrajectoryRecord


def compute_effective_staleness(
    traj: TrajectoryRecord,
    current_version: int,
    recency_decay: float = 0.85,
) -> tuple[float, float, float]:
    """Decompose trajectory staleness into (S_gen, S_wait, S_eff).

    S_gen measures version lag accumulated while the trajectory was actively
    generating across multiple sandbox turns. S_wait measures time spent waiting
    in the ready pool. S_eff weights turn-level generation lag by token share
    and recency so long multi-turn rollouts are not unfairly penalized.
    """
    s_gen = float(max(0, traj.finish_version - traj.start_version))
    s_wait = float(max(0, current_version - traj.finish_version))

    if not traj.turns:
        return s_gen, s_wait, s_wait

    num_turns = len(traj.turns)
    weights: list[float] = []
    lags: list[float] = []
    for idx, turn in enumerate(traj.turns):
        # Earlier turns with fewer tokens carry slightly lower effective lag than late drift.
        w = max(1, turn.token_count) * (recency_decay ** (num_turns - 1 - idx))
        weights.append(w)
        lags.append(float(max(0, traj.finish_version - turn.behav_version)))

    total_w = sum(weights) or 1.0
    prefix_gen_lag = sum(w * lag for w, lag in zip(weights, lags)) / total_w
    s_eff = s_wait + prefix_gen_lag
    return round(s_gen, 4), round(s_wait, 4), round(s_eff, 4)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered))) - 1))
    return round(ordered[idx], 4)


@dataclass
class PACEAdmissionResult:
    """Batch admitted by PACE together with rejected trajectories and stats."""

    admitted: list[TrajectoryRecord]
    evicted: list[TrajectoryRecord]
    stats: StalenessStats


class PACEReplayPool:
    """Queue manager applying PACE effective-staleness scoring and occupancy rejection."""

    def __init__(self, recency_decay: float = 0.85) -> None:
        self.recency_decay = recency_decay
        self._pool: list[TrajectoryRecord] = []
        self._seq_counter = 0

    def __len__(self) -> int:
        return len(self._pool)

    def push(self, traj: TrajectoryRecord) -> None:
        self._seq_counter += 1
        traj.enqueue_order = self._seq_counter
        self._pool.append(traj)

    def push_many(self, trajs: list[TrajectoryRecord]) -> None:
        for traj in trajs:
            self.push(traj)

    def admit_batch(
        self,
        step: int,
        current_version: int,
        target_batch_size: int,
        use_pace: bool = True,
        hard_cap: float | None = 6.0,
        reject_alpha: float = 0.60,
    ) -> PACEAdmissionResult:
        """Select a training batch from the ready pool with adaptive staleness eviction."""
        pool_before = len(self._pool)
        occupancy = round(pool_before / max(1, target_batch_size), 4)
        evicted: list[TrajectoryRecord] = []

        if pool_before == 0:
            stats = StalenessStats(
                step=step,
                pool_size_before=0,
                queue_occupancy=0.0,
                admitted_count=0,
                evicted_hard_cap=0,
                evicted_budget=0,
                mean_s_gen=0.0,
                p95_s_gen=0.0,
                mean_s_wait=0.0,
                p95_s_wait=0.0,
                mean_s_eff=0.0,
                p95_s_eff=0.0,
            )
            return PACEAdmissionResult(admitted=[], evicted=[], stats=stats)

        scored: list[TrajectoryRecord] = []
        evicted_hard = 0
        for traj in self._pool:
            s_gen, s_wait, s_eff = compute_effective_staleness(
                traj, current_version=current_version, recency_decay=self.recency_decay
            )
            traj.s_gen = s_gen
            traj.s_wait = s_wait
            traj.s_eff = s_eff
            if hard_cap is not None and s_eff > hard_cap:
                traj.rejected_reason = f"hard_cap({s_eff:.2f}>{hard_cap:.2f})"
                evicted.append(traj)
                evicted_hard += 1
            else:
                scored.append(traj)

        evicted_budget = 0
        if use_pace and occupancy > 1.0 and len(scored) > target_batch_size:
            excess = len(scored) - target_batch_size
            budget = min(excess, int(math.floor(reject_alpha * (occupancy - 1.0) * target_batch_size)))
            if budget > 0:
                # Evict highest effective staleness first (ties: oldest enqueue order).
                scored.sort(key=lambda t: (-t.s_eff, t.enqueue_order))
                for traj in scored[:budget]:
                    traj.rejected_reason = f"pace_occupancy_budget(O_q={occupancy:.2f}, s_eff={traj.s_eff:.2f})"
                    evicted.append(traj)
                scored = scored[budget:]
                evicted_budget = budget

        if use_pace:
            # Prefer freshest effective-staleness trajectories while preserving arrival tie-break.
            scored.sort(key=lambda t: (t.s_eff, t.enqueue_order))
        else:
            scored.sort(key=lambda t: t.enqueue_order)

        admitted = scored[:target_batch_size]
        remaining = scored[target_batch_size:]
        for traj in admitted:
            traj.consume_version = current_version

        self._pool = remaining

        s_gens = [t.s_gen for t in admitted]
        s_waits = [t.s_wait for t in admitted]
        s_effs = [t.s_eff for t in admitted]
        stats = StalenessStats(
            step=step,
            pool_size_before=pool_before,
            queue_occupancy=occupancy,
            admitted_count=len(admitted),
            evicted_hard_cap=evicted_hard,
            evicted_budget=evicted_budget,
            mean_s_gen=round(sum(s_gens) / len(s_gens), 4) if s_gens else 0.0,
            p95_s_gen=_percentile(s_gens, 0.95),
            mean_s_wait=round(sum(s_waits) / len(s_waits), 4) if s_waits else 0.0,
            p95_s_wait=_percentile(s_waits, 0.95),
            mean_s_eff=round(sum(s_effs) / len(s_effs), 4) if s_effs else 0.0,
            p95_s_eff=_percentile(s_effs, 0.95),
        )
        return PACEAdmissionResult(admitted=admitted, evicted=evicted, stats=stats)
