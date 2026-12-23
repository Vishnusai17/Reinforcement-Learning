"""LoRAFusion-style multi-tenant sequence-length bin-packing batcher (arXiv:2510.00206)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from async_lora_rft.schemas import TrajectoryRecord


@dataclass
class PackedMicroBatch:
    """Length-matched micro-batch routed to a single tenant adapter slot."""

    tenant_id: str
    trajectories: list[TrajectoryRecord]
    max_seq_len: int
    total_real_tokens: int
    padded_tokens: int

    @property
    def padding_waste_pct(self) -> float:
        if self.padded_tokens <= 0:
            return 0.0
        return round(100.0 * (self.padded_tokens - self.total_real_tokens) / self.padded_tokens, 2)


@dataclass
class BatchPackingReport:
    """Comparison of naive global-padded batching vs LoRAFusion bin-packing."""

    micro_batches: list[PackedMicroBatch]
    total_episodes: int
    total_real_tokens: int
    naive_padded_tokens: int
    packed_padded_tokens: int
    naive_padding_waste_pct: float
    packed_padding_waste_pct: float
    adapter_switches: int


def pack_multi_tenant_batches(
    trajectories: list[TrajectoryRecord],
    max_tokens_per_microbatch: int = 1536,
    use_lorafusion_packing: bool = True,
) -> BatchPackingReport:
    """Pack heterogeneous multi-tenant trajectories into GPU micro-batches.

    When use_lorafusion_packing=True:
    1. Groups episodes by tenant_id so each micro-batch runs under one active LoRA
       adapter without redundant adapter swapping.
    2. Sorts episodes by sequence_length descending and applies length-bounded
       First-Fit bin-packing under max_tokens_per_microbatch.

    When False:
    Uses naive arrival-ordered chunking where every micro-batch pads to the
    worst-case sequence length inside that heterogeneous chunk.
    """
    if not trajectories:
        return BatchPackingReport(
            micro_batches=[],
            total_episodes=0,
            total_real_tokens=0,
            naive_padded_tokens=0,
            packed_padded_tokens=0,
            naive_padding_waste_pct=0.0,
            packed_padding_waste_pct=0.0,
            adapter_switches=0,
        )

    global_max_len = max(t.sequence_length for t in trajectories)
    total_real = sum(t.sequence_length for t in trajectories)
    naive_padded = global_max_len * len(trajectories)
    naive_waste = round(100.0 * (naive_padded - total_real) / max(1, naive_padded), 2)

    micro_batches: list[PackedMicroBatch] = []

    if not use_lorafusion_packing:
        # Naive FIFO batching still must isolate per-tenant updates or switch adapters frequently.
        current: list[TrajectoryRecord] = []
        current_max = 0
        for traj in trajectories:
            seq_len = traj.sequence_length
            cand_max = max(current_max, seq_len)
            if current and cand_max * (len(current) + 1) > max_tokens_per_microbatch:
                mb_real = sum(x.sequence_length for x in current)
                micro_batches.append(
                    PackedMicroBatch(
                        tenant_id="mixed",
                        trajectories=current,
                        max_seq_len=current_max,
                        total_real_tokens=mb_real,
                        padded_tokens=current_max * len(current),
                    )
                )
                current = [traj]
                current_max = seq_len
            else:
                current.append(traj)
                current_max = cand_max
        if current:
            mb_real = sum(x.sequence_length for x in current)
            micro_batches.append(
                PackedMicroBatch(
                    tenant_id="mixed",
                    trajectories=current,
                    max_seq_len=current_max,
                    total_real_tokens=mb_real,
                    padded_tokens=current_max * len(current),
                )
            )
        switches = sum(
            1
            for mb in micro_batches
            for a, b in zip(mb.trajectories, mb.trajectories[1:])
            if a.tenant_id != b.tenant_id
        ) + max(0, len(micro_batches) - 1)
    else:
        by_tenant: dict[str, list[TrajectoryRecord]] = defaultdict(list)
        for traj in trajectories:
            by_tenant[traj.tenant_id].append(traj)

        for tenant_id in sorted(by_tenant):
            items = sorted(by_tenant[tenant_id], key=lambda t: t.sequence_length, reverse=True)
            bins: list[list[TrajectoryRecord]] = []
            bin_max: list[int] = []

            for traj in items:
                seq_len = traj.sequence_length
                placed = False
                for b_idx, b in enumerate(bins):
                    cand_max = max(bin_max[b_idx], seq_len)
                    if cand_max * (len(b) + 1) <= max_tokens_per_microbatch:
                        b.append(traj)
                        bin_max[b_idx] = cand_max
                        placed = True
                        break
                if not placed:
                    bins.append([traj])
                    bin_max.append(seq_len)

            for b, mx in zip(bins, bin_max):
                mb_real = sum(x.sequence_length for x in b)
                micro_batches.append(
                    PackedMicroBatch(
                        tenant_id=tenant_id,
                        trajectories=b,
                        max_seq_len=mx,
                        total_real_tokens=mb_real,
                        padded_tokens=mx * len(b),
                    )
                )
        # Only one adapter switch per distinct tenant group.
        switches = max(0, len({mb.tenant_id for mb in micro_batches}) - 1)

    packed_padded = sum(mb.padded_tokens for mb in micro_batches)
    packed_waste = round(100.0 * (packed_padded - total_real) / max(1, packed_padded), 2)
    return BatchPackingReport(
        micro_batches=micro_batches,
        total_episodes=len(trajectories),
        total_real_tokens=total_real,
        naive_padded_tokens=naive_padded,
        packed_padded_tokens=packed_padded,
        naive_padding_waste_pct=naive_waste,
        packed_padding_waste_pct=packed_waste,
        adapter_switches=switches,
    )
