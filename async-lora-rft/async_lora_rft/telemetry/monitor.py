"""Zero-overhead cgroup RAM, GPU VRAM, queue occupancy, and throughput telemetry."""

from __future__ import annotations

import json
import resource
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def read_host_memory_mb() -> float:
    """Read Linux cgroup v2/v1 RSS memory if in container, else process max RSS in MB."""
    for cgroup_file in (
        Path("/sys/fs/cgroup/memory.current"),
        Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        if cgroup_file.exists():
            try:
                raw = cgroup_file.read_text(encoding="utf-8").strip()
                if raw.isdigit():
                    return round(int(raw) / (1024.0 * 1024.0), 2)
            except OSError:
                pass
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KiB.
    if rss > 10_000_000:
        return round(rss / (1024.0 * 1024.0), 2)
    return round(rss / 1024.0, 2)


def read_gpu_vram_mb() -> float:
    """Return active GPU VRAM allocation in MB if CUDA is available."""
    if torch is not None and torch.cuda.is_available():
        return round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    return 0.0


class TelemetryMonitor:
    """Append-only JSONL telemetry monitor for async RL pod health & SLOs."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("", encoding="utf-8")

    def record_step(
        self,
        step: int,
        arm: str,
        queue_occupancy: float,
        mean_s_eff: float,
        gpu_active_ratio: float,
        tokens_per_sec: float,
        padding_waste_pct: float,
    ) -> dict[str, Any]:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": step,
            "arm": arm,
            "host_ram_mb": read_host_memory_mb(),
            "gpu_vram_mb": read_gpu_vram_mb(),
            "queue_occupancy": queue_occupancy,
            "mean_s_eff": mean_s_eff,
            "gpu_active_ratio": gpu_active_ratio,
            "tokens_per_sec": tokens_per_sec,
            "padding_waste_pct": padding_waste_pct,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")
        return payload
