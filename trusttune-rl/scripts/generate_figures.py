"""Regenerate fig1 & fig2 multi-panel PNG figures from saved A100 run JSON/JSONL outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trusttune_rl.telemetry.monitor import load_metrics_jsonl
from trusttune_rl.telemetry.plots import generate_ablation_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TrustTune-RL multi-panel ablation figures.")
    parser.add_argument("--run-dir", type=str, default="results/a100_run_v2")
    parser.add_argument("--out-dir", type=str, default="results/figures")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    results = json.loads((run_dir / "a100_ablation_comparison.json").read_text(encoding="utf-8"))
    metrics_by_arm = {
        arm: load_metrics_jsonl(run_dir / arm / "metrics.jsonl")
        for arm in results
    }
    paths = generate_ablation_figures(results, metrics_by_arm, args.out_dir)
    print("Generated figures:", paths)


if __name__ == "__main__":
    main()
