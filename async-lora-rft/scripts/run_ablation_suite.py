"""Run the controlled 4-arm ablation suite from an identical shared sft_warmup state."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from async_lora_rft.config import ARM_CONFIGS, SystemConfig
from async_lora_rft.engine.async_trainer import run_arm_experiment
from async_lora_rft.engine.inference import HeuristicSimEngine
from async_lora_rft.envs import get_retention_prompts
from async_lora_rft.telemetry.transcript_audit import TranscriptAuditor


def run_ablation(steps: int = 24, output_dir: str = "runs/ablation_suite", seed: int = 42) -> dict[str, Any]:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cfg = SystemConfig(steps=steps, output_dir=str(out_root), seed=seed)
    cal = get_retention_prompts("calibration")[: cfg.nb_lora_calib_prompts]
    base_warmup = HeuristicSimEngine(tenants=cfg.tenants, calibration_prompts=cal, seed=seed)

    comparison: dict[str, Any] = {}
    for arm_name in ARM_CONFIGS:
        engine = base_warmup.clone_from_warmup()
        arm_dir = out_root / arm_name
        summary = run_arm_experiment(arm_name, cfg=cfg, engine=engine, run_dir=arm_dir)
        audit = TranscriptAuditor.audit_file(arm_dir / "detailed_eval.json")
        summary["transcript_audit"] = audit
        comparison[arm_name] = summary

    (out_root / "ablation_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return comparison


def format_markdown_table(comparison: dict[str, Any]) -> str:
    lines = [
        "| Arm | pass@1 | pass@4 | pass^4 | Viol | Syn | Ret Delta | GPU Active | Tok/s | Pad Waste % | Mean S_eff |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_name, s in comparison.items():
        agg = s["aggregate"]
        eff = s["system_efficiency"]
        lines.append(
            f"| `{arm_name}` | {agg['pass@1']:.4f} | {agg['pass@4']:.4f} | {agg['pass^4']:.4f} | "
            f"{agg['violations']} | {agg['syntax_errors']} | {s['retention_delta']:+.4f} | "
            f"{eff['mean_gpu_active_ratio']:.2%} | {eff['mean_tokens_per_sec']:.1f} | "
            f"{eff['mean_packed_padding_waste_pct']:.2f}% | {eff['mean_s_eff']:.2f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 4-arm AsyncLoRA-RFT ablation suite")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--output-dir", default="runs/ablation_suite")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    comp = run_ablation(steps=args.steps, output_dir=args.output_dir, seed=args.seed)
    print(format_markdown_table(comp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
