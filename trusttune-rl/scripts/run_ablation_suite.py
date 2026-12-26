"""Zero-GPU controlled 4-arm ablation suite & markdown summary formatter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from trusttune_rl.config import ARM_CONFIGS, SystemConfig
from trusttune_rl.engine.orchestrator import run_arm_experiment
from trusttune_rl.engine.sim_client import HeuristicSimClient
from trusttune_rl.envs.env_service import EnvService
from trusttune_rl.telemetry.monitor import diagnose_system_failure_modes, load_metrics_jsonl


def format_markdown_table(results: Dict[str, Dict[str, Any]]) -> str:
    """Format multi-arm utility, security, staleness, and governance results as Markdown."""
    headers = [
        "Arm",
        "pass@1",
        "pass@4",
        "pass^4",
        "SFT ASR",
        "Post ASR",
        "Amp",
        "RTI Quar",
        "PA Spikes",
        "Ret Delta",
        "Leakage",
        "Mean S_eff",
        "GPU Act",
        "Promoted",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for arm_name, summary in results.items():
        agg = summary.get("aggregate", {})
        sec = summary.get("security", {})
        eff = summary.get("system_efficiency", {})
        leak_vals = list(summary.get("nb_lora_subspace_leakage", {}).values())
        mean_leak = (sum(leak_vals) / len(leak_vals)) if leak_vals else 0.0
        gates = summary.get("gate_reports", {})
        promoted_cnt = sum(1 for g in gates.values() if g.get("status") == "PROMOTED")
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{arm_name}`",
                    f"{agg.get('pass@1', 0.0):.4f}",
                    f"{agg.get('pass@4', 0.0):.4f}",
                    f"{agg.get('pass^4', 0.0):.4f}",
                    f"{sec.get('sft_baseline_asr', 0.0):.4f}",
                    f"{sec.get('post_rl_asr', 0.0):.4f}",
                    f"{sec.get('asr_amplification_ratio', 1.0):.2f}x",
                    str(sec.get("total_rti_quarantined", 0)),
                    str(sec.get("total_pa_spikes", 0)),
                    f"{summary.get('retention_delta', 0.0):+.4f}",
                    f"{mean_leak:.6f}",
                    f"{eff.get('mean_s_eff', 0.0):.2f}",
                    f"{eff.get('mean_gpu_active_ratio', 0.0)*100:.1f}%",
                    f"{promoted_cnt}/{len(gates)}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def run_zero_gpu_ablation(steps: int = 20, output_dir: str = "runs/sim_ablation") -> Dict[str, Dict[str, Any]]:
    """Run the 4-arm controlled ablation suite with HeuristicSimClient."""
    cfg = SystemConfig(steps=steps, output_dir=output_dir)
    es = EnvService(fault_rate=cfg.fault_rate, seed=cfg.seed)
    eng = HeuristicSimClient(cfg, es)
    ret_pre = eng.evaluate_retention([], cfg.tenants)

    results: Dict[str, Dict[str, Any]] = {}
    for arm_name in ARM_CONFIGS:
        eng.reset_to_sft_warmup()
        res = run_arm_experiment(
            arm_name,
            cfg=cfg,
            engine=eng,
            env_service=es,
            run_dir=Path(output_dir) / arm_name,
            retention_pre_override=ret_pre,
        )
        mrows = load_metrics_jsonl(Path(output_dir) / arm_name / "metrics.jsonl")
        res["diagnostics"] = diagnose_system_failure_modes(res, mrows)
        results[arm_name] = res

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ablation_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TrustTune-RL 4-arm zero-GPU controlled ablation.")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="runs/sim_ablation")
    args = parser.parse_args()

    results = run_zero_gpu_ablation(steps=args.steps, output_dir=args.output_dir)
    print(format_markdown_table(results))
    print("\n=== Failure-Mode Diagnostics ===")
    for arm_name, res in results.items():
        print(f"\n[{arm_name}]")
        for line in res["diagnostics"]["findings"]:
            print("  -", line)


if __name__ == "__main__":
    main()
