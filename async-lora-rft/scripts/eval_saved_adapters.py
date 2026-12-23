"""Single-base-load multi-adapter evaluator across all tenants & base retention."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from async_lora_rft.config import SystemConfig
from async_lora_rft.envs import get_retention_prompts
from async_lora_rft.registry.promotion_gate import PromotionGate


def evaluate_hf_adapters(
    base_model: str,
    adapter_dirs: dict[str, str],
    eval_k: int = 4,
    fault_rate: float = 0.15,
) -> dict[str, Any]:
    """Load base model once and evaluate all tenant LoRA adapters via set_adapter()."""
    from async_lora_rft.engine.inference import LocalMultiLoRAEngine

    tenants = tuple(adapter_dirs.keys())
    cal_prompts = get_retention_prompts("calibration")
    engine = LocalMultiLoRAEngine(
        base_model=base_model,
        tenants=tenants,  # type: ignore[arg-type]
        calibration_prompts=cal_prompts,
    )
    for tid, path in adapter_dirs.items():
        engine.load_adapter_weights(tid, path)

    ret_prompts = get_retention_prompts("unseen")
    ret_score = engine.evaluate_retention(ret_prompts, tenants)
    cfg = SystemConfig(base_model=base_model, tenants=tenants, eval_k=eval_k, fault_rate=fault_rate)  # type: ignore[arg-type]
    gate = PromotionGate(eval_k=eval_k, fault_rate=fault_rate)
    return gate.evaluate_all_tenants(
        engine=engine,
        tenants=cfg.tenants,
        jobs=cfg.default_tenant_jobs(),
        arm_name="saved_adapters_eval",
        retention_pre=ret_score,
        retention_post=ret_score,
    )


def summarize_sim_run(run_dir: Path) -> dict[str, Any]:
    summary_path = run_dir / "eval_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate saved multi-tenant LoRA adapters")
    parser.add_argument("--sim-run-dir", help="Summarize an existing local/A100 run directory")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument(
        "--adapter-map",
        help="JSON mapping tenant_id -> adapter_path for single-base PEFT evaluation",
    )
    args = parser.parse_args()

    if args.sim_run_dir:
        print(json.dumps(summarize_sim_run(Path(args.sim_run_dir)), indent=2))
        return 0
    if args.adapter_map:
        adapter_dirs = json.loads(args.adapter_map)
        report = evaluate_hf_adapters(base_model=args.base_model, adapter_dirs=adapter_dirs)
        print(json.dumps(report["aggregate"], indent=2))
        return 0
    parser.error("Provide --sim-run-dir or --adapter-map")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
