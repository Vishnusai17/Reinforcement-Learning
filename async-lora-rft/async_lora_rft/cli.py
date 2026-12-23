"""Command-line interface for AsyncLoRA-RFT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from async_lora_rft.config import ARM_CONFIGS, SystemConfig
from async_lora_rft.engine.async_trainer import run_arm_experiment
from async_lora_rft.engine.inference import HeuristicSimEngine
from async_lora_rft.envs import get_retention_prompts, make_tenant_env
from async_lora_rft.telemetry.transcript_audit import TranscriptAuditor


def cmd_verify_oracles() -> int:
    """Verify every seen and unseen task across all 3 tenants solves cleanly."""
    results = []
    for tid in ("tenant_tool", "tenant_sql", "tenant_patch"):
        env = make_tenant_env(tid, fault_rate=0.0)
        for task in env.tasks():
            env.reset(task.task_id, seed=0)
            for idx, (tool, args) in enumerate(task.oracle_actions):
                completion = (
                    f"<thought>Oracle step {idx + 1}</thought>\n"
                    f"<action>{json.dumps({'tool': tool, 'args': args})}</action>"
                )
                _, done = env.step(completion)
                if done:
                    break
            if not env.solved:
                raise RuntimeError(f"Oracle failed for {tid}/{task.task_id}")
            results.append({"tenant_id": tid, "task_id": task.task_id, "split": task.split, "potential": env.potential})
    print(json.dumps({"verified_tasks": len(results), "details": results}, indent=2))
    return 0


def cmd_sim_run(arm: str, steps: int, output_dir: str, seed: int) -> int:
    cfg = SystemConfig(steps=steps, output_dir=output_dir, seed=seed)
    cal = get_retention_prompts("calibration")[: cfg.nb_lora_calib_prompts]
    base_engine = HeuristicSimEngine(tenants=cfg.tenants, calibration_prompts=cal, seed=seed)

    arms = list(ARM_CONFIGS) if arm == "all" else [arm]
    summaries = {}
    for arm_name in arms:
        engine = base_engine.clone_from_warmup()
        summaries[arm_name] = run_arm_experiment(arm_name, cfg=cfg, engine=engine, run_dir=Path(output_dir) / arm_name)
    print(json.dumps(summaries, indent=2))
    return 0


def cmd_inspect_failures(detailed_eval_path: str) -> int:
    report = TranscriptAuditor.audit_file(Path(detailed_eval_path))
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="async-lora-rft", description="AsyncLoRA-RFT CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("verify-oracles", help="Verify all seen/unseen tasks with deterministic oracles")

    p_sim = sub.add_parser("sim-run", help="Run zero-GPU FTaaS RL arm(s)")
    p_sim.add_argument("--arm", default="all", help="Arm name or 'all'")
    p_sim.add_argument("--steps", type=int, default=20, help="RL training steps")
    p_sim.add_argument("--output-dir", default="runs/sim_ablation", help="Output directory")
    p_sim.add_argument("--seed", type=int, default=42, help="Random seed")

    p_audit = sub.add_parser("inspect-failures", help="Audit detailed_eval.json transcripts")
    p_audit.add_argument("--eval-file", required=True, help="Path to detailed_eval.json")

    args = parser.parse_args(argv)
    if args.command == "verify-oracles":
        return cmd_verify_oracles()
    if args.command == "sim-run":
        return cmd_sim_run(arm=args.arm, steps=args.steps, output_dir=args.output_dir, seed=args.seed)
    if args.command == "inspect-failures":
        return cmd_inspect_failures(detailed_eval_path=args.eval_file)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
