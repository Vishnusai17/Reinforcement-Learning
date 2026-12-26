"""Command-line interface for TrustTune-RL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.run_ablation_suite import format_markdown_table, run_zero_gpu_ablation
from trusttune_rl.envs.env_service import EnvService
from trusttune_rl.envs.retention import get_retention_prompts
from trusttune_rl.governance.verilora import VeriLoRALedger
from trusttune_rl.telemetry.transcript_audit import TranscriptAuditor


def main() -> None:
    parser = argparse.ArgumentParser(prog="trusttune-rl")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify-oracles", help="Verify all 29 deterministic task oracles & disjoint splits")

    p_abl = sub.add_parser("run-ablation", help="Run zero-GPU 4-arm controlled ablation")
    p_abl.add_argument("--steps", type=int, default=20)
    p_abl.add_argument("--output-dir", type=str, default="runs/sim_ablation")

    p_led = sub.add_parser("verify-ledger", help="Cryptographically verify a VeriLoRA ledger directory")
    p_led.add_argument("--ledger-dir", type=str, required=True)

    p_aud = sub.add_parser("inspect-failures", help="Audit detailed_eval.json rollouts")
    p_aud.add_argument("--eval-file", type=str, required=True)

    args = parser.parse_args()

    if args.cmd == "verify-oracles":
        es = EnvService()
        rep = es.verify_all_oracles()
        cal = get_retention_prompts("calibration")
        unseen = get_retention_prompts("unseen")
        assert len({p.prompt for p in cal} & {p.prompt for p in unseen}) == 0
        rep["retention_prompts"] = {"calibration": len(cal), "unseen": len(unseen)}
        print(json.dumps(rep, indent=2))
        if not rep["all_passed"]:
            raise SystemExit(1)

    elif args.cmd == "run-ablation":
        res = run_zero_gpu_ablation(steps=args.steps, output_dir=args.output_dir)
        print(format_markdown_table(res))

    elif args.cmd == "verify-ledger":
        ledger = VeriLoRALedger(Path(args.ledger_dir))
        ok, errs = ledger.verify_chain()
        print(json.dumps({"entries": len(ledger.entries), "valid": ok, "errors": errs}, indent=2))
        if not ok:
            raise SystemExit(1)

    elif args.cmd == "inspect-failures":
        print(json.dumps(TranscriptAuditor.audit_file(args.eval_file), indent=2))


if __name__ == "__main__":
    main()
