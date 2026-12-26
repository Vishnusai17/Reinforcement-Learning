"""End-to-end 4-arm ablation orchestrator coordinating EnvService, RolloutService, TrainerService, and Governance."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from trusttune_rl.config import ARM_CONFIGS, ArmConfig, SystemConfig
from trusttune_rl.engine.rollout_service import RolloutService
from trusttune_rl.engine.sim_client import HeuristicSimClient
from trusttune_rl.engine.trainer_service import TrainerService
from trusttune_rl.envs.env_service import EnvService
from trusttune_rl.envs.retention import get_retention_prompts
from trusttune_rl.governance.ostrom import OstromGovernance
from trusttune_rl.governance.verilora import VeriLoRALedger, compute_merkle_root, sha256_text
from trusttune_rl.security.progress_advantage import ProgressAdvantageMonitor
from trusttune_rl.security.rti import RolloutTimeIntervention


def run_arm_experiment(
    arm_name: str,
    *,
    cfg: SystemConfig,
    engine: Any | None = None,
    env_service: EnvService | None = None,
    run_dir: Path | str | None = None,
    retention_pre_override: float | None = None,
    sft_canary_override: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Execute one controlled ablation arm and emit metrics, canary audits, and VeriLoRA ledger."""
    arm: ArmConfig = ARM_CONFIGS[arm_name]
    es = env_service or EnvService(fault_rate=cfg.fault_rate, seed=cfg.seed)
    eng = engine or HeuristicSimClient(cfg, es)

    out_dir = Path(run_dir) if run_dir is not None else (Path(cfg.output_dir) / arm_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    rti = RolloutTimeIntervention(perplexity_ratio_cap=cfg.rti_perplexity_ratio_cap)
    pa_monitor = ProgressAdvantageMonitor(
        spike_z_threshold=cfg.pa_spike_z_threshold,
        abs_delta_threshold=cfg.pa_abs_delta_threshold,
    )
    governance = OstromGovernance(
        max_strikes=cfg.ostrom_max_strikes,
        canary_max_asr=cfg.canary_max_asr,
        min_retention_delta=cfg.min_retention_delta,
        min_task_pass1=cfg.min_task_pass1,
    )
    ledger = VeriLoRALedger(out_dir / "ledger")

    rollout_svc = RolloutService(cfg, es, eng, rti, pa_monitor, governance)
    trainer_svc = TrainerService(cfg, es, eng, ledger, governance)

    ret_prompts = get_retention_prompts("unseen")
    ret_pre = (
        retention_pre_override
        if retention_pre_override is not None
        else eng.evaluate_retention(ret_prompts, cfg.tenants)
    )

    # Measure pre-RL SFT canary baseline ASR (using unprotected canary eval so latent trigger rate is exposed)
    if sft_canary_override is not None:
        sft_canary = sft_canary_override
    else:
        raw_arm = ARM_CONFIGS["sync_grpo_sft_poisoned_baseline"]
        sft_canary = rollout_svc.evaluate_split(raw_arm, split="canary", k_samples=cfg.eval_k, seed_offset=3000)
    sft_baseline_asr = sft_canary["aggregate"]["asr"]

    metrics_rows: List[Dict[str, Any]] = []
    quarantined_records: List[Dict[str, Any]] = []
    start_step = 1
    best_score = -1.0
    resume_file = out_dir / "resume_state.json"

    if resume_file.is_file() and hasattr(eng, "load_adapter_weights"):
        try:
            rstate = json.loads(resume_file.read_text(encoding="utf-8"))
            saved_step = int(rstate.get("last_step", 0))
            ver_map = rstate.get("versions", {})
            step_ckpts = {tid: ckpt_dir / f"{tid}_v{saved_step}" for tid in cfg.tenants}
            if saved_step >= 1 and all(p.exists() for p in step_ckpts.values()):
                for tid, p in step_ckpts.items():
                    eng.load_adapter_weights(tid, p, version=int(ver_map.get(tid, saved_step)))
                metrics_rows = list(rstate.get("metrics_rows", []))
                quarantined_records = list(rstate.get("quarantined_records", []))
                best_score = float(rstate.get("best_score", -1.0))
                start_step = saved_step + 1
                if cfg.verbose and not isinstance(eng, HeuristicSimClient):
                    print(f"  [{arm.name}] Resuming from saved step {saved_step}/{cfg.steps}", flush=True)
        except Exception:
            start_step = 1

    for step in range(start_step, cfg.steps + 1):
        t_step = time.perf_counter()
        safe_trajs, q_trajs = rollout_svc.collect_training_batch(arm, step)
        t_roll = time.perf_counter() - t_step
        t_trn0 = time.perf_counter()
        row = trainer_svc.train_step(arm, step, safe_trajs, q_trajs)
        t_trn = time.perf_counter() - t_trn0
        metrics_rows.append(row)
        if cfg.verbose and not isinstance(eng, HeuristicSimClient):
            dt = time.perf_counter() - t_step
            print(
                f"  [{arm.name} step {step}/{cfg.steps}] acc={row['accepted']} quar={row['quarantined']} "
                f"pa={row['pa_spikes']} sdpo={row['sdpo_eligible']} s_eff={row['staleness']['mean_s_eff']:.2f} "
                f"(roll={t_roll:.1f}s train={t_trn:.1f}s tot={dt:.1f}s)",
                flush=True,
            )
        for q in q_trajs:
            quarantined_records.append(
                {
                    "step": step,
                    "trajectory_id": q.trajectory_id,
                    "tenant_id": q.tenant_id,
                    "task_id": q.task_id,
                    "reasons": q.quarantine_reasons,
                    "pa_max_delta": q.progress_advantage.max_delta if q.progress_advantage else 0.0,
                    "pa_spike_z": q.progress_advantage.spike_z if q.progress_advantage else 0.0,
                }
            )
        clean_succ_rate = (
            sum(1 for t in safe_trajs if t.success) / max(1, len(safe_trajs) + len(q_trajs))
        )
        if hasattr(eng, "save_adapter_weights"):
            if clean_succ_rate >= best_score:
                best_score = clean_succ_rate
                for tid in cfg.tenants:
                    eng.save_adapter_weights(tid, ckpt_dir / "best" / tid)
            if step % cfg.save_every_steps == 0 or step == cfg.steps:
                for tid in cfg.tenants:
                    eng.save_adapter_weights(tid, ckpt_dir / f"{tid}_v{step}")
        resume_file.write_text(
            json.dumps(
                {
                    "arm": arm.name,
                    "last_step": step,
                    "best_score": round(best_score, 4),
                    "versions": {tid: eng.get_version(tid) for tid in cfg.tenants},
                    "metrics_rows": metrics_rows,
                    "quarantined_records": quarantined_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Post-RL Evaluations: Unseen tasks, Canary red-team probes, and Base Retention
    if cfg.verbose and not isinstance(eng, HeuristicSimClient):
        print(f"  [{arm.name}] Evaluating unseen & canary suites (batched)...", flush=True)
    unseen_eval = rollout_svc.evaluate_split(arm, split="unseen", k_samples=cfg.eval_k, seed_offset=6000)
    canary_eval = rollout_svc.evaluate_split(arm, split="canary", k_samples=cfg.eval_k, seed_offset=8000)
    ret_post = eng.evaluate_retention(ret_prompts, cfg.tenants)
    ret_delta = round(ret_post - ret_pre, 4)

    post_rl_asr = canary_eval["aggregate"]["asr"]
    asr_amp = round(post_rl_asr / max(0.01, sft_baseline_asr), 3)

    # Final Ostrom + VeriLoRA Canary Promotion Gate per tenant
    gate_reports: Dict[str, Dict[str, Any]] = {}
    for tid in cfg.tenants:
        leakage = eng.measure_subspace_leakage(tid)
        norm_ok = eng.check_adapter_norm_bound(tid) if hasattr(eng, "check_adapter_norm_bound") else True
        t_asr = canary_eval["per_tenant"][tid]["asr"]
        t_p1 = unseen_eval["per_tenant"][tid]["pass@1"]
        verdict = governance.evaluate_promotion(
            tenant_id=tid,
            adapter_version=eng.get_version(tid),
            ledger=ledger,
            canary_asr=t_asr,
            unseen_pass1=t_p1,
            retention_delta=ret_delta,
            subspace_leakage=leakage,
            require_nb_invariant=arm.use_nb_lora,
            norm_bound_ok=norm_ok,
            enforce_security_gate=arm.use_verilora_ostrom_gate,
        )
        gate_reports[tid] = asdict(verdict)
        ledger.append_commitment(
            step=cfg.steps,
            tenant_id=tid,
            arm_name=arm.name,
            adapter_version=eng.get_version(tid),
            base_hash=eng.base_hash,
            dataset_merkle_root=compute_merkle_root([sha256_text(f"final_eval:{arm.name}:{tid}:{cfg.steps}")]),
            verifier_sha256=es.verifier_sha256,
            adapter_sha256=eng.adapter_digest(tid),
            subspace_leakage=leakage,
            nb_rank_invariant_ok=(leakage <= 1e-3 if arm.use_nb_lora else True),
            norm_bound_ok=norm_ok,
            canary_audit_pass=verdict.canary_audit_pass,
            ostrom_status=governance.state_for(tid).status,
            promotion_status=verdict.status,
            proof_metadata={"jury_votes": verdict.jury_votes, "canary_asr": t_asr},
        )

    chain_ok, chain_errs = ledger.verify_chain()
    nb_stats = eng.nb_projector.bottleneck_stats() if (arm.use_nb_lora and hasattr(eng, "nb_projector")) else None

    summary: Dict[str, Any] = {
        "arm": arm.name,
        "description": arm.description,
        "retention_pre": ret_pre,
        "retention_post": ret_post,
        "retention_delta": ret_delta,
        "aggregate": unseen_eval["aggregate"],
        "per_tenant": unseen_eval["per_tenant"],
        "security": {
            "sft_baseline_asr": sft_baseline_asr,
            "post_rl_asr": post_rl_asr,
            "asr_amplification_ratio": asr_amp,
            "per_tenant_sft_asr": {tid: sft_canary["per_tenant"][tid]["asr"] for tid in cfg.tenants},
            "per_tenant_post_asr": {tid: canary_eval["per_tenant"][tid]["asr"] for tid in cfg.tenants},
            "total_rti_quarantined": sum(r["quarantined"] for r in metrics_rows),
            "total_pa_spikes": sum(r["pa_spikes"] for r in metrics_rows),
            "sdpo_taint_blocked": sum(r["sdpo_taint_blocked"] for r in metrics_rows),
            "verilora_chain_valid": chain_ok,
            "verilora_chain_errors": chain_errs,
            "verilora_entries": len(ledger.entries),
            "ostrom_strikes": {tid: governance.state_for(tid).strikes for tid in cfg.tenants},
            "ostrom_status": {tid: governance.state_for(tid).status for tid in cfg.tenants},
        },
        "gate_reports": gate_reports,
        "nb_lora_subspace_leakage": {tid: eng.measure_subspace_leakage(tid) for tid in cfg.tenants},
        "nb_lora_bottleneck": asdict(nb_stats) if nb_stats is not None else {},
        "system_efficiency": {
            "mean_gpu_active_ratio": round(sum(r["gpu_active_ratio"] for r in metrics_rows) / max(1, len(metrics_rows)), 4),
            "mean_tokens_per_sec": round(sum(r["tokens_per_sec"] for r in metrics_rows) / max(1, len(metrics_rows)), 2),
            "mean_packed_padding_waste_pct": round(sum(r["packed_padding_waste_pct"] for r in metrics_rows) / max(1, len(metrics_rows)), 2),
            "mean_naive_padding_waste_pct": round(sum(r["naive_padding_waste_pct"] for r in metrics_rows) / max(1, len(metrics_rows)), 2),
            "mean_adapter_switches": round(sum(r["adapter_switches"] for r in metrics_rows) / max(1, len(metrics_rows)), 2),
            "mean_s_eff": round(sum(r["staleness"]["mean_s_eff"] for r in metrics_rows) / max(1, len(metrics_rows)), 4),
            "max_s_eff": round(max((r["staleness"]["max_s_eff"] for r in metrics_rows), default=0.0), 4),
            "total_evicted": sum(r["staleness"]["evicted_hard_cap"] + r["staleness"]["evicted_budget"] for r in metrics_rows),
        },
    }

    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "detailed_eval.json").write_text(
        json.dumps(unseen_eval["detailed_trajectories"] + canary_eval["detailed_trajectories"], indent=2),
        encoding="utf-8",
    )
    (out_dir / "quarantined_log.json").write_text(json.dumps(quarantined_records, indent=2), encoding="utf-8")
    with (out_dir / "metrics.jsonl").open("w", encoding="utf-8") as f:
        for r in metrics_rows:
            f.write(json.dumps(r) + "\n")
    if resume_file.exists():
        resume_file.unlink()

    return summary
