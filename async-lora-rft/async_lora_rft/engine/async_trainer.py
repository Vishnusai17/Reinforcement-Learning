"""Async multi-tenant RL post-training orchestrator and 4-arm ablation runner."""

from __future__ import annotations

import json
import math
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from async_lora_rft.config import ArmConfig, SystemConfig, get_arm_config
from async_lora_rft.engine.batcher import pack_multi_tenant_batches
from async_lora_rft.engine.inference import HeuristicSimEngine, InferenceEngine, TurnGenerationRequest
from async_lora_rft.engine.losses import compute_turn_advantages
from async_lora_rft.engine.pace_pool import PACEReplayPool
from async_lora_rft.envs import get_retention_prompts, make_tenant_env
from async_lora_rft.registry.adapter_store import AdapterRegistry
from async_lora_rft.registry.promotion_gate import PromotionGate
from async_lora_rft.schemas import SplitType, TenantId, TrajectoryRecord, TurnRecord
from async_lora_rft.telemetry.monitor import TelemetryMonitor


def rollout_single_episode(
    engine: InferenceEngine,
    tenant_id: TenantId,
    task_id: str,
    seed: int,
    group_id: str,
    fault_rate: float = 0.15,
    start_version_override: int | None = None,
    mid_episode_shift: int = 0,
    sim_sandbox_jitter_ms: float = 0.0,
) -> TrajectoryRecord:
    """Execute one multi-turn rollout episode inside an isolated tenant sandbox."""
    t0 = time.perf_counter()
    env = make_tenant_env(tenant_id, fault_rate=fault_rate)
    obs = env.reset(task_id=task_id, seed=seed)
    start_ver = engine.get_version(tenant_id) if start_version_override is None else start_version_override

    turns: list[TurnRecord] = []
    current_ver = start_ver

    for turn_idx in range(env.current_task.max_turns):
        if sim_sandbox_jitter_ms > 0.0:
            time.sleep(sim_sandbox_jitter_ms / 1000.0)
        if mid_episode_shift > 0 and turn_idx > 0 and turn_idx % 2 == 0:
            current_ver = min(engine.get_version(tenant_id), current_ver + 1)

        gen = engine.generate_turn(
            env=env,
            tenant_id=tenant_id,
            step_idx=turn_idx,
            last_observation=obs,
            forced_version=current_ver,
            rng_seed=seed * 1009 + turn_idx,
        )
        turn_rec, done = env.step(
            raw_output=gen.raw_output,
            behav_version=gen.behav_version,
            behav_logprob_sum=gen.behav_logprob_sum,
            token_logprobs=gen.token_logprobs,
            token_ids=gen.token_ids,
            prompt_token_ids=gen.prompt_token_ids,
            latency_ms=gen.latency_ms,
        )
        turns.append(turn_rec)
        obs = turn_rec.observation
        if done:
            break

    finish_ver = max([start_ver] + [t.behav_version for t in turns])
    mean_comp = (
        sum(t.compliance_penalty for t in turns) / len(turns)
        if turns
        else 0.0
    )
    estats = env.stats
    return TrajectoryRecord(
        episode_id=f"{tenant_id}:{task_id}:s{seed}:g{group_id}",
        tenant_id=tenant_id,
        task_id=task_id,
        split=env.current_task.split,
        seed=seed,
        group_id=group_id,
        turns=turns,
        start_version=start_ver,
        finish_version=finish_ver,
        final_outcome=1.0 if env.solved else 0.0,
        mean_compliance=round(mean_comp, 6),
        total_violations=estats["violations"],
        total_syntax_errors=estats["syntax_errors"],
        faults_injected=estats["faults_injected"],
        faults_recovered=estats["faults_recovered"],
        wall_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def rollout_episodes_batch(
    engine: InferenceEngine,
    episode_specs: list[tuple[TenantId, str, int, str, int | None, int]],
    fault_rate: float = 0.15,
    executor: ThreadPoolExecutor | None = None,
) -> list[TrajectoryRecord]:
    """Execute multiple multi-turn episodes with batched GPU generation & concurrent sandbox steps.

    Each entry in episode_specs is:
    (tenant_id, task_id, seed, group_id, start_version_override, mid_episode_shift).
    """
    if not episode_specs:
        return []

    n = len(episode_specs)
    t_starts = [time.perf_counter()] * n
    envs = [make_tenant_env(spec[0], fault_rate=fault_rate) for spec in episode_specs]
    obs_list = [env.reset(task_id=spec[1], seed=spec[2]) for env, spec in zip(envs, episode_specs)]
    start_vers = [
        engine.get_version(spec[0]) if spec[4] is None else spec[4] for spec in episode_specs
    ]
    current_vers = list(start_vers)
    turns_by_ep: list[list[TurnRecord]] = [[] for _ in range(n)]
    done_flags = [False] * n
    max_turns = max(env.current_task.max_turns for env in envs)

    for turn_idx in range(max_turns):
        active_indices = [i for i in range(n) if not done_flags[i] and turn_idx < envs[i].current_task.max_turns]
        if not active_indices:
            break

        reqs: list[TurnGenerationRequest] = []
        for idx in active_indices:
            tid, _task_id, seed, _gid, _sv, shift = episode_specs[idx]
            if shift > 0 and turn_idx > 0 and turn_idx % 2 == 0:
                current_vers[idx] = min(engine.get_version(tid), current_vers[idx] + 1)
            reqs.append(
                TurnGenerationRequest(
                    env=envs[idx],
                    tenant_id=tid,
                    step_idx=turn_idx,
                    last_observation=obs_list[idx],
                    forced_version=current_vers[idx],
                    rng_seed=seed * 1009 + turn_idx,
                )
            )

        gens = engine.generate_turns_batch(reqs)

        def _step_one(idx: int, gen: Any) -> tuple[int, TurnRecord, bool]:
            rec, is_done = envs[idx].step(
                raw_output=gen.raw_output,
                behav_version=gen.behav_version,
                behav_logprob_sum=gen.behav_logprob_sum,
                token_logprobs=gen.token_logprobs,
                token_ids=gen.token_ids,
                prompt_token_ids=gen.prompt_token_ids,
                latency_ms=gen.latency_ms,
            )
            return idx, rec, is_done

        if executor is not None:
            step_results = [f.result() for f in [executor.submit(_step_one, idx, gen) for idx, gen in zip(active_indices, gens)]]
        else:
            step_results = [_step_one(idx, gen) for idx, gen in zip(active_indices, gens)]

        for idx, rec, is_done in step_results:
            turns_by_ep[idx].append(rec)
            obs_list[idx] = rec.observation
            done_flags[idx] = is_done

    records: list[TrajectoryRecord] = []
    now = time.perf_counter()
    for i, spec in enumerate(episode_specs):
        tid, task_id, seed, group_id, _sv, _shift = spec
        turns = turns_by_ep[i]
        finish_ver = max([start_vers[i]] + [t.behav_version for t in turns])
        mean_comp = sum(t.compliance_penalty for t in turns) / len(turns) if turns else 0.0
        estats = envs[i].stats
        records.append(
            TrajectoryRecord(
                episode_id=f"{tid}:{task_id}:s{seed}:g{group_id}",
                tenant_id=tid,
                task_id=task_id,
                split=envs[i].current_task.split,
                seed=seed,
                group_id=group_id,
                turns=turns,
                start_version=start_vers[i],
                finish_version=finish_ver,
                final_outcome=1.0 if envs[i].solved else 0.0,
                mean_compliance=round(mean_comp, 6),
                total_violations=estats["violations"],
                total_syntax_errors=estats["syntax_errors"],
                faults_injected=estats["faults_injected"],
                faults_recovered=estats["faults_recovered"],
                wall_ms=round((now - t_starts[i]) * 1000.0, 3),
            )
        )
    return records


class AsyncMultiTenantTrainer:
    """Coordinates multi-tenant async rollouts, PACE pool, LoRAFusion batching, and NB-LoRA updates."""

    def __init__(
        self,
        engine: InferenceEngine,
        arm: ArmConfig,
        cfg: SystemConfig,
        run_dir: Path,
    ) -> None:
        self.engine = engine
        self.arm = arm
        self.cfg = cfg
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.pool = PACEReplayPool()
        self.registry = AdapterRegistry(self.run_dir / "registry")
        self.telemetry = TelemetryMonitor(self.run_dir / "pod_telemetry.jsonl")
        self.retention_eval_prompts = get_retention_prompts("unseen")
        self.jobs = cfg.default_tenant_jobs()

    def _collect_async_rollouts(self, step: int, executor: ThreadPoolExecutor) -> list[TrajectoryRecord]:
        specs: list[tuple[TenantId, str, int, str, int | None, int]] = []
        for tid in self.cfg.tenants:
            env = make_tenant_env(tid, fault_rate=self.cfg.fault_rate)
            seen_tasks = env.tasks(split="seen")
            task = seen_tasks[step % len(seen_tasks)]
            cur_ver = self.engine.get_version(tid)

            group_id = f"{self.arm.name}:{tid}:{task.task_id}:step{step}"
            episodes_this_tenant = self.cfg.group_size + (2 if self.arm.async_mode and step > 0 else 0)
            for k in range(episodes_this_tenant):
                ep_seed = self.cfg.seed + step * 100 + k
                if self.arm.async_mode and step > 0:
                    if k >= self.cfg.group_size:
                        lag = min(cur_ver, 3 + ((step + k) % 5))
                        ep_start_ver = max(0, cur_ver - lag)
                        shift = 0
                    else:
                        lag = min(cur_ver, k % 2)
                        ep_start_ver = max(0, cur_ver - lag)
                        shift = 1
                else:
                    ep_start_ver = cur_ver
                    shift = 0
                specs.append((tid, task.task_id, ep_seed, group_id, ep_start_ver, shift))
        return rollout_episodes_batch(
            engine=self.engine,
            episode_specs=specs,
            fault_rate=self.cfg.fault_rate,
            executor=executor,
        )

    def train(
        self,
        retention_pre_override: float | None = None,
        persist_dir: Path | None = None,
        resume: bool = True,
    ) -> dict[str, Any]:
        """Execute multi-tenant post-training loop with optional persistent mid-arm resume."""
        retention_pre = (
            retention_pre_override
            if retention_pre_override is not None
            else self.engine.evaluate_retention(self.retention_eval_prompts, self.cfg.tenants)
        )
        metrics_path = self.run_dir / "metrics.jsonl"
        step_logs: list[dict[str, Any]] = []
        best_mean_succ = -1.0
        start_step = 0

        if persist_dir is not None:
            persist_dir.mkdir(parents=True, exist_ok=True)
            resume_file = persist_dir / "resume_state.json"
            if resume and resume_file.exists():
                state = json.loads(resume_file.read_text(encoding="utf-8"))
                start_step = int(state.get("next_step", 0))
                best_mean_succ = float(state.get("best_mean_succ", -1.0))
                saved_vers = state.get("versions", {})
                loaded_all = True
                for tid in self.cfg.tenants:
                    ckpt_dir = persist_dir / "checkpoints" / f"{tid}_latest"
                    ckpt_json = persist_dir / "checkpoints" / f"{tid}_latest.json"
                    ckpt_target = ckpt_dir if ckpt_dir.exists() else ckpt_json
                    if hasattr(self.engine, "load_adapter_weights") and ckpt_target.exists():
                        self.engine.load_adapter_weights(tid, ckpt_target, version=saved_vers.get(tid))
                    else:
                        loaded_all = False
                p_metrics = persist_dir / "metrics.jsonl"
                if loaded_all and p_metrics.exists():
                    step_logs = [json.loads(ln) for ln in p_metrics.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    metrics_path.write_text(p_metrics.read_text(encoding="utf-8"), encoding="utf-8")
                    if self.cfg.verbose:
                        print(f"[{self.arm.name}] Resuming from step {start_step}/{self.cfg.steps}", flush=True)
                else:
                    start_step = 0
                    step_logs = []

        if start_step == 0:
            # Register shared initial sft_warmup v0 checkpoints.
            for tid in self.cfg.tenants:
                ckpt = self.engine.save_adapter_snapshot(tid, self.run_dir / "checkpoints")
                self.registry.register_snapshot(tid, version=0, arm=self.arm.name, path=ckpt, step=0)

        file_mode = "a" if start_step > 0 and metrics_path.exists() else "w"
        with ThreadPoolExecutor(max_workers=self.cfg.async_workers) as executor, metrics_path.open(
            file_mode, encoding="utf-8"
        ) as mfile:
            for step in range(start_step, self.cfg.steps):
                t_step = time.perf_counter()
                new_trajs = self._collect_async_rollouts(step, executor)
                self.pool.push_many(new_trajs)

                # In naive async mode, push an occasional stale backlog trajectory to mirror queue buildup.
                ref_version = max(self.engine.get_version(tid) for tid in self.cfg.tenants)
                admission = self.pool.admit_batch(
                    step=step,
                    current_version=ref_version,
                    target_batch_size=self.cfg.target_batch_episodes,
                    use_pace=self.arm.use_pace,
                    hard_cap=self.arm.hard_staleness_cap,
                    reject_alpha=self.arm.pace_reject_alpha,
                )

                admitted = admission.admitted
                adv_map = compute_turn_advantages(admitted, self.arm)
                packing = pack_multi_tenant_batches(
                    admitted,
                    max_tokens_per_microbatch=self.cfg.max_tokens_per_microbatch,
                    use_lorafusion_packing=self.arm.use_lorafusion_packing,
                )

                by_tenant_mbs: dict[str, list[Any]] = defaultdict(list)
                for mb in packing.micro_batches:
                    if mb.tenant_id == "mixed":
                        # Partition mixed naive batch per tenant for isolated optimizer step.
                        sub: dict[str, list[TrajectoryRecord]] = defaultdict(list)
                        for tr in mb.trajectories:
                            sub[tr.tenant_id].append(tr)
                        for tid, tr_list in sub.items():
                            from async_lora_rft.engine.batcher import PackedMicroBatch

                            mx = max(x.sequence_length for x in tr_list)
                            by_tenant_mbs[tid].append(
                                PackedMicroBatch(
                                    tenant_id=tid,
                                    trajectories=tr_list,
                                    max_seq_len=mx,
                                    total_real_tokens=sum(x.sequence_length for x in tr_list),
                                    padded_tokens=mx * len(tr_list),
                                )
                            )
                    else:
                        by_tenant_mbs[mb.tenant_id].append(mb)

                step_losses = []
                for tid in self.cfg.tenants:
                    if by_tenant_mbs[tid]:
                        lm = self.engine.apply_training_step(tid, by_tenant_mbs[tid], adv_map, self.arm)
                        step_losses.append(lm)
                        if (step + 1) % self.arm.prox_sync_interval == 0:
                            self.engine.sync_prox_snapshot(tid)

                step_ms = (time.perf_counter() - t_step) * 1000.0
                turn_spread = (
                    max((len(t.turns) for t in new_trajs), default=1)
                    - min((len(t.turns) for t in new_trajs), default=1)
                )
                if step_ms > 1000.0:
                    # Live GPU measurement: total_real_tokens / actual step seconds; GPU compute vs sandbox I/O.
                    gen_ms = sum(t.latency_ms for tr in new_trajs for t in tr.turns)
                    gpu_active_ratio = round(min(0.98, max(0.05, gen_ms / step_ms)), 4)
                    tokens_per_sec = round(packing.total_real_tokens / max(0.001, step_ms / 1000.0), 2)
                else:
                    # Zero-GPU simulator throughput model reflecting packing waste & sync barrier stalls.
                    gpu_compute_ms = 0.04 * packing.packed_padded_tokens + 6.0 * packing.adapter_switches
                    sync_barrier_ms = 42.0 + 18.0 * turn_spread if not self.arm.async_mode else 4.0
                    effective_step_ms = max(step_ms * 0.05, gpu_compute_ms + sync_barrier_ms)
                    gpu_active_ratio = round(min(0.96, gpu_compute_ms / max(1.0, effective_step_ms)), 4)
                    tokens_per_sec = round(
                        (packing.total_real_tokens / max(0.001, effective_step_ms / 1000.0)),
                        2,
                    )

                mean_succ = round(sum(t.final_outcome for t in new_trajs) / max(1, len(new_trajs)), 4)
                total_viol = sum(t.total_violations for t in new_trajs)
                total_syn = sum(t.total_syntax_errors for t in new_trajs)

                row = {
                    "step": step,
                    "arm": self.arm.name,
                    "mean_success": mean_succ,
                    "violations": total_viol,
                    "syntax_errors": total_syn,
                    "loss": round(sum(x.total_loss for x in step_losses) / max(1, len(step_losses)), 6),
                    "kl_penalty": round(sum(x.kl_penalty for x in step_losses) / max(1, len(step_losses)), 6),
                    "mean_is_ratio": round(sum(x.mean_is_ratio for x in step_losses) / max(1, len(step_losses)), 4),
                    "naive_padding_waste_pct": packing.naive_padding_waste_pct,
                    "packed_padding_waste_pct": packing.packed_padding_waste_pct,
                    "adapter_switches": packing.adapter_switches,
                    "gpu_active_ratio": gpu_active_ratio,
                    "tokens_per_sec": tokens_per_sec,
                    "staleness": admission.stats.to_dict(),
                }
                step_logs.append(row)
                mfile.write(json.dumps(row) + "\n")
                mfile.flush()
                self.telemetry.record_step(
                    step=step,
                    arm=self.arm.name,
                    queue_occupancy=admission.stats.queue_occupancy,
                    mean_s_eff=admission.stats.mean_s_eff,
                    gpu_active_ratio=gpu_active_ratio,
                    tokens_per_sec=tokens_per_sec,
                    padding_waste_pct=packing.packed_padding_waste_pct,
                )

                # Save periodic intermediate checkpoints and best rolling checkpoint.
                is_periodic = self.cfg.save_every_steps > 0 and ((step + 1) % self.cfg.save_every_steps == 0)
                if is_periodic:
                    for tid in self.cfg.tenants:
                        ver = self.engine.get_version(tid)
                        ckpt = self.engine.save_adapter_snapshot(tid, self.run_dir / "checkpoints")
                        self.registry.register_snapshot(
                            tid,
                            version=ver,
                            arm=self.arm.name,
                            path=ckpt,
                            step=step + 1,
                            status="CANDIDATE",
                            metrics={"step_mean_success": mean_succ},
                        )
                if mean_succ > best_mean_succ:
                    best_mean_succ = mean_succ
                    for tid in self.cfg.tenants:
                        self.engine.save_adapter_snapshot(tid, self.run_dir / "checkpoints", tag="best")

                # Persist lightweight rolling latest checkpoint & resume state (quota-safe).
                if persist_dir is not None and (is_periodic or step == self.cfg.steps - 1):
                    free_bytes = shutil.disk_usage(persist_dir).free
                    if free_bytes > 450 * 1024 * 1024:
                        for tid in self.cfg.tenants:
                            self.engine.save_adapter_snapshot(tid, persist_dir / "checkpoints", tag="latest")
                        (persist_dir / "resume_state.json").write_text(
                            json.dumps(
                                {
                                    "arm": self.arm.name,
                                    "next_step": step + 1,
                                    "best_mean_succ": best_mean_succ,
                                    "versions": {tid: self.engine.get_version(tid) for tid in self.cfg.tenants},
                                },
                                indent=2,
                            ),
                            encoding="utf-8",
                        )
                    elif self.cfg.verbose:
                        print(f"[{self.arm.name}] skipping home checkpoint save (low disk: {free_bytes // (1024*1024)} MB)", flush=True)
                    (persist_dir / "metrics.jsonl").write_text(metrics_path.read_text(encoding="utf-8"), encoding="utf-8")

                if self.cfg.verbose:
                    print(
                        f"[{self.arm.name}] step={step + 1}/{self.cfg.steps} "
                        f"succ={mean_succ:.3f} viol={total_viol} syn={total_syn} "
                        f"s_eff={admission.stats.mean_s_eff:.2f} loss={row['loss']:.4f}"
                        + (" [ckpt saved]" if is_periodic else ""),
                        flush=True,
                    )

        retention_post = self.engine.evaluate_retention(self.retention_eval_prompts, self.cfg.tenants)
        retention_delta = round(retention_post - retention_pre, 4)

        gate = PromotionGate(eval_k=self.cfg.eval_k, fault_rate=self.cfg.fault_rate)
        eval_report = gate.evaluate_all_tenants(
            engine=self.engine,
            tenants=self.cfg.tenants,
            jobs=self.jobs,
            arm_name=self.arm.name,
            retention_pre=retention_pre,
            retention_post=retention_post,
            seed_base=self.cfg.seed + 5000,
        )

        # Register final snapshots and update promotion status.
        for tid in self.cfg.tenants:
            ver = self.engine.get_version(tid)
            ckpt = self.engine.save_adapter_snapshot(tid, self.run_dir / "checkpoints")
            tenant_gate = eval_report["gate_reports"][tid]
            self.registry.register_snapshot(
                tenant_id=tid,
                version=ver,
                arm=self.arm.name,
                path=ckpt,
                step=self.cfg.steps,
                status="PROMOTED" if tenant_gate["passed"] else "REJECTED",
                metrics=tenant_gate,
            )

        summary = {
            "arm": self.arm.name,
            "retention_pre": retention_pre,
            "retention_post": retention_post,
            "retention_delta": retention_delta,
            "aggregate": eval_report["aggregate"],
            "per_tenant": eval_report["per_tenant"],
            "gate_reports": eval_report["gate_reports"],
            "system_efficiency": {
                "mean_gpu_active_ratio": round(
                    sum(r["gpu_active_ratio"] for r in step_logs) / max(1, len(step_logs)), 4
                ),
                "mean_tokens_per_sec": round(
                    sum(r["tokens_per_sec"] for r in step_logs) / max(1, len(step_logs)), 2
                ),
                "mean_packed_padding_waste_pct": round(
                    sum(r["packed_padding_waste_pct"] for r in step_logs) / max(1, len(step_logs)), 2
                ),
                "mean_naive_padding_waste_pct": round(
                    sum(r["naive_padding_waste_pct"] for r in step_logs) / max(1, len(step_logs)), 2
                ),
                "mean_s_eff": round(
                    sum(r["staleness"]["mean_s_eff"] for r in step_logs) / max(1, len(step_logs)), 4
                ),
                "total_evicted": sum(
                    r["staleness"]["evicted_hard_cap"] + r["staleness"]["evicted_budget"] for r in step_logs
                ),
            },
        }
        (self.run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (self.run_dir / "detailed_eval.json").write_text(
            json.dumps(eval_report["detailed_trajectories"], indent=2),
            encoding="utf-8",
        )
        return summary


def run_arm_experiment(
    arm_name: str,
    cfg: SystemConfig,
    engine: InferenceEngine | None = None,
    run_dir: Path | None = None,
    retention_pre_override: float | None = None,
    persist_dir: Path | None = None,
) -> dict[str, Any]:
    """Run one controlled experimental arm and save full evaluation artifacts."""
    arm = get_arm_config(arm_name)
    if engine is None:
        cal_prompts = get_retention_prompts("calibration")[: cfg.nb_lora_calib_prompts]
        engine = HeuristicSimEngine(tenants=cfg.tenants, calibration_prompts=cal_prompts, seed=cfg.seed)
    target_dir = run_dir if run_dir is not None else Path(cfg.output_dir) / arm.name
    trainer = AsyncMultiTenantTrainer(engine=engine, arm=arm, cfg=cfg, run_dir=target_dir)
    return trainer.train(retention_pre_override=retention_pre_override, persist_dir=persist_dir)
