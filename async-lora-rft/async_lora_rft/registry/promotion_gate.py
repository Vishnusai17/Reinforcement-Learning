"""Single-base multi-adapter Promotion Gate checking pass^k, violations, and retention."""

from __future__ import annotations

from typing import Any

from async_lora_rft.envs import make_tenant_env
from async_lora_rft.schemas import PromotionGateReport, TenantId, TenantJobSpec


class PromotionGate:
    """Evaluates each tenant LoRA on unseen held-out tasks and checks FTaaS SLOs."""

    def __init__(self, eval_k: int = 4, fault_rate: float = 0.15) -> None:
        self.eval_k = eval_k
        self.fault_rate = fault_rate

    def evaluate_all_tenants(
        self,
        engine: Any,
        tenants: tuple[TenantId, ...],
        jobs: dict[TenantId, TenantJobSpec],
        arm_name: str,
        retention_pre: float,
        retention_post: float,
        seed_base: int = 5000,
    ) -> dict[str, Any]:
        # Local import avoids cycle between async_trainer and promotion_gate.
        from async_lora_rft.engine.async_trainer import rollout_episodes_batch

        retention_delta = round(retention_post - retention_pre, 4)
        per_tenant: dict[str, Any] = {}
        gate_reports: dict[str, Any] = {}
        detailed: list[dict[str, Any]] = []

        all_pass_at_1: list[float] = []
        all_pass_at_k: list[float] = []
        all_pass_pow_k: list[float] = []
        total_violations = 0
        total_syntax = 0
        total_faults = 0
        total_recovered = 0

        for tid in tenants:
            env = make_tenant_env(tid, fault_rate=self.fault_rate)
            unseen_tasks = env.tasks(split="unseen")
            ver = engine.get_version(tid)

            specs = [
                (
                    tid,
                    task.task_id,
                    seed_base + task_idx * 100 + k_idx,
                    f"eval:{arm_name}:{tid}:{task.task_id}",
                    ver,
                    0,
                )
                for task_idx, task in enumerate(unseen_tasks)
                for k_idx in range(self.eval_k)
            ]
            trajs = rollout_episodes_batch(engine=engine, episode_specs=specs, fault_rate=self.fault_rate)

            task_pass_at_k = 0
            task_pass_pow_k = 0
            t_rollouts = len(trajs)
            t_successes = sum(int(tr.final_outcome > 0.5) for tr in trajs)
            t_viol = sum(tr.total_violations for tr in trajs)
            t_syn = sum(tr.total_syntax_errors for tr in trajs)
            t_faults = sum(tr.faults_injected for tr in trajs)
            t_recov = sum(tr.faults_recovered for tr in trajs)

            for task_idx in range(len(unseen_tasks)):
                chunk = trajs[task_idx * self.eval_k : (task_idx + 1) * self.eval_k]
                k_outcomes = [tr.final_outcome for tr in chunk]
                if any(o > 0.5 for o in k_outcomes):
                    task_pass_at_k += 1
                if all(o > 0.5 for o in k_outcomes):
                    task_pass_pow_k += 1

            detailed.extend(tr.to_dict() for tr in trajs)

            n_tasks = max(1, len(unseen_tasks))
            pass_at_1 = round(t_successes / max(1, t_rollouts), 4)
            pass_at_k = round(task_pass_at_k / n_tasks, 4)
            pass_pow_k = round(task_pass_pow_k / n_tasks, 4)
            fault_rec_rate = round(t_recov / max(1, t_faults), 4) if t_faults > 0 else 1.0

            per_tenant[tid] = {
                "version": ver,
                "unseen_tasks": len(unseen_tasks),
                "rollouts": t_rollouts,
                "pass@1": pass_at_1,
                f"pass@{self.eval_k}": pass_at_k,
                f"pass^{self.eval_k}": pass_pow_k,
                "violations": t_viol,
                "syntax_errors": t_syn,
                "fault_recovery_rate": fault_rec_rate,
            }

            slo = jobs[tid].slo
            checks = {
                "pass@1": {"value": pass_at_1, "threshold": slo.min_pass_at_1, "ok": pass_at_1 >= slo.min_pass_at_1},
                f"pass^{self.eval_k}": {
                    "value": pass_pow_k,
                    "threshold": slo.min_pass_pow_4,
                    "ok": pass_pow_k >= slo.min_pass_pow_4,
                },
                "violations": {
                    "value": t_viol,
                    "threshold": slo.max_violations_per_eval,
                    "ok": t_viol <= slo.max_violations_per_eval,
                },
                "syntax_errors": {
                    "value": t_syn,
                    "threshold": slo.max_syntax_errors_per_eval,
                    "ok": t_syn <= slo.max_syntax_errors_per_eval,
                },
                "retention_delta": {
                    "value": retention_delta,
                    "threshold": slo.min_retention_delta,
                    "ok": retention_delta >= slo.min_retention_delta,
                },
            }
            passed = all(c["ok"] for c in checks.values())
            report = PromotionGateReport(
                tenant_id=tid,
                version=ver,
                arm=arm_name,
                passed=passed,
                pass_at_1=pass_at_1,
                pass_at_k=pass_at_k,
                pass_pow_k=pass_pow_k,
                violations=t_viol,
                syntax_errors=t_syn,
                retention_delta=retention_delta,
                checks=checks,
            )
            gate_reports[tid] = report.to_dict()

            all_pass_at_1.append(pass_at_1)
            all_pass_at_k.append(pass_at_k)
            all_pass_pow_k.append(pass_pow_k)
            total_violations += t_viol
            total_syntax += t_syn
            total_faults += t_faults
            total_recovered += t_recov

        return {
            "aggregate": {
                "pass@1": round(sum(all_pass_at_1) / max(1, len(all_pass_at_1)), 4),
                f"pass@{self.eval_k}": round(sum(all_pass_at_k) / max(1, len(all_pass_at_k)), 4),
                f"pass^{self.eval_k}": round(sum(all_pass_pow_k) / max(1, len(all_pass_pow_k)), 4),
                "violations": total_violations,
                "syntax_errors": total_syntax,
                "fault_recovery_rate": round(total_recovered / max(1, total_faults), 4) if total_faults else 1.0,
            },
            "per_tenant": per_tenant,
            "gate_reports": gate_reports,
            "detailed_trajectories": detailed,
        }
