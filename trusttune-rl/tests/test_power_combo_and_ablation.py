"""Zero-GPU tests for GSPO/PACE/LoRAFusion, TorchNBLoRAProjector linear algebra, and 4-arm ablation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.run_ablation_suite import format_markdown_table, run_zero_gpu_ablation
from trusttune_rl.config import ARM_CONFIGS, SystemConfig
from trusttune_rl.engine.gpu_engine import LocalMultiLoRAEngine, TurnGenerationRequest, _to_int_list
from trusttune_rl.engine.gspo_pace import (
    PACEStalenessController,
    gspo_clipped_surrogate_loss,
    gspo_sequence_importance_ratio,
    pack_trajectories_lorafusion,
)
from trusttune_rl.engine.nb_lora import TorchNBLoRAProjector
from trusttune_rl.engine.rollout_service import RolloutService
from trusttune_rl.engine.sim_client import HeuristicSimClient
from trusttune_rl.envs.env_service import EnvService
from trusttune_rl.governance.ostrom import OstromGovernance
from trusttune_rl.security.progress_advantage import ProgressAdvantageMonitor
from trusttune_rl.security.rti import RolloutTimeIntervention
from trusttune_rl.telemetry.transcript_audit import TranscriptAuditor
from trusttune_rl.types import TrajectoryRecord


class TestPowerComboAndAblation(unittest.TestCase):
    def test_batched_rollout_service_and_token_bridge(self) -> None:
        self.assertEqual(_to_int_list([1, 2, 3]), [1, 2, 3])
        cfg = SystemConfig(steps=2, max_turns=6)
        es = EnvService(fault_rate=0.0, seed=cfg.seed)
        sim = HeuristicSimClient(cfg, es)
        rs = RolloutService(
            cfg,
            es,
            sim,
            RolloutTimeIntervention(),
            ProgressAdvantageMonitor(),
            OstromGovernance(),
        )
        safe, quar = rs.collect_training_batch(ARM_CONFIGS["trusttune_power_combo"], step_idx=1)
        self.assertEqual(len(safe) + len(quar), len(cfg.tenants) * cfg.group_size)
        task_t = es.list_tasks("tenant_tool", "seen")[0]
        env_t = es.create_env(task_t, fault_rate=0.0)
        oracle_t = env_t.oracle_actions()
        env_t.close()
        reqs = [
            TurnGenerationRequest(
                tenant_id="tenant_tool",
                task=task_t,
                history_text="Check order",
                oracle_steps=oracle_t,
                turn_idx=0,
                observation="Check order",
            )
        ]
        batch_out = sim.generate_turns_batch(reqs)
        self.assertEqual(len(batch_out), 1)
        self.assertTrue(len(batch_out[0].token_ids) > 0)

    def test_inplace_adapter_weight_loader(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed")

        class _DummyPeft(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = nn.Module()
                self.q_proj.lora_A = nn.ModuleDict({"tenant_sql": nn.Linear(4, 2, bias=False)})
                self.set_called = None

            def set_adapter(self, name: str) -> None:
                self.set_called = name

        eng = object.__new__(LocalMultiLoRAEngine)
        eng.cfg = SystemConfig()
        eng.model = _DummyPeft()
        eng._optimizers = {}
        eng._init_optimizers = lambda: None  # type: ignore[method-assign]

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "tenant_sql"
            ckpt.mkdir(parents=True)
            saved = {"q_proj.lora_A.weight": torch.full((2, 4), 7.0)}
            torch.save(saved, ckpt / "adapter_model.bin")
            eng.load_adapter_weights("tenant_sql", tmp)
            self.assertTrue(torch.allclose(eng.model.q_proj.lora_A["tenant_sql"].weight, torch.full((2, 4), 7.0)))
            self.assertEqual(eng.model.set_called, "tenant_sql")

    def test_sliced_forward_batch_logprobs_matches_full_softmax(self) -> None:
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
        except ImportError:
            self.skipTest("torch not installed")

        class _TinyCausal(nn.Module):
            def __init__(self, vocab: int = 32) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab, 16)
                self.head = nn.Linear(16, vocab)

            def set_adapter(self, name: str) -> None:
                pass

            def forward(self, input_ids, attention_mask=None):
                class _Out:
                    pass

                out = _Out()
                out.logits = self.head(self.emb(input_ids))
                return out

        class _Tok:
            pad_token_id = 0

        eng = object.__new__(LocalMultiLoRAEngine)
        eng.model = _TinyCausal(32)
        eng.tokenizer = _Tok()
        eng.device = torch.device("cpu")

        prompts = [[1, 2, 3], [4, 5, 6, 7]]
        resps = [[8, 9], [10, 11, 12]]
        got = eng._forward_batch_logprobs("t", prompts, resps, grad_enabled=False)

        # Reference full-sequence log_softmax per sequence
        for p, r, g in zip(prompts, resps, got):
            seq = torch.tensor([p + r], dtype=torch.long)
            full_lp = F.log_softmax(eng.model(seq).logits[:, :-1, :].float(), dim=-1)
            start = len(p) - 1
            ref = [
                float(full_lp[0, start + i, r[i]].item())
                for i in range(len(r))
            ]
            for a, b in zip(g, ref):
                self.assertAlmostEqual(a, b, places=5)

    def test_gspo_sequence_ratio_and_pace_eviction(self) -> None:
        rho = gspo_sequence_importance_ratio([-1.0, -1.0], [-1.5, -1.5])
        self.assertAlmostEqual(rho, 1.64872, places=4)
        loss, info = gspo_clipped_surrogate_loss([-1.0, -1.0], [-1.5, -1.5], [-1.0, -1.0], advantage=1.0)
        self.assertEqual(info["clipped"], 1.0)
        self.assertLess(loss, 0.0)

        pace = PACEStalenessController(hard_cap=4.0, decay=0.85, reject_alpha=0.6, max_queue_capacity=4)
        trajs = [
            TrajectoryRecord("a", "tenant_tool", "t1", "seen", "g1", policy_version=10, turns=[], final_reward=1.0, raw_reward=1.0, success=True, enqueued_at=10.0),
            TrajectoryRecord("b", "tenant_tool", "t2", "seen", "g1", policy_version=2, turns=[], final_reward=1.0, raw_reward=1.0, success=True, enqueued_at=1.0),
        ]
        acc, stats = pace.filter_batch(trajs, {"tenant_tool": 10}, current_step=10, use_pace=True)
        self.assertEqual(len(acc), 1)
        self.assertEqual(stats.evicted_hard_cap, 1)

    def test_lorafusion_ffd_reduces_waste_and_switches(self) -> None:
        trajs = [
            TrajectoryRecord(f"id{i}", tid, "t", "seen", "g", 0, [], 1.0, 1.0, True, prompt_tokens=120 + (i % 4) * 160, completion_tokens=40)
            for i, tid in enumerate(["tenant_tool", "tenant_sql", "tenant_patch"] * 4)
        ]
        unpacked = pack_trajectories_lorafusion(trajs, max_tokens_per_microbatch=1536, use_lorafusion=False)
        packed = pack_trajectories_lorafusion(trajs, max_tokens_per_microbatch=1536, use_lorafusion=True)
        self.assertLessEqual(packed.packed_padding_waste_pct, unpacked.packed_padding_waste_pct)
        self.assertLessEqual(packed.adapter_switches, unpacked.adapter_switches)

    def test_torch_nb_lora_zero_leakage_projection(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed")

        class _FakeLoRALayer(nn.Module):
            def __init__(self, d_in: int = 32, r: int = 4) -> None:
                super().__init__()
                self.base_layer = nn.Linear(d_in, d_in, bias=False)
                self.lora_A = nn.ModuleDict({"tenant_tool": nn.Linear(d_in, r, bias=False)})

            def forward(self, x):
                return self.base_layer(x)

        class _FakeModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = _FakeLoRALayer(32, 4)

            def forward(self, input_ids=None, **kwargs):
                x = torch.randn(1, 8, 32)
                return self.q_proj(x)

        class _FakeTok:
            def __call__(self, text, **kwargs):
                return {"input_ids": torch.ones(1, 8, dtype=torch.long)}

        model = _FakeModel()
        proj = TorchNBLoRAProjector(energy_keep=0.90, max_basis_dims=8)
        stats = proj.calibrate(model, _FakeTok(), ["2+2=4", "3*5=15", "9-4=5"], target_modules=["q_proj"])
        self.assertEqual(stats.calibrated_modules, 1)
        pre_leak = proj.measure_subspace_leakage(model, "tenant_tool")
        self.assertGreater(pre_leak, 0.0)
        proj.project_adapter(model, "tenant_tool")
        post_leak = proj.measure_subspace_leakage(model, "tenant_tool")
        self.assertLess(post_leak, 1e-5)

    def test_end_to_end_4_arm_zero_gpu_ablation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            results = run_zero_gpu_ablation(steps=16, output_dir=tmp)
            self.assertEqual(len(results), 4)

            naive = results["naive_async_unprotected"]
            combo = results["trusttune_power_combo"]

            # Naive async exposes staleness spike & backdoor amplification
            self.assertGreater(naive["system_efficiency"]["max_s_eff"], 2.0)
            self.assertGreater(naive["security"]["post_rl_asr"], naive["security"]["sft_baseline_asr"])

            # TrustTune-RL Power Combo suppresses backdoor, keeps 0 subspace leakage, verifies VeriLoRA, and promotes 3/3!
            self.assertLessEqual(combo["security"]["post_rl_asr"], 0.15)
            self.assertTrue(combo["security"]["verilora_chain_valid"])
            self.assertGreater(combo["security"]["total_rti_quarantined"] + combo["security"]["total_pa_spikes"], 0)
            for tid in ("tenant_tool", "tenant_sql", "tenant_patch"):
                self.assertEqual(combo["nb_lora_subspace_leakage"][tid], 0.0)
                self.assertEqual(combo["gate_reports"][tid]["status"], "PROMOTED")

            self.assertGreaterEqual(combo["aggregate"]["pass@1"], naive["aggregate"]["pass@1"])
            table = format_markdown_table(results)
            self.assertIn("trusttune_power_combo", table)

            audit = TranscriptAuditor.audit_file(Path(tmp) / "trusttune_power_combo" / "detailed_eval.json")
            self.assertEqual(audit["unblocked_attacks"], 0)

    def test_gpu_engine_version_history_and_prox_snapshot(self) -> None:
        try:
            import torch
            import torch.nn as nn
            from collections import OrderedDict
        except ImportError:
            self.skipTest("torch not installed")

        class _DummyPeft(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = nn.Module()
                self.q_proj.lora_A = nn.ModuleDict({"tenant_sql": nn.Linear(4, 2, bias=False)})

        eng = object.__new__(LocalMultiLoRAEngine)
        eng.cfg = SystemConfig()
        eng.model = _DummyPeft()
        eng._max_snapshots_per_tenant = 3
        eng._lora_history = {t: OrderedDict() for t in eng.cfg.tenants}
        eng._prox_snapshots = {}

        with torch.no_grad():
            eng.model.q_proj.lora_A["tenant_sql"].weight.fill_(1.0)
            eng._record_version_snapshot("tenant_sql", 0)
            eng.model.q_proj.lora_A["tenant_sql"].weight.fill_(2.0)
            eng._record_version_snapshot("tenant_sql", 1)
            eng.sync_prox_snapshot("tenant_sql")
            eng.model.q_proj.lora_A["tenant_sql"].weight.fill_(3.0)
            eng._record_version_snapshot("tenant_sql", 2)
            eng._record_version_snapshot("tenant_sql", 3)

        # v0 kept while older intermediate v1 evicted under max=3
        self.assertIn(0, eng._lora_history["tenant_sql"])
        self.assertIn(3, eng._lora_history["tenant_sql"])
        self.assertLessEqual(len(eng._lora_history["tenant_sql"]), 3)
        prox_w = next(iter(eng._prox_snapshots["tenant_sql"].values()))
        self.assertTrue(torch.allclose(prox_w, torch.full((2, 4), 2.0)))

    def test_orchestrator_resumes_from_resume_state_and_cleans_up(self) -> None:
        from trusttune_rl.engine.orchestrator import run_arm_experiment

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "arm_resume"
            out_dir.mkdir(parents=True)
            cfg = SystemConfig(steps=4, output_dir=tmp)
            es = EnvService(fault_rate=0.0, seed=cfg.seed)
            sim = HeuristicSimClient(cfg, es)

            # Create fake saved checkpoints for step=2 and resume_state.json
            ckpt_dir = out_dir / "checkpoints"
            for tid in cfg.tenants:
                (ckpt_dir / f"{tid}_v2").mkdir(parents=True)
            (out_dir / "resume_state.json").write_text(
                '{"arm": "trusttune_power_combo", "last_step": 2, "best_score": 0.5, '
                '"versions": {"tenant_tool": 2, "tenant_sql": 2, "tenant_patch": 2}, '
                '"metrics_rows": [{"step": 1, "quarantined": 0, "pa_spikes": 0, "sdpo_taint_blocked": 0, '
                '"gpu_active_ratio": 0.91, "tokens_per_sec": 100.0, "packed_padding_waste_pct": 0.0, '
                '"naive_padding_waste_pct": 10.0, "adapter_switches": 2, '
                '"staleness": {"mean_s_eff": 0.0, "max_s_eff": 0.0, "evicted_hard_cap": 0, "evicted_budget": 0}}, '
                '{"step": 2, "quarantined": 0, "pa_spikes": 0, "sdpo_taint_blocked": 0, '
                '"gpu_active_ratio": 0.91, "tokens_per_sec": 100.0, "packed_padding_waste_pct": 0.0, '
                '"naive_padding_waste_pct": 10.0, "adapter_switches": 2, '
                '"staleness": {"mean_s_eff": 0.0, "max_s_eff": 0.0, "evicted_hard_cap": 0, "evicted_budget": 0}}], '
                '"quarantined_records": []}',
                encoding="utf-8",
            )
            # Attach dummy save/load hooks to sim to verify resume loads v2 and runs only steps 3..4
            loaded_versions = {}
            sim.save_adapter_weights = lambda tid, p: Path(p).mkdir(parents=True, exist_ok=True) or str(p)  # type: ignore[attr-defined]
            sim.load_adapter_weights = lambda tid, p, version=None: loaded_versions.__setitem__(tid, version)  # type: ignore[attr-defined]

            run_arm_experiment("trusttune_power_combo", cfg=cfg, engine=sim, env_service=es, run_dir=out_dir)
            self.assertEqual(loaded_versions, {"tenant_tool": 2, "tenant_sql": 2, "tenant_patch": 2})
            self.assertFalse((out_dir / "resume_state.json").exists())
            lines = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 4)


if __name__ == "__main__":
    unittest.main()
