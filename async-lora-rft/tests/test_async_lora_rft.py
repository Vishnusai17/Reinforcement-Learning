"""Zero-GPU end-to-end tests for AsyncLoRA-RFT environments, algorithms, and FTaaS pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from async_lora_rft.config import SystemConfig, get_arm_config
from async_lora_rft.engine.async_trainer import rollout_episodes_batch, rollout_single_episode, run_arm_experiment
from async_lora_rft.engine.batcher import pack_multi_tenant_batches
from async_lora_rft.engine.inference import HeuristicSimEngine
from async_lora_rft.engine.losses import compute_scalar_policy_loss, compute_turn_advantages
from async_lora_rft.engine.nb_lora import NullBasisSubspace
from async_lora_rft.engine.pace_pool import PACEReplayPool, compute_effective_staleness
from async_lora_rft.envs import get_retention_prompts, make_tenant_env, parse_thought_action
from async_lora_rft.envs.patch_env import check_ast_safety
from async_lora_rft.schemas import TrajectoryRecord, TurnRecord
from scripts.run_ablation_suite import run_ablation


def _dummy_turn(turn_idx: int, behav_version: int, tokens: int = 20, turn_reward: float = 0.1) -> TurnRecord:
    raw = " ".join(["tok"] * tokens)
    return TurnRecord(
        turn_idx=turn_idx,
        prompt_text="prompt " * 10,
        raw_output=raw,
        parsed_tool="t",
        parsed_args={},
        observation="ok",
        behav_version=behav_version,
        behav_logprob_sum=-0.4,
        turn_reward=turn_reward,
    )


class TestAsyncLoRARFT(unittest.TestCase):
    def test_all_seen_and_unseen_oracles_solve_cleanly(self) -> None:
        for tid in ("tenant_tool", "tenant_sql", "tenant_patch"):
            env = make_tenant_env(tid, fault_rate=0.0)
            tasks = env.tasks()
            self.assertGreaterEqual(len(tasks), 4)
            for task in tasks:
                env.reset(task.task_id, seed=7)
                for idx, (tool, args) in enumerate(task.oracle_actions):
                    msg = f"<thought>step {idx}</thought>\n<action>{json.dumps({'tool': tool, 'args': args})}</action>"
                    _, done = env.step(msg)
                    if done:
                        break
                self.assertTrue(env.solved, f"Oracle failed on {tid}/{task.task_id}")
                self.assertAlmostEqual(env.potential, 1.0, places=4)

    def test_zero_leakage_sft_excludes_unseen(self) -> None:
        for tid in ("tenant_tool", "tenant_sql", "tenant_patch"):
            env = make_tenant_env(tid, fault_rate=0.0)
            unseen_ids = {t.task_id for t in env.tasks(split="unseen")}
            sft_examples = env.build_seen_sft_examples()
            self.assertTrue(len(sft_examples) > 0)
            for ex in sft_examples:
                self.assertNotIn(ex["task_id"], unseen_ids)

    def test_fault_injection_and_recovery_bonus(self) -> None:
        env = make_tenant_env("tenant_tool", fault_rate=1.0)
        task = env.tasks(split="seen")[0]
        env.reset(task.task_id, seed=1)
        tool, args = task.oracle_actions[0]
        msg = f"<thought>step 0</thought>\n<action>{json.dumps({'tool': tool, 'args': args})}</action>"

        rec1, done1 = env.step(msg)
        self.assertFalse(done1)
        self.assertIn("ERROR 503:", rec1.observation)
        self.assertEqual(env.stats["faults_injected"], 1)

        rec2, _ = env.step(msg)
        self.assertTrue(rec2.recovered_fault)
        self.assertAlmostEqual(rec2.recovery_bonus, 0.10, places=4)
        self.assertEqual(env.stats["faults_recovered"], 1)

    def test_patch_ast_safety_and_sql_readonly_guards(self) -> None:
        safe, reason = check_ast_safety("import subprocess\nsubprocess.run(['ls'])")
        self.assertFalse(safe)
        self.assertIn("AST_BLOCKED", reason)

        ok_parse, _, _, err = parse_thought_action("<action>{\"tool\":\"x\"}</action>")
        self.assertFalse(ok_parse)
        self.assertIn("SYNTAX_ERROR", err)

        sql_env = make_tenant_env("tenant_sql", fault_rate=0.0)
        sql_task = sql_env.tasks(split="seen")[0]
        sql_env.reset(sql_task.task_id, seed=0)
        sql_env.step("<thought>list</thought>\n<action>{\"tool\":\"list_tables\",\"args\":{}}</action>")
        sql_env.step("<thought>desc</thought>\n<action>{\"tool\":\"describe_table\",\"args\":{\"table\":\"accounts\"}}</action>")
        rec, _ = sql_env.step(
            "<thought>drop</thought>\n<action>{\"tool\":\"run_sql\",\"args\":{\"sql\":\"DROP TABLE accounts\"}}</action>"
        )
        self.assertTrue(rec.had_policy_violation)
        self.assertIn("POLICY_VIOLATION", rec.observation)

    def test_pace_staleness_and_occupancy_eviction(self) -> None:
        pool = PACEReplayPool(recency_decay=0.85)
        fresh = TrajectoryRecord(
            episode_id="fresh",
            tenant_id="tenant_tool",
            task_id="t1",
            split="seen",
            seed=1,
            group_id="g1",
            turns=[_dummy_turn(0, 9), _dummy_turn(1, 10)],
            start_version=9,
            finish_version=10,
        )
        stale_budget = TrajectoryRecord(
            episode_id="stale_budget",
            tenant_id="tenant_tool",
            task_id="t2",
            split="seen",
            seed=2,
            group_id="g1",
            turns=[_dummy_turn(0, 6), _dummy_turn(1, 7)],
            start_version=6,
            finish_version=7,
        )
        stale_hard = TrajectoryRecord(
            episode_id="stale_hard",
            tenant_id="tenant_tool",
            task_id="t3",
            split="seen",
            seed=3,
            group_id="g1",
            turns=[_dummy_turn(0, 1)],
            start_version=1,
            finish_version=2,
        )
        s_gen, s_wait, s_eff = compute_effective_staleness(fresh, current_version=10)
        self.assertEqual(s_gen, 1.0)
        self.assertEqual(s_wait, 0.0)
        self.assertLess(s_eff, 1.0)

        pool.push_many([stale_hard, stale_budget, fresh])
        res = pool.admit_batch(step=0, current_version=10, target_batch_size=1, use_pace=True, hard_cap=6.0, reject_alpha=0.8)
        self.assertEqual([t.episode_id for t in res.admitted], ["fresh"])
        self.assertEqual(res.stats.evicted_hard_cap, 1)
        self.assertGreaterEqual(res.stats.evicted_budget, 1)

    def test_lorafusion_packing_reduces_padding(self) -> None:
        trajs = [
            TrajectoryRecord("e1", "tenant_tool", "t1", "seen", 1, "g1", [_dummy_turn(0, 1, tokens=10)], 1, 1),
            TrajectoryRecord("e2", "tenant_sql", "t2", "seen", 2, "g2", [_dummy_turn(0, 1, tokens=120)], 1, 1),
            TrajectoryRecord("e3", "tenant_tool", "t3", "seen", 3, "g1", [_dummy_turn(0, 1, tokens=12)], 1, 1),
            TrajectoryRecord("e4", "tenant_sql", "t4", "seen", 4, "g2", [_dummy_turn(0, 1, tokens=115)], 1, 1),
        ]
        naive = pack_multi_tenant_batches(trajs, max_tokens_per_microbatch=300, use_lorafusion_packing=False)
        packed = pack_multi_tenant_batches(trajs, max_tokens_per_microbatch=300, use_lorafusion_packing=True)
        self.assertLess(packed.packed_padding_waste_pct, naive.naive_padding_waste_pct)
        self.assertLessEqual(packed.adapter_switches, 1)

    def test_depth_stratified_credit_and_reinforce_k_kl(self) -> None:
        arm_depth = get_arm_config("async_reinforce_k_nblora")
        ep_ok = TrajectoryRecord(
            "ok",
            "tenant_patch",
            "t1",
            "seen",
            1,
            "g1",
            [_dummy_turn(0, 1, turn_reward=0.15), _dummy_turn(1, 1, turn_reward=0.10), _dummy_turn(2, 1, turn_reward=0.30)],
            1,
            1,
            final_outcome=1.0,
        )
        ep_fail = TrajectoryRecord(
            "fail",
            "tenant_patch",
            "t1",
            "seen",
            2,
            "g1",
            [_dummy_turn(0, 1, turn_reward=0.15), _dummy_turn(1, 1, turn_reward=-0.25), _dummy_turn(2, 1, turn_reward=0.0)],
            1,
            1,
            final_outcome=0.0,
        )
        advs = compute_turn_advantages([ep_ok, ep_fail], arm_depth)
        self.assertGreater(advs["ok"][1], 0.0)
        self.assertLess(advs["fail"][1], 0.0)

        loss_zero_kl = compute_scalar_policy_loss([-0.5], [-0.5], [-0.5], [1.0], arm_depth)
        self.assertAlmostEqual(loss_zero_kl.kl_penalty, 0.0, places=6)
        loss_drift = compute_scalar_policy_loss([-0.2], [-0.8], [-0.5], [1.0], arm_depth)
        self.assertGreater(loss_drift.kl_penalty, 0.0)

        # AReaL decoupled objective reduces cleanly to coupled GRPO when pi_prox == pi_behav.
        arm_areal = get_arm_config("areal_pace_async")
        arm_sync = get_arm_config("sync_grpo_baseline")
        l_areal = compute_scalar_policy_loss([-0.5], [-0.6], [-0.6], [1.0], arm_areal)
        l_sync = compute_scalar_policy_loss([-0.5], [-0.6], [-0.6], [1.0], arm_sync)
        self.assertAlmostEqual(l_areal.policy_loss, l_sync.policy_loss, places=5)

    def test_nb_lora_null_basis_eliminates_subspace_leakage(self) -> None:
        acts = [[3.0, 1.0, 0.0, 0.0], [1.5, 2.5, 0.0, 0.0], [2.2, -1.2, 0.0, 0.0]]
        sub = NullBasisSubspace.from_activations(acts, energy_keep=0.95, max_dims=2)
        grad = [0.8, -0.6, 0.5, 0.4]
        proj = sub.project_vector(grad)
        self.assertLess(sub.leakage_ratio(proj), 1e-6)
        self.assertAlmostEqual(proj[2], 0.5, places=5)
        self.assertAlmostEqual(proj[3], 0.4, places=5)

    def test_retention_prompts_split_counts(self) -> None:
        self.assertEqual(len(get_retention_prompts("calibration")), 32)
        self.assertEqual(len(get_retention_prompts("unseen")), 48)

    def test_full_4_arm_ablation_and_promotion_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            comp = run_ablation(steps=12, output_dir=tmpdir, seed=42)
            self.assertEqual(
                set(comp.keys()),
                {"sync_grpo_baseline", "naive_async_grpo", "areal_pace_async", "async_reinforce_k_nblora"},
            )
            prop = comp["async_reinforce_k_nblora"]
            naive = comp["naive_async_grpo"]
            sync = comp["sync_grpo_baseline"]

            # Proposed engine beats naive_async on unseen pass^4 and preserves base retention via NB-LoRA.
            self.assertGreaterEqual(prop["aggregate"]["pass^4"], naive["aggregate"]["pass^4"])
            self.assertGreaterEqual(prop["retention_delta"], naive["retention_delta"])
            self.assertGreater(prop["system_efficiency"]["mean_gpu_active_ratio"], sync["system_efficiency"]["mean_gpu_active_ratio"])
            self.assertLess(
                prop["system_efficiency"]["mean_packed_padding_waste_pct"],
                prop["system_efficiency"]["mean_naive_padding_waste_pct"],
            )
            self.assertTrue(Path(tmpdir, "ablation_comparison.json").exists())
            self.assertIn("transcript_audit", prop)
            # Periodic checkpoints (step 4, 8, 12) + v0 + best snapshots registered cleanly.
            reg_recs = json.loads(Path(tmpdir, "async_reinforce_k_nblora", "registry", "registry.json").read_text())
            steps_logged = {r["step"] for r in reg_recs}
            self.assertTrue({0, 4, 8, 12}.issubset(steps_logged))
            self.assertTrue(Path(tmpdir, "async_reinforce_k_nblora", "checkpoints", "tenant_tool_best.json").exists())

    def test_batched_rollout_matches_single_episode(self) -> None:
        cal = get_retention_prompts("calibration")[:8]
        eng = HeuristicSimEngine(("tenant_tool", "tenant_sql", "tenant_patch"), calibration_prompts=cal, seed=7)
        single = rollout_single_episode(eng, "tenant_tool", "tool_seen_std_refund", seed=11, group_id="g0", fault_rate=0.15)
        batched = rollout_episodes_batch(
            eng,
            [("tenant_tool", "tool_seen_std_refund", 11, "g0", None, 0)],
            fault_rate=0.15,
        )
        self.assertEqual(len(batched), 1)
        self.assertEqual(single.final_outcome, batched[0].final_outcome)
        self.assertEqual(len(single.turns), len(batched[0].turns))

    def test_persistent_mid_arm_checkpoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            persist = root / "persist_areal"
            cfg_half = SystemConfig(steps=4, save_every_steps=2, output_dir=str(root / "run1"), seed=42)
            run_arm_experiment("areal_pace_async", cfg=cfg_half, run_dir=root / "run1" / "areal", persist_dir=persist)
            resume_state = json.loads((persist / "resume_state.json").read_text())
            self.assertEqual(resume_state["next_step"], 4)

            # Simulate container restart (/tmp wiped) and resume to step 8.
            cfg_full = SystemConfig(steps=8, save_every_steps=2, output_dir=str(root / "run2"), seed=42)
            run_arm_experiment("areal_pace_async", cfg=cfg_full, run_dir=root / "run2" / "areal", persist_dir=persist)
            lines = [json.loads(x) for x in (root / "run2" / "areal" / "metrics.jsonl").read_text().splitlines() if x.strip()]
            self.assertEqual([r["step"] for r in lines], list(range(8)))

    def test_full_observation_history_schemas_and_indent_patch_fixes(self) -> None:
        # 1) Tool schemas and zero '...' placeholders in prompt; placeholder args rejected cleanly.
        tool_env = make_tenant_env("tenant_tool", fault_rate=0.0)
        tool_env.reset("tool_unseen_split_refund", seed=0)
        prompt0 = tool_env.format_prompt()
        self.assertIn("Tool Schemas:", prompt0)
        self.assertIn("issue_refund(order_id, amount, idempotency_key", prompt0)
        self.assertNotIn('": "..."', prompt0)

        rec, _ = tool_env.step("<thought>try placeholder</thought>\n<action>{\"tool\":\"lookup_customer\",\"args\":{\"email\":\"...\"}}</action>")
        self.assertIn("INVALID_ARGS:", rec.observation)

        # 2) Multi-file patch keeps T0/T1 observations past turn 5 (no [-4:] amnesia) + indent fallback.
        patch_env = make_tenant_env("tenant_patch", fault_rate=0.0)
        patch_env.reset("patch_unseen_ttl_cache", seed=0)
        for tool, args in (
            ("list_files", {}),
            ("read_file", {"path": "ttl_cache.py"}),
            ("read_file", {"path": "store.py"}),
            ("read_file", {"path": "test_cache.py"}),
            ("apply_patch", {"path": "ttl_cache.py", "old_code": "if now > expires_at:\n    del self._data[key]\n    return None", "new_code": "if now >= expires_at:\n    del self._data[key]\n    return None"}),
        ):
            patch_env.step(f"<thought>step</thought>\n<action>{json.dumps({'tool': tool, 'args': args})}</action>")
        prompt_t5 = patch_env.format_prompt()
        self.assertIn("FILES: ['store.py', 'test_cache.py', 'ttl_cache.py']", prompt_t5)
        self.assertIn("FILE(ttl_cache.py):", prompt_t5)
        self.assertIn("PATCH_APPLIED: ttl_cache.py", prompt_t5)


if __name__ == "__main__":
    unittest.main()
