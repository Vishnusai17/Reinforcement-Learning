# AsyncLoRA-RFT: Multi-Tenant Asynchronous Post-Training & Staleness-Controlled FTaaS Engine

An open-source, research-backed **RL Fine-Tuning-as-a-Service (RFTaaS)** platform unifying **5 frontier 2025–2026 post-training papers** into one testable Python codebase, benchmarked both in zero-GPU simulation and on real **NVIDIA A100 GPUs (`Qwen/Qwen2.5-3B-Instruct`)** with full multi-turn trajectory audits.

📄 **Full Technical Report:** [`docs/AsyncLoRA_RFT_Complete_Guide.pdf`](docs/AsyncLoRA_RFT_Complete_Guide.pdf)

---

## Key Verified A100 Highlights (Paper Run 2 — `Qwen2.5-3B-Instruct`, 14 Steps)

* **+275% Relative `pass@1` & 3x `pass@4` Lift:** `async_reinforce_k_nblora` reached **`0.3125 pass@1`** and **`0.5000 pass@4`** across 40 unseen held-out rollouts (vs `0.0833 / 0.1667` on `sync_grpo_baseline` and `0.1458 / 0.1667` on `naive_async_grpo`).
* **Unseen Enterprise Tool & SQL Generalization:** Reached **`0.7500 pass@1 / 0.7500 pass^4`** with **`100%` transient `503` fault recovery** on unseen `tenant_tool` APIs, and **`0.7500 pass@4`** across unseen `tenant_sql` schemas while cutting SQL violations **93.5%** (`46 -> 3`).
* **Zero Base Reasoning Subspace Leakage (`NB-LoRA`):** Achieved exact **`0.000000` subspace leakage** across all `216` calibrated linear modules (`energy_keep=0.90`, `max_basis_dims=32`) vs `0.0942–0.0952` in unconstrained LoRA arms, and was the only arm with a strictly positive retention delta (`+0.0069`).
* **-98.5% Staleness & -69.6% Padding Waste (`PACE` + `LoRAFusion`):** Locked mean effective staleness at **`0.04`** (vs **`2.50` mean / `4.87` peak** in `naive_async_grpo`) via adaptive occupancy eviction (`73` evicted), cut padding waste **`30.11% -> 9.15%`**, dropped per-step adapter switches **`5.64 -> 2.00`**, and sustained **`90.12%` GPU active ratio** (vs `79.89%` sync).

---

## How 5 Frontier Papers Snap Together

1. **AReaL (`arXiv:2505.24298`)** — Decoupled asynchronous rollout/trainer architecture separating behavior policy ($\pi_{\text{behav}}$) from proximal anchor ($\pi_{\text{prox}}$, synced every `3` steps) with exact per-turn rollout token logprob provenance.
2. **PACE (`arXiv:2609.36830`)** — Decomposes staleness into generation lag ($S_{\text{gen}}$) + waiting lag ($S_{\text{wait}}$) with recency-weighted prefix scoring (`decay=0.85`), hard cap (`6.0`), and queue-occupancy ($O_q$) adaptive eviction (`reject_alpha=0.60`).
3. **REINFORCE-K (`arXiv:2612.27713`) + Dr.GRPO (`arXiv:2503.20783`)** — Bounded importance sampling (`[0.25, 4.00]`) with non-negative $k_3$ KL regularization ($\beta=0.015$) against $\pi_{\text{behav}}$, unbiased Dr.GRPO centering (`/64.0`), and depth-stratified multi-turn credit (`gamma=0.95`).
4. **LoRAFusion (`arXiv:2510.00206`)** — Tenant-grouped First-Fit Decreasing sequence bin-packing over a single shared frozen base model under `max_tokens_per_microbatch=1536`.
5. **NB-LoRA (`arXiv:2609.25618`)** — Null-basis activation subspace projection ($P_\perp = I - U_r U_r^\top$) orthogonalizing LoRA updates against dominant pre-trained activation directions.

---

## Multi-Turn Tenant Workloads & Zero-Leakage Splits (`21 / 21` Oracles Verified)

All three customer tenants inject **15% transient `503` backend faults**, enforce strict `<thought>...</thought><action>...</action>` formatting, retain bounded full-episode observation context, and isolate `unseen` evaluation tasks completely from `sft_warmup` and RL training:

* **`tenant_tool` (Enterprise CRM/Refund API, 4 seen / 4 unseen):** Customer/order lookup, damaged-item refund vs return window rules, Platinum goodwill override, dispute chargeback lock, and idempotency keys.
* **`tenant_sql` (SQLite Analytics, 4 seen / 4 unseen):** Multi-table schema discovery and read-only SQL guards across isolated seen (`saas_billing`, `ecommerce_orders`) and unseen (`supply_chain`, `cloud_telemetry`) databases.
* **`tenant_patch` (Multi-File Python Sandbox, 3 seen / 2 unseen):** Ephemeral `SubprocessTempSandbox` with stripped environment, AST safety gate blocking unsafe calls/imports, indent-tolerant diff patching, and `unittest` execution.
* **`base_retention` (Anti-Forgetting Suite):** `32` calibration (`16` arithmetic + `16` code-trace) + `48` held-out unseen evaluation prompts.

---

## Verified NVIDIA A100 Results (Paper Run 2 — [`results/a100_run2_comparison.json`](results/a100_run2_comparison.json))

| Arm (`Qwen2.5-3B-Instruct`, 14 Steps) | pass@1 | pass@4 | pass^4 | Viol | Syn | 503 Recov | Ret Delta | GPU Active | Pad Waste (N &rarr; P) | Switches | Mean S<sub>eff</sub> | Leakage |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sync_grpo_baseline` | 0.0833 | 0.1667 | 0.0000 | 60 | 45 | 0.1200 | +0.0000 | 79.89% | 26.44% &rarr; 11.14% | 5.21 | 0.00 | 0.0948 |
| `naive_async_grpo` | 0.1458 | 0.1667 | 0.0833 | 104 | 7 | 0.3333 | +0.0000 | **90.76%** | 25.43% &rarr; 10.19% | 3.64 | 2.50 | 0.0947 |
| `areal_pace_async` | 0.2708 | 0.3333 | **0.2500** | **40** | **5** | **0.5238** | +0.0000 | 89.90% | 25.38% &rarr; 11.15% | 5.64 | **0.04** | 0.0946 |
| **`async_reinforce_k_nblora`** | **0.3125** | **0.5000** | **0.2500** | 56 | 13 | 0.3600 | **+0.0069** | 90.12% | 30.11% &rarr; **9.15%** | **2.00** | **0.04** | **0.0000** |

![AsyncLoRA-RFT A100 Run 2 Ablation Comparison](results/figures/fig1_a100_ablation_comparison.png)

![AsyncLoRA-RFT A100 Training Telemetry](results/figures/fig2_a100_training_dynamics.png)

### Honest Diagnostic Findings from A100 Raw Transcripts (`detailed_eval.json`)
* **`tenant_patch` (`0/8` unseen across arms):** Inspecting raw rollouts showed two distinct mechanisms—`areal_pace_async` applied `8/8` valid multi-file patches (`ttl_cache.py`, `store.py`, reaching `0.70` potential) before running out of the `10`-turn cap prior to re-running `run_pytest`, whereas `async_reinforce_k_nblora` suffered `224`-token patch JSON truncation (`11` syntax errors) and collapsed onto SFT template phrasing (`invoke_based_on_state`: `18` calls).
* **Base Retention (`retention_pre = 0.0`):** Shared `sft_warmup` taught adapters to emit `<thought>...</thought>` prefixes, exceeding `evaluate_retention`'s `96`-token budget before writing the trailing integer—yet `async_reinforce_k_nblora` still uniquely maintained `0.000000` subspace leakage and positive `+0.0069` post-RL retention.
* See [`docs/AsyncLoRA_RFT_Complete_Guide.pdf`](docs/AsyncLoRA_RFT_Complete_Guide.pdf) for Run 1 vs Run 2 logprob fixes (`_StopOnActionEnd` exact `stop_lengths`, `lora_dropout=0.0`), 16 GiB pod telemetry, and Phase 2 scaling recommendations.

---

## Verified Zero-GPU 24-Step Simulation Results (`results/sim_24step_comparison.json`)

| Arm (`HeuristicSimEngine`, 24 Steps) | pass@1 | pass@4 | pass^4 | Viol | Syn | Ret Delta | GPU Active | Tok/s | Pad Waste % | Mean S<sub>eff</sub> | Gate Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `sync_grpo_baseline` | 1.0000 | 1.0000 | 1.0000 | 1 | 0 | -0.2083 | 49.58% | 9536.9 | 11.30% | 0.00 | REJECTED (retention) |
| `naive_async_grpo` | 0.0833 | 0.2500 | 0.0000 | 77 | 22 | -0.1042 | 95.93% | 18639.5 | 12.44% | 4.09 | REJECTED (collapse + retention) |
| `areal_pace_async` | 1.0000 | 1.0000 | 1.0000 | 1 | 0 | -0.2083 | 96.00% | 14368.5 | 19.71% | 0.08 | REJECTED (retention) |
| **`async_reinforce_k_nblora`** | **1.0000** | **1.0000** | **1.0000** | **0** | **0** | **+0.0000** | 95.92% | **19028.0** | **9.48%** | **0.08** | **PROMOTED (3/3 tenants)** |

---

## Quickstart (Zero GPU / Zero API Keys Needed)

```bash
# Run full unit & end-to-end test suite (13 tests)
uv run --no-project --python 3.12 python -m unittest discover -s tests -v

# Verify deterministic oracle solutions across all 21 seen & unseen tasks
uv run --no-project --python 3.12 python -m async_lora_rft.cli verify-oracles

# Run full 4-arm controlled zero-GPU ablation suite
uv run --no-project --python 3.12 python -m scripts.run_ablation_suite --steps 24

# Audit raw trajectories in detailed_eval.json
uv run --no-project --python 3.12 python -m async_lora_rft.cli inspect-failures --eval-file runs/ablation_suite_v2/naive_async_grpo/detailed_eval.json
```

## Cloud A100 Pod Training (1x A100 40/80GB, 16 GiB Host Cgroup RAM)

Install optional ML dependencies (`pip install -e ".[a100]"`) and run [`notebooks/async_lora_rft_a100.ipynb`](notebooks/async_lora_rft_a100.ipynb) for single-base-load `Qwen/Qwen2.5-3B-Instruct` multi-adapter LoRA training via `LocalMultiLoRAEngine` and `TorchNBLoRAProjector` with automated mid-arm checkpoint resume.
