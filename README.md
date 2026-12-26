# Reinforcement Learning Hub (`Vishnusai17/Reinforcement-Learning`)

Standalone portfolio repository for production Reinforcement Learning, post-training systems, multi-turn agent RL, and Fine-Tuning-as-a-Service (RFTaaS) research implementations.

## Projects

| Project | Research Synthesis & Core Focus | Verified Hardware Benchmark | Docs |
| :--- | :--- | :--- | :--- |
| **[`async-lora-rft/`](async-lora-rft/)** | Multi-tenant async RL post-training unifying **AReaL**, **PACE**, **REINFORCE-K + Dr.GRPO**, **LoRAFusion**, and **NB-LoRA** | `Qwen/Qwen2.5-3B-Instruct` on NVIDIA A100 (`0.500 pass@4`, `0.000000` NB-LoRA leakage, `9.15%` pad waste, `0.04` mean $S_{\text{eff}}$) | [`README`](async-lora-rft/README.md) · [`Technical Report PDF`](async-lora-rft/docs/AsyncLoRA_RFT_Complete_Guide.pdf) |
| **[`trusttune-rl/`](trusttune-rl/)** | Supply-chain-safe & backdoor-resistant multi-tenant FTaaS RL synthesizing **RTI**, **Progress Advantage**, **VeriLoRA**, **Ostrom Governance**, **GSPO/PACE/LoRAFusion**, **SDPO**, and **NB-LoRA** | `Qwen/Qwen2.5-3B-Instruct` on NVIDIA A100 (`0.0000` Post-RL ASR vs `0.4062` baseline, `0.000000` NB-LoRA leakage, `0.5500 pass@1`, `0.6000 pass@4`) | [`README`](trusttune-rl/README.md) · [`Technical Report PDF`](trusttune-rl/docs/TrustTune_RL_Complete_Guide.pdf) |

## Repository Conventions
Each project lives in its own self-contained folder with:
- Clean modular Python source package & `pyproject.toml`
- Deterministic zero-GPU unit tests & oracle verifiers
- Executed real-GPU training notebook, canonical result JSONs/figures, and PDF architecture report
