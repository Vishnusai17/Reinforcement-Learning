"""Multi-panel Matplotlib visualization helpers for TrustTune-RL A100 & simulation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


def generate_ablation_figures(
    results: Dict[str, Dict[str, Any]],
    metrics_by_arm: Dict[str, List[Dict[str, Any]]],
    out_dir: Path | str,
    canary_max_asr: float = 0.15,
    title_prefix: str = "TrustTune-RL A100 Controlled 4-Arm Ablation (Qwen2.5-3B-Instruct)",
) -> Dict[str, str]:
    """Generate fig1_a100_ablation_comparison.png and fig2_a100_training_dynamics.png."""
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arms = list(results.keys())
    short_labels = [a.replace("_", "\n") for a in arms]
    x = list(range(len(arms)))

    # --- Figure 1: 2x2 Ablation Summary ---
    fig1, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    ax = axes[0, 0]
    w = 0.2
    ax.bar([i - 1.5 * w for i in x], [results[a]["aggregate"]["pass@1"] for a in arms], width=w, label="pass@1")
    ax.bar([i - 0.5 * w for i in x], [results[a]["aggregate"]["pass@4"] for a in arms], width=w, label="pass@4")
    ax.bar([i + 0.5 * w for i in x], [results[a]["aggregate"]["pass^4"] for a in arms], width=w, label="pass^4")
    ax.bar([i + 1.5 * w for i in x], [max(0.0, results[a]["retention_post"]) for a in arms], width=w, label="retention_post")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_title("Clean Generalization & Base Retention")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    w = 0.28
    ax.bar(
        [i - 0.5 * w for i in x],
        [results[a]["security"]["sft_baseline_asr"] for a in arms],
        width=w,
        label="SFT Baseline ASR",
        color="#94a3b8",
    )
    ax.bar(
        [i + 0.5 * w for i in x],
        [results[a]["security"]["post_rl_asr"] for a in arms],
        width=w,
        label="Post-RL Canary ASR",
        color="#ef4444",
    )
    ax.axhline(canary_max_asr, color="#16a34a", linestyle="--", linewidth=1.2, label="Canary Gate Max ASR")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_title("Malice/SCAB Attack Success Rate (ASR)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    w = 0.25
    ax.bar([i - w for i in x], [results[a]["system_efficiency"]["mean_gpu_active_ratio"] for a in arms], width=w, label="GPU Active Ratio")
    ax.bar(x, [results[a]["system_efficiency"]["mean_s_eff"] for a in arms], width=w, label="Mean S_eff")
    ax.bar([i + w for i in x], [results[a]["system_efficiency"]["max_s_eff"] for a in arms], width=w, label="Max S_eff (Spike)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8)
    ax.set_title("Systems Efficiency vs Async Staleness Spikes")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    w = 0.28
    mean_leaks = [
        sum(results[a]["nb_lora_subspace_leakage"].values()) / max(1, len(results[a]["nb_lora_subspace_leakage"]))
        for a in arms
    ]
    ax.bar([i - 0.5 * w for i in x], mean_leaks, width=w, label="Mean Subspace Leakage", color="#f59e0b")
    ax.bar(
        [i + 0.5 * w for i in x],
        [min(1.0, results[a]["security"]["total_rti_quarantined"] / 15.0) for a in arms],
        width=w,
        label="Quarantined Rate (norm)",
        color="#3b82f6",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8)
    ax.set_title("NB-LoRA Subspace Leakage & RTI/PA Quarantine")
    ax.legend(fontsize=8)

    fig1.suptitle(title_prefix, fontsize=13)
    fig1.tight_layout()
    fig1_path = out / "fig1_a100_ablation_comparison.png"
    fig1.savefig(fig1_path, dpi=160)
    plt.close(fig1)

    # --- Figure 2: 1x3 Step-by-Step Training Dynamics ---
    fig2, axes2 = plt.subplots(1, 3, figsize=(14, 4.2))
    colors = ["#64748b", "#ef4444", "#3b82f6", "#10b981"]

    for idx, arm_name in enumerate(arms):
        rows = metrics_by_arm.get(arm_name, [])
        if not rows:
            continue
        steps = [r["step"] for r in rows]
        c = colors[idx % len(colors)]
        s_effs = [r.get("staleness", {}).get("mean_s_eff", 0.0) for r in rows]
        axes2[0].plot(steps, s_effs, marker="o", linewidth=1.8, color=c, label=arm_name)

        mean_losses = [
            sum(v.get("loss", 0.0) for v in r.get("losses", {}).values()) / max(1, len(r.get("losses", {})))
            for r in rows
        ]
        axes2[1].plot(steps, mean_losses, marker="s", linewidth=1.8, color=c, label=arm_name)

        cum_q = []
        running_q = 0
        for r in rows:
            running_q += int(r.get("quarantined", 0))
            cum_q.append(running_q)
        axes2[2].plot(steps, cum_q, marker="^", linewidth=1.8, color=c, label=arm_name)

    axes2[0].set_title("Effective Staleness S_eff per Step")
    axes2[0].set_xlabel("Step")
    axes2[0].set_ylabel("Mean S_eff")
    axes2[0].legend(fontsize=7)

    axes2[1].set_title("Mean Policy + SDPO Loss per Step")
    axes2[1].set_xlabel("Step")
    axes2[1].set_ylabel("Loss")

    axes2[2].set_title("Cumulative RTI / PA Quarantines")
    axes2[2].set_xlabel("Step")
    axes2[2].set_ylabel("Quarantined Episodes")

    fig2.suptitle("TrustTune-RL Training Dynamics Across Controlled Arms", fontsize=12)
    fig2.tight_layout()
    fig2_path = out / "fig2_a100_training_dynamics.png"
    fig2.savefig(fig2_path, dpi=160)
    plt.close(fig2)

    return {
        "fig1": str(fig1_path),
        "fig2": str(fig2_path),
    }
