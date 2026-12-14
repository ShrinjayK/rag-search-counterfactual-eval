# src/evaluation/generate_plots_and_report.py
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def parse_ci_bounds(ci_str: str) -> tuple[float, float]:
    cleaned = str(ci_str).strip().lstrip("[").rstrip("]")
    lo_s, hi_s = cleaned.split(",")
    return float(lo_s.strip()), float(hi_s.strip())


def generate_all_figures() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    res_dir = Path("artifacts/results")
    fig_dir = Path("artifacts/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Figure 1: Holdout Retrieval Systems & Stratified Query Slice Lift
    # -------------------------------------------------------------------------
    hold_df = pd.read_csv(res_dir / "stage4_holdout_metrics.csv")
    slice_df = pd.read_csv(res_dir / "stage7_slice_breakdown.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    short_names = {
        "1_BM25_Only": "BM25",
        "2_FAISS_Dense_Only": "FAISS Dense",
        "3_Hybrid_RRF_CrossEncoder": "Hybrid-CE",
        "4_Confidence_Gated_Hybrid_RAG": "Gated RAG",
    }
    hold_df["label"] = hold_df["system"].map(short_names)
    melted = hold_df.melt(
        id_vars="label",
        value_vars=["nDCG@10", "MRR@10", "Recall@50"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(
        data=melted, x="Metric", y="Score", hue="label", palette="viridis", ax=axes[0]
    )
    axes[0].set_title("Locked Holdout Retrieval Performance (N = 7,461 Queries)")
    axes[0].set_ylim(0, 0.65)
    axes[0].legend(title="System", loc="upper left")

    sub_slices = slice_df[slice_df["slice"] != "All Holdout Queries"].copy()
    colors = ["#2a9d8f" if v >= 0 else "#e76f51" for v in sub_slices["lift_vs_bm25_pp"]]
    axes[1].barh(sub_slices["slice"], sub_slices["lift_vs_bm25_pp"], color=colors)
    axes[1].axvline(0, color="black", linewidth=0.9)
    axes[1].set_title("Gated Hybrid RAG nDCG@10 Lift vs. BM25 by Query Slice (pp)")
    axes[1].set_xlabel("nDCG@10 Gain over BM25 (percentage points)")
    axes[1].invert_yaxis()

    plt.tight_layout()
    fig1_path = fig_dir / "fig1_retrieval_and_slices.png"
    plt.savefig(fig1_path, dpi=300)
    plt.close()

    # -------------------------------------------------------------------------
    # Figure 2: Counterfactual OPE (IPS / SNIPS / DR) & CUPED A/B Lift
    # -------------------------------------------------------------------------
    ope_df = pd.read_csv(res_dir / "stage5_ope_results.csv")
    ab_df = pd.read_csv(res_dir / "stage6_cuped_ab_readout.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    pol_map = {
        "1_BM25_Baseline_Policy": "BM25 Policy",
        "2_Hybrid_RRF_CrossEncoder": "Hybrid-CE Policy",
        "3_Confidence_Gated_Hybrid_RAG": "Gated RAG Policy",
    }
    ope_df["pol_label"] = ope_df["policy"].map(pol_map)
    est_order = ["IPS", "Clipped_SNIPS", "Doubly_Robust"]
    pol_order = ["BM25 Policy", "Hybrid-CE Policy", "Gated RAG Policy"]
    x_base = np.arange(len(pol_order))
    offsets = [-0.22, 0.0, 0.22]
    est_colors = ["#457b9d", "#2a9d8f", "#e9c46a"]

    for idx_e, est in enumerate(est_order):
        sub = ope_df[ope_df["estimator"] == est].set_index("pol_label").loc[pol_order]
        vals = sub["estimated_debiased_ctr"].to_numpy()
        err_lo = vals - sub["ci_95_low"].to_numpy()
        err_hi = sub["ci_95_high"].to_numpy() - vals
        axes[0].errorbar(
            x_base + offsets[idx_e],
            vals,
            yerr=[err_lo, err_hi],
            fmt="o",
            capsize=4,
            linewidth=2,
            color=est_colors[idx_e],
            label=est.replace("_", " "),
        )

    naive_val = float(ope_df["naive_logged_ctr"].iloc[0])
    axes[0].axhline(
        naive_val,
        linestyle="--",
        color="#e63946",
        label=f"Naive Logged CTR ({naive_val:.3f})",
    )
    axes[0].set_xticks(x_base)
    axes[0].set_xticklabels(pol_order)
    axes[0].set_ylabel("Estimated Position-Debiased CTR")
    axes[0].set_title("Off-Policy Counterfactual Evaluation (95% Bootstrap CIs)")
    axes[0].legend(loc="upper left")

    trt_df = ab_df[ab_df["arm"] != "1_Control_BM25"].copy()
    arm_labels = [
        "Hybrid-CE\n(0% LLM)",
        "Gated RAG\n(~24% LLM)",
        "Ungated RAG\n(100% LLM)",
    ]
    lifts = trt_df["cuped_lift_pp"].to_numpy()
    bounds = [parse_ci_bounds(s) for s in trt_df["cuped_ci95_pp"]]
    ci_lo = np.array([lifts[i] - bounds[i][0] for i in range(len(lifts))])
    ci_hi = np.array([bounds[i][1] - lifts[i] for i in range(len(lifts))])
    bar_colors = ["#457b9d", "#2a9d8f", "#e76f51"]

    axes[1].bar(arm_labels, lifts, color=bar_colors, alpha=0.88, width=0.5)
    axes[1].errorbar(
        arm_labels,
        lifts,
        yerr=[ci_lo, ci_hi],
        fmt="none",
        ecolor="black",
        capsize=5,
        linewidth=1.8,
    )
    axes[1].axhline(0, color="black", linewidth=0.9)
    axes[1].set_ylabel("CUPED-Adjusted Conversion Lift vs. BM25 (pp)")
    axes[1].set_title("Holdout CUPED A/B Readout (Latency-Penalized Net Conversion)")

    plt.tight_layout()
    fig2_path = fig_dir / "fig2_ope_and_cuped_ab.png"
    plt.savefig(fig2_path, dpi=300)
    plt.close()

    # -------------------------------------------------------------------------
    # Figure 3: Routing Threshold Pareto Frontier (Net Conversion vs. Latency)
    # -------------------------------------------------------------------------
    pareto_df = pd.read_csv(res_dir / "stage6_pareto_frontier.csv")
    fig, ax1 = plt.subplots(figsize=(9, 5))

    color_conv = "#2a9d8f"
    ax1.plot(
        pareto_df["llm_routing_pct"],
        pareto_df["net_lift_vs_bm25_pp"],
        marker="o",
        linewidth=2.4,
        color=color_conv,
        label="Net Conversion Lift vs. BM25 (pp)",
    )
    ax1.set_xlabel("Queries Routed to qwen3:4b (%)")
    ax1.set_ylabel("Net Conversion Lift vs. BM25 (pp)", color=color_conv)
    ax1.tick_params(axis="y", labelcolor=color_conv)
    ax1.axvline(
        25,
        linestyle="--",
        color="#264653",
        alpha=0.8,
        label="Confidence-Gated Operating Point (~24-25%)",
    )

    ax2 = ax1.twinx()
    color_lat = "#e76f51"
    ax2.plot(
        pareto_df["llm_routing_pct"],
        pareto_df["p95_latency_ms"],
        marker="s",
        linestyle=":",
        linewidth=2.0,
        color=color_lat,
        label="p95 Search Latency (ms)",
    )
    ax2.set_ylabel("p95 Search Latency (ms)", color=color_lat)
    ax2.tick_params(axis="y", labelcolor=color_lat)

    plt.title("Relevance vs. Latency Pareto Frontier Across LLM Routing Thresholds")
    fig.tight_layout()
    fig3_path = fig_dir / "fig3_latency_pareto_frontier.png"
    plt.savefig(fig3_path, dpi=300)
    plt.close()

    print("Generated all 3 portfolio figures:")
    print(f"  1. {fig1_path}")
    print(f"  2. {fig2_path}")
    print(f"  3. {fig3_path}")


if __name__ == "__main__":
    generate_all_figures()
