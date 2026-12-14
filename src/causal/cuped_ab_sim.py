# src/causal/cuped_ab_sim.py
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy import stats


def compute_mde(
    p_base: float,
    n_per_arm: int,
    alpha: float = 0.05,
    power: float = 0.80,
    rho: float = 0.0,
) -> float:
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    var = p_base * (1.0 - p_base) * (1.0 - rho**2)
    return float((z_alpha + z_beta) * np.sqrt(2.0 * var / n_per_arm))


def cuped_adjust(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float, float]:
    x_centered = x - np.mean(x)
    var_x = float(np.var(x_centered, ddof=1))
    if var_x < 1e-12:
        return y.copy(), 0.0, 0.0
    theta = float(np.cov(y, x_centered, ddof=1)[0, 1] / var_x)
    y_cuped = y - theta * x_centered
    rho = float(np.corrcoef(y, x)[0, 1])
    return y_cuped, theta, rho


def run_stage6_cuped_ab(config_path: str = "configs/experiment_config.yaml") -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["random_seed"])
    alpha = float(cfg["ab_simulation"]["alpha"])
    power = float(cfg["ab_simulation"]["power"])
    target_rho = float(cfg["ab_simulation"]["cuped_target_rho"])
    lat_budget = float(cfg["ab_simulation"]["latency_budget_ms"])
    lat_pen_per_100ms = float(cfg["ab_simulation"]["latency_penalty_per_100ms"])

    results_dir = Path("artifacts/results")
    hold_cand = pd.read_parquet(results_dir / "stage4_candidates_holdout.parquet")
    judgments = pd.read_parquet("data/processed/judgments_split.parquet")
    hold_j = judgments[judgments["split"] == "holdout"]

    # Map query -> exact product set
    exact_map: dict[str, set[str]] = {
        qid: set(grp.loc[grp["esci_label"] == "E", "product_id"])
        for qid, grp in hold_j.groupby("query_id", sort=False)
    }

    rng = np.random.default_rng(seed + 777)
    n_q = len(hold_cand)

    # Pre-experiment user propensity covariate X_i (correlated with baseline session conversion)
    base_user_propensity = rng.normal(loc=0.14, scale=0.045, size=n_q)
    base_user_propensity = np.clip(base_user_propensity, 0.02, 0.35)

    # Empirical measured Ollama latencies from routed queries
    measured_llm_lats = hold_cand.loc[
        hold_cand["llm_called"], "llm_latency_ms"
    ].to_numpy()
    mean_llm_lat = (
        float(np.mean(measured_llm_lats)) if len(measured_llm_lats) > 0 else 450.0
    )

    def simulate_arm_outcomes(
        top10_lists: list[list[str]],
        latencies_ms: np.ndarray,
        arm_seed_offset: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        arm_rng = np.random.default_rng(seed + arm_seed_offset)
        conv_probs = np.empty(n_q, dtype=np.float64)
        for i, (qid, top10) in enumerate(zip(hold_cand["query_id"], top10_lists)):
            ex_set = exact_map.get(qid, set())
            # Position-weighted exact hit quality in top-5
            rel_signal = sum(
                (1.0 / np.log2(r + 2))
                for r, pid in enumerate(top10[:5])
                if pid in ex_set
            )
            rel_signal = min(rel_signal / 2.5, 1.0)

            excess_lat = max(0.0, float(latencies_ms[i]) - lat_budget)
            lat_penalty = (excess_lat / 100.0) * lat_pen_per_100ms

            p_conv = 0.55 * base_user_propensity[i] + 0.095 * rel_signal - lat_penalty
            conv_probs[i] = float(np.clip(p_conv, 0.005, 0.85))

        outcomes = (arm_rng.random(n_q) < conv_probs).astype(np.float64)
        return outcomes, conv_probs

    bm25_top10 = [list(p)[:10] for p in hold_cand["bm25_pids"]]
    ce_top10 = [list(p)[:10] for p in hold_cand["hybrid_ce_top50"]]
    gated_top10 = [list(p)[:10] for p in hold_cand["gated_rag_top50"]]

    lat_bm25 = np.full(n_q, 12.0)
    lat_ce = np.full(n_q, 28.0)
    lat_gated = 28.0 + hold_cand["llm_latency_ms"].to_numpy()
    # Counterfactual 100% LLM arm: every query incurs measured Ollama latency
    lat_full_llm = 28.0 + rng.choice(measured_llm_lats, size=n_q, replace=True)

    y_ctrl, _ = simulate_arm_outcomes(bm25_top10, lat_bm25, arm_seed_offset=10)
    y_ce, _ = simulate_arm_outcomes(ce_top10, lat_ce, arm_seed_offset=20)
    y_gated, _ = simulate_arm_outcomes(gated_top10, lat_gated, arm_seed_offset=30)
    y_full_llm, _ = simulate_arm_outcomes(gated_top10, lat_full_llm, arm_seed_offset=40)

    # Power & MDE readout
    p0 = float(np.mean(y_ctrl))
    mde_raw = compute_mde(p0, n_q, alpha=alpha, power=power, rho=0.0)
    y_ctrl_cuped, theta, emp_rho = cuped_adjust(y_ctrl, base_user_propensity)
    mde_cuped = compute_mde(p0, n_q, alpha=alpha, power=power, rho=abs(emp_rho))

    print(
        "\n=== Pre-Experiment Power & CUPED Variance Reduction (Holdout N = {:,}) ===".format(
            n_q
        )
    )
    print(f"Baseline Conversion Rate (Control) : {p0*100:.2f}%")
    print(
        f"Empirical Pre-Post Correlation rho : {emp_rho:.3f} (Variance reduction: {(emp_rho**2)*100:.1f}%)"
    )
    print(f"Raw MDE (80% power, alpha=0.05)    : +{mde_raw*100:.2f} pp")
    print(f"CUPED MDE (80% power, alpha=0.05)  : +{mde_cuped*100:.2f} pp")

    ab_rows = []
    for arm_name, y_trt, lats, call_rate in [
        ("1_Control_BM25", y_ctrl, lat_bm25, 0.0),
        ("2_Treatment_A_Hybrid_CE", y_ce, lat_ce, 0.0),
        (
            "3_Treatment_B_Gated_Hybrid_RAG",
            y_gated,
            lat_gated,
            float(hold_cand["llm_called"].mean() * 100),
        ),
        ("4_Treatment_C_Ungated_100pct_LLM", y_full_llm, lat_full_llm, 100.0),
    ]:
        # Pool Control + Treatment for valid CUPED theta estimation
        pooled_y = np.concatenate([y_ctrl, y_trt])
        pooled_x = np.concatenate([base_user_propensity, base_user_propensity])
        pooled_cuped, _, _ = cuped_adjust(pooled_y, pooled_x)
        c_adj = pooled_cuped[:n_q]
        t_adj = pooled_cuped[n_q:]

        raw_lift = float(np.mean(y_trt) - np.mean(y_ctrl))
        _, p_raw = stats.ttest_ind(y_trt, y_ctrl, equal_var=False)

        cuped_lift = float(np.mean(t_adj) - np.mean(c_adj))
        se_cuped = float(
            np.sqrt(np.var(t_adj, ddof=1) / n_q + np.var(c_adj, ddof=1) / n_q)
        )
        _, p_cuped = stats.ttest_ind(t_adj, c_adj, equal_var=False)

        ab_rows.append(
            {
                "arm": arm_name,
                "llm_call_rate_%": round(call_rate, 1),
                "p95_latency_ms": round(float(np.percentile(lats, 95)), 1),
                "conv_rate_%": round(float(np.mean(y_trt)) * 100, 2),
                "raw_lift_pp": round(raw_lift * 100, 2),
                "p_value_raw": round(float(p_raw), 5),
                "cuped_lift_pp": round(cuped_lift * 100, 2),
                "cuped_ci95_pp": f"[{ (cuped_lift - 1.96*se_cuped)*100:+.2f}, {(cuped_lift + 1.96*se_cuped)*100:+.2f} ]",
                "p_value_cuped": round(float(p_cuped), 5),
            }
        )

    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(results_dir / "stage6_cuped_ab_readout.csv", index=False)
    print("\n=== Stage 6 Locked Holdout CUPED A/B Readout ===")
    print(ab_df.to_string(index=False))

    # Build 10-point Pareto frontier sweeping LLM routing rate from 0% to 100%
    pareto_rows = []
    # Sort queries by confidence uncertainty (lowest margin & overlap first)
    uncertainty = (
        -hold_cand["ce_margin_1_5"].to_numpy()
        - 5.0 * hold_cand["jaccard_at_10"].to_numpy()
    )
    rank_order = np.argsort(-uncertainty)

    for pct in [0, 10, 20, 25, 30, 40, 50, 70, 85, 100]:
        k_routed = int(round((pct / 100.0) * n_q))
        active_set = set(rank_order[:k_routed].tolist())
        sweep_top10 = [
            gated_top10[i] if i in active_set else ce_top10[i] for i in range(n_q)
        ]
        sweep_lats = np.array(
            [
                (
                    (
                        28.0
                        + (
                            hold_cand.at[i, "llm_latency_ms"]
                            if hold_cand.at[i, "llm_called"]
                            else mean_llm_lat
                        )
                    )
                    if i in active_set
                    else 28.0
                )
                for i in range(n_q)
            ],
            dtype=np.float64,
        )
        _, probs = simulate_arm_outcomes(
            sweep_top10, sweep_lats, arm_seed_offset=500 + pct
        )
        pareto_rows.append(
            {
                "llm_routing_pct": pct,
                "mean_latency_ms": round(float(np.mean(sweep_lats)), 1),
                "p95_latency_ms": round(float(np.percentile(sweep_lats, 95)), 1),
                "expected_net_conv_%": round(float(np.mean(probs)) * 100, 3),
                "net_lift_vs_bm25_pp": round((float(np.mean(probs)) - p0) * 100, 3),
            }
        )

    pareto_df = pd.DataFrame(pareto_rows)
    pareto_df.to_csv(results_dir / "stage6_pareto_frontier.csv", index=False)
    print("\n=== Routing Threshold Pareto Frontier (Net Conversion vs. Latency) ===")
    print(pareto_df.to_string(index=False))


if __name__ == "__main__":
    run_stage6_cuped_ab()
