# src/causal/ope_estimators.py
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

FEATURE_COLS = [
    "bm25_norm_score",
    "ce_rank_score",
    "rag_rank_score",
    "word_count",
    "has_negation",
    "has_numeric_spec",
    "has_use_case",
    "title_overlap_ratio",
]


def attach_model_features(
    logs_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
) -> pd.DataFrame:
    q_meta = queries_df[
        [
            "query_id",
            "query",
            "word_count",
            "has_negation",
            "has_numeric_spec",
            "has_use_case",
        ]
    ]
    df = logs_df.merge(q_meta, on="query_id", how="left")
    title_map = dict(
        zip(catalog_df["product_id"], catalog_df["product_title"].str.lower())
    )

    overlaps = []
    for q, pid in zip(df["query"], df["product_id"]):
        q_toks = set(str(q).lower().split())
        t_toks = set(title_map.get(pid, "").split())
        overlaps.append(len(q_toks & t_toks) / max(len(q_toks), 1))
    df["title_overlap_ratio"] = np.asarray(overlaps, dtype=np.float32)

    for col in ["has_negation", "has_numeric_spec", "has_use_case"]:
        df[col] = df[col].astype(np.float32)
    return df


def compute_ope_point_estimates(
    rewards: np.ndarray,
    r_hat: np.ndarray,
    p0: np.ndarray,
    pi_e: np.ndarray,
    clip_max: float = 15.0,
) -> dict[str, float]:
    w_raw = pi_e / np.clip(p0, 1e-4, 1.0)
    w_clip = np.minimum(w_raw, clip_max)

    ips = float(np.mean(w_clip * rewards))
    snips = float(np.sum(w_clip * rewards) / max(np.sum(w_clip), 1e-8))
    # Doubly Robust estimator combining direct reward model r_hat with importance-weighted residual
    dr = float(
        np.mean(
            (pi_e / np.clip(p0, 1e-4, 1.0)) * 0.0
            + r_hat * (pi_e / np.mean(pi_e))
            + w_clip * (rewards - r_hat)
        )
    )
    # Standard self-normalized DR form over logged slates
    dm_term = float(np.sum(pi_e * r_hat) / max(np.sum(pi_e), 1e-8))
    residual_term = float(
        np.sum(w_clip * (rewards - r_hat)) / max(np.sum(w_clip), 1e-8)
    )
    dr_sn = dm_term + residual_term

    return {
        "IPS": ips,
        "Clipped_SNIPS": snips,
        "Doubly_Robust": dr_sn,
    }


def query_bootstrap_ci(
    query_ids: np.ndarray,
    rewards: np.ndarray,
    r_hat: np.ndarray,
    p0: np.ndarray,
    pi_e: np.ndarray,
    clip_max: float = 15.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float, float]]:
    """Query-clustered bootstrap for IPS, Clipped SNIPS, and Doubly Robust estimators."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "qid": query_ids,
            "r": rewards,
            "r_hat": r_hat,
            "w": np.minimum(pi_e / np.clip(p0, 1e-4, 1.0), clip_max),
            "pi_e": pi_e,
        }
    )
    # Pre-aggregate per query so 1,000 bootstrap iterations execute in < 0.2 seconds
    q_agg = df.groupby("qid", sort=False).agg(
        sum_wr=("w", lambda s: float(np.sum(s * df.loc[s.index, "r"]))),
        sum_w=("w", "sum"),
        sum_pi_rhat=("pi_e", lambda s: float(np.sum(s * df.loc[s.index, "r_hat"]))),
        sum_pi=("pi_e", "sum"),
        sum_w_res=(
            "w",
            lambda s: float(
                np.sum(s * (df.loc[s.index, "r"] - df.loc[s.index, "r_hat"]))
            ),
        ),
        n_slots=("r", "count"),
    )

    arr_wr = q_agg["sum_wr"].to_numpy()
    arr_w = q_agg["sum_w"].to_numpy()
    arr_pi_rhat = q_agg["sum_pi_rhat"].to_numpy()
    arr_pi = q_agg["sum_pi"].to_numpy()
    arr_w_res = q_agg["sum_w_res"].to_numpy()
    arr_n = q_agg["n_slots"].to_numpy()
    n_q = len(q_agg)

    ips_b = np.empty(n_boot, dtype=np.float64)
    snips_b = np.empty(n_boot, dtype=np.float64)
    dr_b = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n_q, size=n_q)
        tot_w = np.sum(arr_w[idx])
        ips_b[b] = np.sum(arr_wr[idx]) / np.sum(arr_n[idx])
        snips_b[b] = np.sum(arr_wr[idx]) / tot_w
        dr_b[b] = (np.sum(arr_pi_rhat[idx]) / np.sum(arr_pi[idx])) + (
            np.sum(arr_w_res[idx]) / tot_w
        )

    out = {}
    for name, samples in [
        ("IPS", ips_b),
        ("Clipped_SNIPS", snips_b),
        ("Doubly_Robust", dr_b),
    ]:
        lo, hi = np.percentile(samples, [2.5, 97.5])
        out[name] = (float(np.mean(samples)), float(lo), float(hi))
    return out


def run_stage5_ope(config_path: str = "configs/experiment_config.yaml") -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["random_seed"])
    clip_max = float(cfg["causal_ope"]["ips_clip_max"])
    n_boot = int(cfg["causal_ope"]["bootstrap_iterations"])

    results_dir = Path("artifacts/results")
    queries_df = pd.read_parquet("data/processed/queries_split.parquet")
    catalog_df = pd.read_parquet(
        "data/processed/catalog.parquet", columns=["product_id", "product_title"]
    )

    cal_logs = attach_model_features(
        pd.read_parquet(results_dir / "logged_impressions_calibration.parquet"),
        queries_df,
        catalog_df,
    )
    val_logs = attach_model_features(
        pd.read_parquet(results_dir / "logged_impressions_validation.parquet"),
        queries_df,
        catalog_df,
    )

    print(
        "Training LightGBM direct reward model r_hat(x, a) on calibration logged impressions..."
    )
    gbm = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        random_state=seed,
        verbose=-1,
    )
    gbm.fit(cal_logs[FEATURE_COLS], cal_logs["debiased_reward"])
    val_logs["r_hat"] = np.clip(gbm.predict(val_logs[FEATURE_COLS]), 0.0, 1.0)

    # Naive observed CTR under logging policy
    naive_ctr = float(val_logs["observed_click"].mean())
    oracle_p0_rel = float(val_logs["true_click_prob"].mean())

    summary_rows = []
    policies = [
        ("1_BM25_Baseline_Policy", "pi_bm25_prop"),
        ("2_Hybrid_RRF_CrossEncoder", "pi_ce_prop"),
        ("3_Confidence_Gated_Hybrid_RAG", "pi_rag_prop"),
    ]

    for policy_name, prop_col in policies:
        boot_stats = query_bootstrap_ci(
            query_ids=val_logs["query_id"].to_numpy(),
            rewards=val_logs["debiased_reward"].to_numpy(),
            r_hat=val_logs["r_hat"].to_numpy(),
            p0=val_logs["p0_propensity"].to_numpy(),
            pi_e=val_logs[prop_col].to_numpy(),
            clip_max=clip_max,
            n_boot=n_boot,
            seed=seed,
        )
        for est_name, (mean_val, ci_lo, ci_hi) in boot_stats.items():
            summary_rows.append(
                {
                    "policy": policy_name,
                    "estimator": est_name,
                    "estimated_debiased_ctr": round(mean_val, 4),
                    "ci_95_low": round(ci_lo, 4),
                    "ci_95_high": round(ci_hi, 4),
                    "ci_width": round(ci_hi - ci_lo, 4),
                    "naive_logged_ctr": round(naive_ctr, 4),
                    "oracle_logging_rel": round(oracle_p0_rel, 4),
                }
            )

    ope_df = pd.DataFrame(summary_rows)
    ope_df.to_csv(results_dir / "stage5_ope_results.csv", index=False)
    print("\n=== Stage 5 Counterfactual Off-Policy Evaluation (Validation Split) ===")
    print(ope_df.to_string(index=False))


if __name__ == "__main__":
    run_stage5_ope()
