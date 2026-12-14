# src/causal/click_simulator.py
from pathlib import Path
import numpy as np
import pandas as pd
import yaml


def softmax_with_exploration(
    scores: np.ndarray, temperature: float, eps_floor: float = 0.03
) -> np.ndarray:
    scaled = (scores - np.max(scores)) / max(temperature, 1e-4)
    exp_s = np.exp(np.clip(scaled, -30.0, 30.0))
    probs = exp_s / np.sum(exp_s)
    n = len(probs)
    return (1.0 - eps_floor) * probs + (eps_floor / n)


def estimate_top_k_inclusion_probs(
    probs: np.ndarray,
    k: int = 5,
    n_mc: int = 250,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Estimate marginal probability that each candidate appears in a top-k Plackett-Luce slate."""
    if rng is None:
        rng = np.random.default_rng(42)
    n = len(probs)
    k_eff = min(k, n)
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    gumbel = rng.gumbel(size=(n_mc, n))
    perturbed = log_p[None, :] + gumbel
    top_idx = np.argpartition(-perturbed, kth=k_eff - 1, axis=1)[:, :k_eff]
    counts = np.bincount(top_idx.ravel(), minlength=n)
    return np.clip(counts / float(n_mc), 1e-4, 1.0)


def simulate_logged_bandit_data(
    config_path: str = "configs/experiment_config.yaml",
) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["random_seed"])
    tau_0 = float(cfg["causal_ope"]["logging_temperature"])
    tau_e = float(cfg["causal_ope"]["target_temperature"])
    click_prob_map = {
        k: float(v) for k, v in cfg["causal_ope"]["esci_click_probs"].items()
    }
    unjudged_click_prob = 0.005
    slate_k = 5
    exam_weights = np.array(
        [1.0 / np.log2(pos + 2) for pos in range(slate_k)], dtype=np.float64
    )

    results_dir = Path("artifacts/results")
    judgments_df = pd.read_parquet("data/processed/judgments_split.parquet")

    # Build fast lookup for true click probability mu(q, d)
    label_lookup: dict[tuple[str, str], str] = dict(
        zip(
            zip(judgments_df["query_id"], judgments_df["product_id"]),
            judgments_df["esci_label"],
        )
    )

    for split_name in ["calibration", "validation"]:
        print(
            f"Simulating PBM click logs & policy propensities for {split_name.upper()}..."
        )
        rng = np.random.default_rng(seed + (0 if split_name == "calibration" else 101))
        cand_df = pd.read_parquet(
            results_dir / f"stage4_candidates_{split_name}.parquet"
        )

        log_rows = []
        for row in cand_df.itertuples(index=False):
            qid = row.query_id
            bm25_pids = list(row.bm25_pids)[:25]
            bm25_scores = list(row.bm25_scores)[:25]
            ce_pids = list(row.hybrid_ce_top50)[:25]
            rag_pids = list(row.gated_rag_top50)[:25]

            # Unified candidate action space A(q) (up to 35 items)
            action_pool = list(dict.fromkeys(bm25_pids + ce_pids + rag_pids))[:35]
            n_act = len(action_pool)

            bm25_map = dict(zip(bm25_pids, bm25_scores))
            max_b = max(bm25_scores) if bm25_scores and max(bm25_scores) > 0 else 1.0
            s_bm25 = np.array(
                [bm25_map.get(p, 0.0) / max_b for p in action_pool], dtype=np.float64
            )

            ce_rank_map = {p: (25.0 - r) / 25.0 for r, p in enumerate(ce_pids)}
            s_ce = np.array(
                [ce_rank_map.get(p, 0.0) for p in action_pool], dtype=np.float64
            )

            rag_rank_map = {p: (25.0 - r) / 25.0 for r, p in enumerate(rag_pids)}
            s_rag = np.array(
                [rag_rank_map.get(p, 0.0) for p in action_pool], dtype=np.float64
            )

            # Action selection distributions
            p0_single = softmax_with_exploration(
                s_bm25, temperature=tau_0, eps_floor=0.04
            )
            pi_bm25_single = softmax_with_exploration(
                s_bm25, temperature=tau_e, eps_floor=0.005
            )
            pi_ce_single = softmax_with_exploration(
                s_ce, temperature=tau_e, eps_floor=0.005
            )
            pi_rag_single = softmax_with_exploration(
                s_rag, temperature=tau_e, eps_floor=0.005
            )

            # Top-5 slate inclusion probabilities
            inc_p0 = estimate_top_k_inclusion_probs(
                p0_single, k=slate_k, n_mc=200, rng=rng
            )
            inc_bm25 = estimate_top_k_inclusion_probs(
                pi_bm25_single, k=slate_k, n_mc=200, rng=rng
            )
            inc_ce = estimate_top_k_inclusion_probs(
                pi_ce_single, k=slate_k, n_mc=200, rng=rng
            )
            inc_rag = estimate_top_k_inclusion_probs(
                pi_rag_single, k=slate_k, n_mc=200, rng=rng
            )

            # Sample 1 logged top-5 slate under pi_0 without replacement
            k_eff = min(slate_k, n_act)
            logged_idx = rng.choice(n_act, size=k_eff, replace=False, p=p0_single)

            for pos, act_idx in enumerate(logged_idx):
                pid = action_pool[act_idx]
                esci = label_lookup.get((qid, pid), "U")
                true_rel_prob = click_prob_map.get(esci, unjudged_click_prob)
                v_k = float(exam_weights[pos])
                obs_click = int(rng.random() < (v_k * true_rel_prob))
                debiased_reward = float(obs_click) / v_k

                log_rows.append(
                    {
                        "query_id": qid,
                        "product_id": pid,
                        "slot_rank": pos + 1,
                        "exam_prob": v_k,
                        "esci_label": esci,
                        "true_click_prob": true_rel_prob,
                        "observed_click": obs_click,
                        "debiased_reward": debiased_reward,
                        "p0_propensity": float(inc_p0[act_idx]),
                        "pi_bm25_prop": float(inc_bm25[act_idx]),
                        "pi_ce_prop": float(inc_ce[act_idx]),
                        "pi_rag_prop": float(inc_rag[act_idx]),
                        "bm25_norm_score": float(s_bm25[act_idx]),
                        "ce_rank_score": float(s_ce[act_idx]),
                        "rag_rank_score": float(s_rag[act_idx]),
                        "llm_called": int(row.llm_called),
                    }
                )

        logs_df = pd.DataFrame(log_rows)
        out_path = results_dir / f"logged_impressions_{split_name}.parquet"
        logs_df.to_parquet(out_path, index=False)
        print(
            f"  Saved {out_path} ({len(logs_df):,} slot impressions | "
            f"Raw CTR: {logs_df['observed_click'].mean()*100:.2f}%)"
        )


if __name__ == "__main__":
    simulate_logged_bandit_data()
