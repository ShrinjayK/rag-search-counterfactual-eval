# src/evaluation/ir_metrics.py
import math
import numpy as np
import pandas as pd


def ndcg_at_k(ranked_pids: list[str], rel_map: dict[str, float], k: int = 10) -> float:
    if not rel_map:
        return 0.0
    dcg = 0.0
    for idx, pid in enumerate(ranked_pids[:k]):
        gain = rel_map.get(pid, 0.0)
        if gain > 0.0:
            dcg += gain / math.log2(idx + 2)

    ideal_gains = sorted(rel_map.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(idx + 2) for idx, g in enumerate(ideal_gains) if g > 0.0)
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def mrr_exact_at_k(ranked_pids: list[str], exact_pids: set[str], k: int = 10) -> float:
    for idx, pid in enumerate(ranked_pids[:k]):
        if pid in exact_pids:
            return 1.0 / (idx + 1)
    return 0.0


def recall_exact_at_k(
    ranked_pids: list[str], exact_pids: set[str], k: int = 50
) -> float:
    if not exact_pids:
        return 0.0
    hits = len(set(ranked_pids[:k]) & exact_pids)
    return float(hits / len(exact_pids))


def zero_exact_at_k(ranked_pids: list[str], exact_pids: set[str], k: int = 10) -> float:
    return 1.0 if len(set(ranked_pids[:k]) & exact_pids) == 0 else 0.0


def evaluate_rankings(
    predictions: dict[str, list[str]],
    judgments_df: pd.DataFrame,
    k_main: int = 10,
    k_recall: int = 50,
) -> pd.DataFrame:
    """Evaluate per-query nDCG@10, MRR@10, Recall@50, and Zero-Exact@10."""
    rel_lookup: dict[str, dict[str, float]] = {}
    exact_lookup: dict[str, set[str]] = {}

    for qid, grp in judgments_df.groupby("query_id", sort=False):
        rel_lookup[qid] = dict(zip(grp["product_id"], grp["gain"]))
        exact_lookup[qid] = set(grp.loc[grp["esci_label"] == "E", "product_id"])

    rows = []
    for qid, ranked_pids in predictions.items():
        rel_map = rel_lookup.get(qid, {})
        exact_pids = exact_lookup.get(qid, set())
        rows.append(
            {
                "query_id": qid,
                "ndcg@10": ndcg_at_k(ranked_pids, rel_map, k=k_main),
                "mrr@10": mrr_exact_at_k(ranked_pids, exact_pids, k=k_main),
                "recall@50": recall_exact_at_k(ranked_pids, exact_pids, k=k_recall),
                "zero_exact@10": zero_exact_at_k(ranked_pids, exact_pids, k=k_main),
            }
        )
    return pd.DataFrame(rows)
