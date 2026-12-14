# src/evaluation/slice_diagnostics.py
from pathlib import Path
import pandas as pd
from src.evaluation.ir_metrics import evaluate_rankings


def run_slice_diagnostics() -> None:
    results_dir = Path("artifacts/results")
    queries = pd.read_parquet("data/processed/queries_split.parquet")
    judgments = pd.read_parquet("data/processed/judgments_split.parquet")

    hold_q = queries[queries["split"] == "holdout"].copy()
    hold_j = judgments[judgments["split"] == "holdout"]
    hold_cand = pd.read_parquet(results_dir / "stage4_candidates_holdout.parquet")

    bm25_preds = {
        q: list(p)[:50] for q, p in zip(hold_cand["query_id"], hold_cand["bm25_pids"])
    }
    ce_preds = {
        q: list(p)[:50]
        for q, p in zip(hold_cand["query_id"], hold_cand["hybrid_ce_top50"])
    }
    rag_preds = {
        q: list(p)[:50]
        for q, p in zip(hold_cand["query_id"], hold_cand["gated_rag_top50"])
    }

    m_bm25 = evaluate_rankings(bm25_preds, hold_j).rename(
        columns={"ndcg@10": "ndcg_bm25", "zero_exact@10": "zero_bm25"}
    )
    m_ce = evaluate_rankings(ce_preds, hold_j).rename(
        columns={"ndcg@10": "ndcg_ce", "zero_exact@10": "zero_ce"}
    )
    m_rag = evaluate_rankings(rag_preds, hold_j).rename(
        columns={"ndcg@10": "ndcg_rag", "zero_exact@10": "zero_rag"}
    )

    merged = (
        hold_q.merge(m_bm25[["query_id", "ndcg_bm25", "zero_bm25"]], on="query_id")
        .merge(m_ce[["query_id", "ndcg_ce", "zero_ce"]], on="query_id")
        .merge(m_rag[["query_id", "ndcg_rag", "zero_rag"]], on="query_id")
        .merge(
            hold_cand[
                [
                    "query_id",
                    "llm_called",
                    "jaccard_at_10",
                    "ce_margin_1_5",
                    "excluded_terms",
                ]
            ],
            on="query_id",
        )
    )
    merged["delta_rag_vs_bm25"] = merged["ndcg_rag"] - merged["ndcg_bm25"]
    merged["delta_rag_vs_ce"] = merged["ndcg_rag"] - merged["ndcg_ce"]

    slices = [
        ("All Holdout Queries", merged),
        ("Length: Short (1-2 words)", merged[merged["length_bucket"] == "short"]),
        ("Length: Medium (3-5 words)", merged[merged["length_bucket"] == "medium"]),
        (
            "Length: Long-Tail (6+ words)",
            merged[merged["length_bucket"] == "long_tail"],
        ),
        ("Trap: Has Negation", merged[merged["has_negation"]]),
        ("Trap: Has Numeric Spec", merged[merged["has_numeric_spec"]]),
        ("Trap: Natural Use Case", merged[merged["has_use_case"]]),
        ("Cohort: LLM Routed Queries", merged[merged["llm_called"]]),
    ]

    slice_rows = []
    for label, sub in slices:
        slice_rows.append(
            {
                "slice": label,
                "n_queries": len(sub),
                "bm25_nDCG@10": round(sub["ndcg_bm25"].mean(), 4),
                "hybrid_ce_nDCG@10": round(sub["ndcg_ce"].mean(), 4),
                "gated_rag_nDCG@10": round(sub["ndcg_rag"].mean(), 4),
                "lift_vs_bm25_pp": round(sub["delta_rag_vs_bm25"].mean() * 100, 2),
                "lift_vs_ce_pp": round(sub["delta_rag_vs_ce"].mean() * 100, 2),
                "zero_exact_drop_pp": round(
                    (sub["zero_bm25"].mean() - sub["zero_rag"].mean()) * 100, 2
                ),
            }
        )

    slice_df = pd.DataFrame(slice_rows)
    slice_df.to_csv(results_dir / "stage7_slice_breakdown.csv", index=False)
    print("\n=== Stage 7 Stratified Slice Breakdown (Holdout) ===")
    print(slice_df.to_string(index=False))

    # Export top 25 wins and top 25 regressions where LLM was invoked
    routed_only = merged[merged["llm_called"]].copy()
    top_wins = routed_only.sort_values("delta_rag_vs_ce", ascending=False).head(25)
    top_wins["audit_type"] = "TOP_WIN"
    top_losses = routed_only.sort_values("delta_rag_vs_ce", ascending=True).head(25)
    top_losses["audit_type"] = "FAILURE_CASE"

    audit_df = pd.concat([top_wins, top_losses], ignore_index=True)[
        [
            "audit_type",
            "query_id",
            "query",
            "length_bucket",
            "has_negation",
            "has_numeric_spec",
            "excluded_terms",
            "ndcg_bm25",
            "ndcg_ce",
            "ndcg_rag",
            "delta_rag_vs_ce",
        ]
    ]
    audit_df.to_csv(results_dir / "stage7_error_audit.csv", index=False)
    print(
        f"\nSaved 50-query qualitative error audit to {results_dir / 'stage7_error_audit.csv'}"
    )


if __name__ == "__main__":
    run_slice_diagnostics()
