# src/retrieval/hybrid_rerank.py
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sentence_transformers import CrossEncoder
from src.evaluation.ir_metrics import evaluate_rankings
from src.retrieval.dense import DenseFaissRetriever
from src.retrieval.lexical import SparseBM25Retriever


def reciprocal_rank_fusion(
    bm25_hits: list[tuple[str, float]],
    dense_hits: list[tuple[str, float]],
    rrf_k: int = 60,
    top_n: int = 30,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for rank, (pid, _) in enumerate(bm25_hits, start=1):
        scores[pid] = scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)
    for rank, (pid, _) in enumerate(dense_hits, start=1):
        scores[pid] = scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]


def run_stage3_baseline(config_path: str = "configs/experiment_config.yaml") -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    bm25_k = int(cfg["retrieval"]["bm25_top_k"])
    dense_k = int(cfg["retrieval"]["dense_top_k"])
    rrf_k = int(cfg["retrieval"]["rrf_k"])
    rerank_k = int(cfg["retrieval"]["rerank_top_k"])
    ce_model_name = cfg["retrieval"]["cross_encoder_model"]
    ce_device = cfg["retrieval"]["cross_encoder_device"]

    results_dir = Path("artifacts/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    catalog = pd.read_parquet(
        "data/processed/catalog.parquet", columns=["product_id", "search_text"]
    )
    pid_to_text = dict(zip(catalog["product_id"], catalog["search_text"].str[:512]))

    queries_df = pd.read_parquet("data/processed/queries_split.parquet")
    judgments_df = pd.read_parquet("data/processed/judgments_split.parquet")
    q_vecs = np.load("artifacts/indexes/query_embeddings.npy")
    q_meta = pd.read_parquet("artifacts/indexes/query_emb_meta.parquet")
    qid_to_vec_idx = dict(zip(q_meta["query_id"], range(len(q_meta))))

    bm25 = SparseBM25Retriever.load()
    dense = DenseFaissRetriever.load()
    print(f"Loading CrossEncoder '{ce_model_name}' on {ce_device}...")
    cross_encoder = CrossEncoder(ce_model_name, device=ce_device, max_length=256)

    summary_rows = []

    for split_name in ["calibration", "validation"]:
        print(
            f"\n==================== Evaluating Split: {split_name.upper()} ===================="
        )
        split_q = queries_df[queries_df["split"] == split_name].reset_index(drop=True)
        split_j = judgments_df[judgments_df["split"] == split_name]
        q_texts = split_q["query"].tolist()
        q_ids = split_q["query_id"].tolist()

        bm25_results = bm25.search_batch(q_texts, top_k=bm25_k)
        split_vecs = q_vecs[[qid_to_vec_idx[qid] for qid in q_ids]]
        dense_results = dense.search_batch(split_vecs, top_k=dense_k)

        # Fuse via RRF and prepare cross-encoder pairs
        rrf_pools: list[list[tuple[str, float]]] = []
        ce_pairs: list[tuple[str, str]] = []
        candidate_records = []

        for qid, qtext, b_hits, d_hits in zip(
            q_ids, q_texts, bm25_results, dense_results
        ):
            fused = reciprocal_rank_fusion(b_hits, d_hits, rrf_k=rrf_k, top_n=rerank_k)
            rrf_pools.append(fused)

            b_top10 = {p for p, _ in b_hits[:10]}
            d_top10 = {p for p, _ in d_hits[:10]}
            union_len = len(b_top10 | d_top10)
            jaccard10 = len(b_top10 & d_top10) / union_len if union_len > 0 else 0.0

            for pid, _ in fused:
                ce_pairs.append((qtext, pid_to_text[pid]))

            candidate_records.append(
                {
                    "query_id": qid,
                    "query": qtext,
                    "bm25_pids": [p for p, _ in b_hits],
                    "bm25_scores": [s for _, s in b_hits],
                    "dense_pids": [p for p, _ in d_hits],
                    "dense_scores": [s for _, s in d_hits],
                    "rrf_pids": [p for p, _ in fused],
                    "rrf_scores": [s for _, s in fused],
                    "jaccard_at_10": jaccard10,
                }
            )

        print(
            f"Scoring {len(ce_pairs):,} candidate pairs with CrossEncoder on {ce_device}..."
        )
        ce_scores_flat = cross_encoder.predict(
            ce_pairs, batch_size=256, show_progress_bar=True
        )
        ce_scores_matrix = np.asarray(ce_scores_flat, dtype=np.float32).reshape(
            len(q_ids), rerank_k
        )

        bm25_preds = {
            qid: [p for p, _ in hits[:50]] for qid, hits in zip(q_ids, bm25_results)
        }
        dense_preds = {
            qid: [p for p, _ in hits[:50]] for qid, hits in zip(q_ids, dense_results)
        }
        hybrid_preds: dict[str, list[str]] = {}

        for idx, rec in enumerate(candidate_records):
            scores = ce_scores_matrix[idx]
            order = np.argsort(scores)[::-1]
            sorted_pids = [rec["rrf_pids"][i] for i in order]
            sorted_scores = [float(scores[i]) for i in order]

            rec["ce_ranked_pids"] = sorted_pids
            rec["ce_ranked_scores"] = sorted_scores
            rec["ce_top1_score"] = sorted_scores[0]
            rec["ce_margin_1_5"] = (
                sorted_scores[0] - sorted_scores[min(4, len(sorted_scores) - 1)]
            )
            hybrid_preds[rec["query_id"]] = sorted_pids

        # Evaluate all three Stage 3 retrieval systems
        for system_name, preds in [
            ("1_BM25_Only", bm25_preds),
            ("2_FAISS_Dense_Only", dense_preds),
            ("3_Hybrid_RRF_CrossEncoder", hybrid_preds),
        ]:
            m_df = evaluate_rankings(preds, split_j)
            summary_rows.append(
                {
                    "split": split_name,
                    "system": system_name,
                    "nDCG@10": round(m_df["ndcg@10"].mean(), 4),
                    "MRR@10": round(m_df["mrr@10"].mean(), 4),
                    "Recall@50": round(m_df["recall@50"].mean(), 4),
                    "ZeroExact@10_%": round(m_df["zero_exact@10"].mean() * 100, 2),
                }
            )

        cand_df = pd.DataFrame(candidate_records)
        cand_df.to_parquet(
            results_dir / f"stage3_candidates_{split_name}.parquet", index=False
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(results_dir / "stage3_baseline_metrics.csv", index=False)
    print("\n=== Stage 3 Baseline Benchmark Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    run_stage3_baseline()
