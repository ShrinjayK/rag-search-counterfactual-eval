# src/retrieval/router.py
import re
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sentence_transformers import CrossEncoder
from tqdm import tqdm
from src.evaluation.ir_metrics import evaluate_rankings
from src.llm.ollama_client import CachedOllamaRewriter, QueryRewrite
from src.retrieval.dense import DenseFaissRetriever, embed_texts_ollama
from src.retrieval.lexical import SparseBM25Retriever

PURE_SKU_RE = re.compile(r"^[a-zA-Z0-9\-./]{2,18}$")


def should_route_to_llm(
    query: str,
    jaccard_at_10: float,
    ce_margin_1_5: float,
    jaccard_thresh: float = 0.12,
    margin_thresh: float = 1.80,
) -> bool:
    """Route ambiguous/low-agreement queries to LLM while bypassing single-token exact SKUs."""
    tokens = query.strip().split()
    if len(tokens) == 1 and PURE_SKU_RE.match(tokens[0]):
        return False
    return (jaccard_at_10 < jaccard_thresh) and (ce_margin_1_5 < margin_thresh)


def multi_source_rrf(
    ranked_lists: list[list[tuple[str, float]]],
    weights: list[float],
    rrf_k: int = 60,
    top_n: int = 50,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for hits, w in zip(ranked_lists, weights):
        for rank, (pid, _) in enumerate(hits, start=1):
            scores[pid] = scores.get(pid, 0.0) + w / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]


def compute_negation_penalty(
    doc_text: str,
    excluded_terms: list[str],
    penalty_per_term: float = 2.50,
) -> float:
    if not excluded_terms:
        return 0.0
    doc_lower = doc_text.lower()
    total_penalty = 0.0
    for term in excluded_terms:
        t = term.strip().lower()
        if len(t) < 2:
            continue
        # Penalize if the unwanted feature appears positively (not preceded by 'no ' or 'without ')
        for match in re.finditer(rf"\b{re.escape(t)}\b", doc_lower):
            prefix = doc_lower[max(0, match.start() - 12) : match.start()]
            if (
                "without " not in prefix
                and "no " not in prefix
                and "non-" not in prefix
            ):
                total_penalty += penalty_per_term
                break
    return total_penalty


def run_stage4_gated_rag(config_path: str = "configs/experiment_config.yaml") -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    bm25_k = int(cfg["retrieval"]["bm25_top_k"])
    dense_k = int(cfg["retrieval"]["dense_top_k"])
    rrf_k = int(cfg["retrieval"]["rrf_k"])
    rerank_k = int(cfg["retrieval"]["rerank_top_k"])
    emb_model = cfg["retrieval"]["embedding_model"]
    ce_model_name = cfg["retrieval"]["cross_encoder_model"]
    ce_device = cfg["retrieval"]["cross_encoder_device"]

    llm_cfg = cfg["llm_router"]
    jaccard_thresh = float(llm_cfg["jaccard_overlap_threshold"])
    margin_thresh = float(llm_cfg["rerank_margin_threshold"])
    neg_penalty = float(llm_cfg["excluded_term_penalty"])

    results_dir = Path("artifacts/results")
    catalog = pd.read_parquet(
        "data/processed/catalog.parquet", columns=["product_id", "search_text"]
    )
    pid_to_text = dict(zip(catalog["product_id"], catalog["search_text"].str[:512]))
    judgments_df = pd.read_parquet("data/processed/judgments_split.parquet")

    bm25 = SparseBM25Retriever.load()
    dense = DenseFaissRetriever.load()
    cross_encoder = CrossEncoder(ce_model_name, device=ce_device, max_length=256)
    rewriter = CachedOllamaRewriter(
        db_path=llm_cfg["cache_db_path"],
        base_url=llm_cfg["ollama_base_url"],
        model=llm_cfg["model_name"],
        prompt_version=llm_cfg["prompt_version"],
        temperature=float(llm_cfg["temperature"]),
        max_tokens=int(llm_cfg["max_tokens"]),
        think=bool(llm_cfg.get("think", False)),
    )

    summary_rows = []

    for split_name in ["calibration", "validation"]:
        print(
            f"\n==================== Stage 4 Gated RAG: {split_name.upper()} ===================="
        )
        cand_df = pd.read_parquet(
            results_dir / f"stage3_candidates_{split_name}.parquet"
        )
        split_j = judgments_df[judgments_df["split"] == split_name]

        route_flags = [
            should_route_to_llm(q, j10, m15, jaccard_thresh, margin_thresh)
            for q, j10, m15 in zip(
                cand_df["query"], cand_df["jaccard_at_10"], cand_df["ce_margin_1_5"]
            )
        ]
        cand_df["llm_called"] = route_flags
        n_routed = sum(route_flags)
        print(
            f"Confidence gate routed {n_routed:,} / {len(cand_df):,} queries ({n_routed / len(cand_df) * 100:.1f}%) to {llm_cfg['model_name']}"
        )

        routed_indices = [i for i, flag in enumerate(route_flags) if flag]
        rewrites: dict[int, QueryRewrite] = {}
        latencies = np.zeros(len(cand_df), dtype=np.float32)
        prompt_toks = np.zeros(len(cand_df), dtype=np.int32)
        comp_toks = np.zeros(len(cand_df), dtype=np.int32)

        for idx in tqdm(routed_indices, desc=f"Ollama Rewrites ({split_name})"):
            qtext = cand_df.at[idx, "query"]
            rw, lat_ms, p_tok, c_tok, _ = rewriter.rewrite(qtext)
            rewrites[idx] = rw
            latencies[idx] = lat_ms
            prompt_toks[idx] = p_tok
            comp_toks[idx] = c_tok
        rewriter.flush()

        # Batch-run expanded lexical and semantic searches for routed queries
        lex_queries = []
        sem_queries_flat = []
        sem_slices: list[tuple[int, int]] = []

        for idx in routed_indices:
            rw = rewrites[idx]
            orig_q = cand_df.at[idx, "query"]
            lex_q = (
                " ".join([rw.core_product] + rw.must_have_attributes).strip() or orig_q
            )
            lex_queries.append(lex_q)

            exps = [s.strip() for s in rw.semantic_expansions if s.strip()][:2] or [
                orig_q
            ]
            start_pos = len(sem_queries_flat)
            sem_queries_flat.extend(exps)
            sem_slices.append((start_pos, len(sem_queries_flat)))

        rw_bm25_hits = bm25.search_batch(lex_queries, top_k=bm25_k)
        sem_vecs = embed_texts_ollama(
            sem_queries_flat,
            base_url=llm_cfg["ollama_base_url"],
            model_name=emb_model,
            batch_size=256,
            desc=f"Embedding Expansions ({split_name})",
        )
        rw_dense_hits_flat = dense.search_batch(sem_vecs, top_k=dense_k)

        # Build updated top-50 candidate pools and prepare cross-encoder reranking for routed queries
        ce_pairs: list[tuple[str, str]] = []
        routed_pools: dict[int, list[str]] = {}

        for pos, idx in enumerate(routed_indices):
            orig_bm25 = list(
                zip(cand_df.at[idx, "bm25_pids"], cand_df.at[idx, "bm25_scores"])
            )
            orig_dense = list(
                zip(cand_df.at[idx, "dense_pids"], cand_df.at[idx, "dense_scores"])
            )
            new_bm25 = rw_bm25_hits[pos]

            s0, s1 = sem_slices[pos]
            merged_lists = [orig_bm25, orig_dense, new_bm25] + rw_dense_hits_flat[s0:s1]
            merged_weights = [1.0, 1.0, 0.85] + [0.75] * (s1 - s0)

            fused_50 = multi_source_rrf(
                merged_lists, merged_weights, rrf_k=rrf_k, top_n=50
            )
            pool_pids = [p for p, _ in fused_50]
            routed_pools[idx] = pool_pids

            qtext = cand_df.at[idx, "query"]
            for pid in pool_pids[:rerank_k]:
                ce_pairs.append((qtext, pid_to_text[pid]))

        print(f"Reranking {len(ce_pairs):,} expanded candidate pairs on {ce_device}...")
        ce_scores_flat = cross_encoder.predict(
            ce_pairs, batch_size=256, show_progress_bar=True
        )
        ce_scores_matrix = np.asarray(ce_scores_flat, dtype=np.float32).reshape(
            len(routed_indices), rerank_k
        )

        # Assemble final top-50 rankings for Hybrid-CE (full 50) and Gated Hybrid-RAG (full 50)
        hybrid_ce_50_preds: dict[str, list[str]] = {}
        gated_rag_50_preds: dict[str, list[str]] = {}
        gated_top50_col: list[list[str]] = []
        gated_scores30_col: list[list[float]] = []
        excluded_terms_col: list[list[str]] = []

        routed_pos_lookup = {idx: pos for pos, idx in enumerate(routed_indices)}

        for idx in range(len(cand_df)):
            qid = cand_df.at[idx, "query_id"]
            # Full 50 list for Stage 3 Hybrid-CE (top-30 reranked + RRF ranks 31..50)
            base_top30 = list(cand_df.at[idx, "ce_ranked_pids"])
            base_scores30 = [float(s) for s in cand_df.at[idx, "ce_ranked_scores"]]
            extra_rrf = [
                p
                for p in (
                    list(cand_df.at[idx, "bm25_pids"])
                    + list(cand_df.at[idx, "dense_pids"])
                )
                if p not in set(base_top30)
            ][:20]
            base_50 = (base_top30 + extra_rrf)[:50]
            hybrid_ce_50_preds[qid] = base_50

            if idx not in routed_pos_lookup:
                gated_rag_50_preds[qid] = base_50
                gated_top50_col.append(base_50)
                gated_scores30_col.append(base_scores30)
                excluded_terms_col.append([])
            else:
                pos = routed_pos_lookup[idx]
                rw = rewrites[idx]
                pool_50 = routed_pools[idx]
                raw_scores = ce_scores_matrix[pos]

                # Apply negation penalty to candidates violating excluded_terms
                adj_scores = np.array(
                    [
                        float(sc)
                        - compute_negation_penalty(
                            pid_to_text[pid], rw.excluded_terms, neg_penalty
                        )
                        for pid, sc in zip(pool_50[:rerank_k], raw_scores)
                    ],
                    dtype=np.float32,
                )
                order = np.argsort(adj_scores)[::-1]
                reranked_30 = [pool_50[i] for i in order]
                reranked_scores_30 = [float(adj_scores[i]) for i in order]
                final_50 = reranked_30 + pool_50[rerank_k:50]

                gated_rag_50_preds[qid] = final_50
                gated_top50_col.append(final_50)
                gated_scores30_col.append(reranked_scores_30)
                excluded_terms_col.append(rw.excluded_terms)

        cand_df["hybrid_ce_top50"] = [
            hybrid_ce_50_preds[q] for q in cand_df["query_id"]
        ]
        cand_df["gated_rag_top50"] = gated_top50_col
        cand_df["gated_rag_scores30"] = gated_scores30_col
        cand_df["excluded_terms"] = excluded_terms_col
        cand_df["llm_latency_ms"] = latencies
        cand_df["prompt_tokens"] = prompt_toks
        cand_df["completion_tokens"] = comp_toks

        cand_df.to_parquet(
            results_dir / f"stage4_candidates_{split_name}.parquet", index=False
        )

        bm25_preds = {
            q: list(p)[:50] for q, p in zip(cand_df["query_id"], cand_df["bm25_pids"])
        }
        dense_preds = {
            q: list(p)[:50] for q, p in zip(cand_df["query_id"], cand_df["dense_pids"])
        }

        for system_name, preds in [
            ("1_BM25_Only", bm25_preds),
            ("2_FAISS_Dense_Only", dense_preds),
            ("3_Hybrid_RRF_CrossEncoder", hybrid_ce_50_preds),
            ("4_Confidence_Gated_Hybrid_RAG", gated_rag_50_preds),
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

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(results_dir / "stage4_rag_metrics.csv", index=False)
    print("\n=== Stage 4 Retrieval & Gated RAG Benchmark Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    run_stage4_gated_rag()
