# tests/test_stage3_retrieval.py
from pathlib import Path
import pandas as pd


def verify_stage3_artifacts() -> None:
    idx_dir = Path("artifacts/indexes")
    res_dir = Path("artifacts/results")

    for p in [
        idx_dir / "bm25_index.pkl",
        idx_dir / "faiss_flat.index",
        idx_dir / "catalog_pids.npy",
        idx_dir / "query_embeddings.npy",
        res_dir / "stage3_baseline_metrics.csv",
        res_dir / "stage3_candidates_calibration.parquet",
        res_dir / "stage3_candidates_validation.parquet",
    ]:
        assert p.is_file(), f"Missing Stage 3 artifact: {p}"

    metrics = pd.read_csv(res_dir / "stage3_baseline_metrics.csv")
    print(metrics.to_string(index=False))

    val_m = metrics[metrics["split"] == "validation"].set_index("system")
    bm25_ndcg = val_m.loc["1_BM25_Only", "nDCG@10"]
    hybrid_ndcg = val_m.loc["3_Hybrid_RRF_CrossEncoder", "nDCG@10"]
    assert (
        hybrid_ndcg > bm25_ndcg
    ), f"Expected Hybrid-CE ({hybrid_ndcg}) > BM25 ({bm25_ndcg})"

    print("\nALL STAGE 3 RETRIEVAL CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    verify_stage3_artifacts()
