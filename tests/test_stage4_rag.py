# tests/test_stage4_rag.py
import sqlite3
from pathlib import Path
import pandas as pd


def verify_stage4_artifacts() -> None:
    res_dir = Path("artifacts/results")
    db_path = Path("data/cache/llm_rewrites.sqlite")

    assert db_path.is_file(), "Missing SQLite LLM cache!"
    for fname in [
        "stage4_rag_metrics.csv",
        "stage4_candidates_calibration.parquet",
        "stage4_candidates_validation.parquet",
    ]:
        assert (res_dir / fname).is_file(), f"Missing Stage 4 artifact: {fname}"

    conn = sqlite3.connect(db_path)
    n_cached = conn.execute("SELECT COUNT(*) FROM rewrite_cache").fetchone()[0]
    avg_lat = conn.execute("SELECT AVG(latency_ms) FROM rewrite_cache").fetchone()[0]
    print(
        f"SQLite cached LLM rewrites : {n_cached:,} | Mean Ollama latency: {avg_lat:.1f} ms"
    )
    assert n_cached > 500, "Too few cached LLM rewrites found!"

    val_cand = pd.read_parquet(res_dir / "stage4_candidates_validation.parquet")
    route_rate = val_cand["llm_called"].mean() * 100
    print(f"Validation LLM routing rate: {route_rate:.1f}%")
    assert 5.0 <= route_rate <= 85.0, f"Unexpected routing rate: {route_rate:.1f}%"

    metrics = pd.read_csv(res_dir / "stage4_rag_metrics.csv")
    print("\n" + metrics.to_string(index=False))
    print("\nALL STAGE 4 RAG CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    verify_stage4_artifacts()
