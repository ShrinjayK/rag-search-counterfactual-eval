# src/retrieval/dense.py
from pathlib import Path
import faiss
import numpy as np
import pandas as pd
import requests
import yaml
from tqdm import tqdm


def embed_texts_ollama(
    texts: list[str],
    base_url: str,
    model_name: str,
    batch_size: int = 128,
    desc: str = "Embedding",
) -> np.ndarray:
    all_vecs: list[np.ndarray] = []
    session = requests.Session()

    for start in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch = [t[:1000] if t else "empty" for t in texts[start : start + batch_size]]
        resp = session.post(
            f"{base_url}/api/embed",
            json={"model": model_name, "input": batch, "truncate": True},
            timeout=120,
        )
        resp.raise_for_status()
        arr = np.asarray(resp.json()["embeddings"], dtype=np.float32)
        faiss.normalize_L2(arr)
        all_vecs.append(arr)

    return np.vstack(all_vecs)


class DenseFaissRetriever:
    def __init__(self, index: faiss.Index, product_ids: np.ndarray) -> None:
        self.index = index
        self.product_ids = product_ids

    @classmethod
    def load(
        cls,
        index_path: str = "artifacts/indexes/faiss_flat.index",
        pid_path: str = "artifacts/indexes/catalog_pids.npy",
    ) -> "DenseFaissRetriever":
        index = faiss.read_index(index_path)
        product_ids = np.load(pid_path, allow_pickle=True)
        return cls(index=index, product_ids=product_ids)

    def search_batch(
        self,
        query_vecs: np.ndarray,
        top_k: int = 100,
        batch_size: int = 256,
    ) -> list[list[tuple[str, float]]]:
        q_norm = np.ascontiguousarray(query_vecs, dtype=np.float32)
        faiss.normalize_L2(q_norm)
        results: list[list[tuple[str, float]]] = []

        for start in tqdm(range(0, len(q_norm), batch_size), desc="FAISS Search"):
            end = min(start + batch_size, len(q_norm))
            scores, indices = self.index.search(q_norm[start:end], top_k)
            for row_scores, row_idx in zip(scores, indices):
                results.append(
                    [
                        (str(self.product_ids[idx]), float(sc))
                        for idx, sc in zip(row_idx, row_scores)
                        if idx >= 0
                    ]
                )
        return results


def build_and_save_dense_index(
    config_path: str = "configs/experiment_config.yaml",
) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_url = cfg["llm_router"]["ollama_base_url"]
    emb_model = cfg["retrieval"]["embedding_model"]
    batch_size = int(cfg["retrieval"]["embedding_batch_size"])

    idx_dir = Path("artifacts/indexes")
    shard_dir = idx_dir / "emb_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    catalog = pd.read_parquet(
        "data/processed/catalog.parquet", columns=["product_id", "search_text"]
    )
    texts = catalog["search_text"].tolist()
    n_total = len(texts)
    shard_size = 25_600  # 200 batches of 128 per disk checkpoint

    print(
        f"Embedding {n_total:,} catalog items with '{emb_model}' (checkpoint every {shard_size:,} items)..."
    )
    shard_paths: list[Path] = []
    for shard_idx, start in enumerate(range(0, n_total, shard_size)):
        end = min(start + shard_size, n_total)
        shard_file = shard_dir / f"shard_{shard_idx:03d}.npy"
        shard_paths.append(shard_file)

        if shard_file.is_file():
            print(f"  [Resume] Found existing {shard_file.name} ({start:,}..{end:,})")
            continue

        vecs = embed_texts_ollama(
            texts[start:end],
            base_url=base_url,
            model_name=emb_model,
            batch_size=batch_size,
            desc=f"Shard {shard_idx:02d} ({start:,}-{end:,})",
        )
        np.save(shard_file, vecs)

    print("Assembling FAISS IndexFlatIP from shards...")
    first_shard = np.load(shard_paths[0])
    dim = first_shard.shape[1]
    index = faiss.IndexFlatIP(dim)
    for sp_file in shard_paths:
        index.add(np.load(sp_file))

    faiss.write_index(index, str(idx_dir / "faiss_flat.index"))
    np.save(idx_dir / "catalog_pids.npy", catalog["product_id"].to_numpy(dtype=str))
    print(f"Saved FAISS index ({index.ntotal:,} vectors, dim={dim})")

    # Pre-embed all 29,844 queries once so Stages 3-6 never re-embed queries
    queries_df = pd.read_parquet(
        "data/processed/queries_split.parquet", columns=["query_id", "query", "split"]
    )
    q_vecs = embed_texts_ollama(
        queries_df["query"].tolist(),
        base_url=base_url,
        model_name=emb_model,
        batch_size=256,
        desc="Embedding Queries",
    )
    np.save(idx_dir / "query_embeddings.npy", q_vecs)
    queries_df[["query_id", "split"]].to_parquet(
        idx_dir / "query_emb_meta.parquet", index=False
    )
    print(
        f"Saved {len(q_vecs):,} query embeddings to {idx_dir / 'query_embeddings.npy'}"
    )


if __name__ == "__main__":
    build_and_save_dense_index()
