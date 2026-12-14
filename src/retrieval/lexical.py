# src/retrieval/lexical.py
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from tqdm import tqdm

ECOMMERCE_TOKEN_PATTERN = r"(?u)\b[a-zA-Z0-9]+(?:[.\-/][a-zA-Z0-9]+)*\b"


class SparseBM25Retriever:
    """Exact BM25Okapi index backed by a Scipy CSR matrix for fast batch search."""

    def __init__(
        self,
        vectorizer: CountVectorizer,
        bm25_matrix: sp.csr_matrix,
        product_ids: np.ndarray,
    ) -> None:
        self.vectorizer = vectorizer
        self.bm25_matrix = bm25_matrix
        self.product_ids = product_ids

    @classmethod
    def build(
        cls,
        catalog_df: pd.DataFrame,
        k1: float = 1.5,
        b: float = 0.75,
        min_df: int = 2,
    ) -> "SparseBM25Retriever":
        print("Building sparse BM25Okapi matrix across catalog...")
        vectorizer = CountVectorizer(
            token_pattern=ECOMMERCE_TOKEN_PATTERN,
            lowercase=True,
            min_df=min_df,
            dtype=np.float32,
        )
        tf = vectorizer.fit_transform(catalog_df["search_text"].tolist()).tocsr()
        n_docs = tf.shape[0]

        doc_len = np.asarray(tf.sum(axis=1)).ravel().astype(np.float32)
        avgdl = float(doc_len.mean())
        df = np.bincount(tf.indices, minlength=tf.shape[1]).astype(np.float32)
        idf = np.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0).astype(np.float32)

        # Compute exact BM25Okapi term weights in CSR format
        tf_coo = tf.tocoo()
        denom = tf_coo.data + k1 * (1.0 - b + b * (doc_len[tf_coo.row] / avgdl))
        bm25_data = idf[tf_coo.col] * (tf_coo.data * (k1 + 1.0)) / denom
        bm25_csr = sp.csr_matrix(
            (bm25_data.astype(np.float32), (tf_coo.row, tf_coo.col)),
            shape=tf.shape,
        )

        product_ids = catalog_df["product_id"].to_numpy(dtype=str)
        return cls(vectorizer=vectorizer, bm25_matrix=bm25_csr, product_ids=product_ids)

    def save(self, path: str = "artifacts/indexes/bm25_index.pkl") -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as f:
            pickle.dump(
                {
                    "vectorizer": self.vectorizer,
                    "bm25_matrix": self.bm25_matrix,
                    "product_ids": self.product_ids,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(f"Saved BM25 index to {out}")

    @classmethod
    def load(
        cls, path: str = "artifacts/indexes/bm25_index.pkl"
    ) -> "SparseBM25Retriever":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        return cls(
            vectorizer=obj["vectorizer"],
            bm25_matrix=obj["bm25_matrix"],
            product_ids=obj["product_ids"],
        )

    def search_batch(
        self,
        queries: list[str],
        top_k: int = 100,
        batch_size: int = 256,
    ) -> list[list[tuple[str, float]]]:
        q_tf = self.vectorizer.transform(queries)
        q_bin = (q_tf > 0).astype(np.float32)
        results: list[list[tuple[str, float]]] = []

        for start in tqdm(range(0, len(queries), batch_size), desc="BM25 Search"):
            end = min(start + batch_size, len(queries))
            scores_dense = (q_bin[start:end] @ self.bm25_matrix.T).toarray()
            for row_scores in scores_dense:
                top_idx = np.argpartition(row_scores, -top_k)[-top_k:]
                top_idx = top_idx[np.argsort(row_scores[top_idx])[::-1]]
                results.append(
                    [(str(self.product_ids[i]), float(row_scores[i])) for i in top_idx]
                )
        return results


def build_and_save_bm25() -> None:
    catalog = pd.read_parquet(
        "data/processed/catalog.parquet", columns=["product_id", "search_text"]
    )
    retriever = SparseBM25Retriever.build(catalog)
    retriever.save()


if __name__ == "__main__":
    build_and_save_bm25()
