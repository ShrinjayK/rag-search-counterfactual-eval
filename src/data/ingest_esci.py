# src/data/ingest_esci.py
import re
from pathlib import Path
import pandas as pd
import yaml
from datasets import ClassLabel, load_dataset

HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")

LABEL_CANONICAL_MAP = {
    "E": "E",
    "EXACT": "E",
    "S": "S",
    "SUBSTITUTE": "S",
    "C": "C",
    "COMPLEMENT": "C",
    "I": "I",
    "IRRELEVANT": "I",
}


def clean_text(text: object) -> str:
    """Strip HTML tags and normalize whitespace in product metadata."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = HTML_TAG_RE.sub(" ", str(text))
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_esci_labels(df: pd.DataFrame, feature_info: object) -> pd.Series:
    """Convert esci_label column to canonical single-letter strings ('E', 'S', 'C', 'I')."""
    if isinstance(feature_info, ClassLabel):
        raw = df["esci_label"].map(lambda idx: feature_info.int2str(int(idx)))
    else:
        raw = df["esci_label"].astype(str)

    cleaned = raw.str.strip().str.upper().map(LABEL_CANONICAL_MAP)
    if cleaned.isna().any():
        bad_vals = raw[cleaned.isna()].unique().tolist()
        raise ValueError(f"Unrecognized esci_label values encountered: {bad_vals}")
    return cleaned


def run_ingestion(config_path: str = "configs/experiment_config.yaml") -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["random_seed"])
    dataset_name = cfg["data"]["dataset_name"]
    target_locale = cfg["data"]["locale"]
    distractor_size = int(cfg["data"]["distractor_catalog_size"])
    gain_map = {k: float(v) for k, v in cfg["data"]["esci_gains"].items()}

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading / loading '{dataset_name}' from Hugging Face...")
    ds = load_dataset(dataset_name, cache_dir="data/raw")
    label_feature = ds["train"].features.get("esci_label")

    print("Combining train and test partitions and filtering for US locale...")
    full_df = pd.concat(
        [ds["train"].to_pandas(), ds["test"].to_pandas()], ignore_index=True
    )
    us_df = full_df[full_df["product_locale"] == target_locale].copy()
    us_df["esci_label"] = normalize_esci_labels(us_df, label_feature)

    # Filter for the benchmark small_version split (~14.5K queries, ~336K pairs)
    small_mask = (us_df["small_version"] == 1) | (
        us_df["small_version"] == True
    )  # noqa: E712
    small_df = us_df[small_mask].copy()
    small_df["gain"] = small_df["esci_label"].map(gain_map)
    assert small_df["gain"].notna().all(), "Found NaN values in relevance gain mapping!"

    small_df["query"] = small_df["query"].astype(str).str.strip()
    small_df["query_id"] = small_df["query_id"].astype(str)
    small_df["product_id"] = small_df["product_id"].astype(str)

    # Deduplicate any duplicate (query_id, product_id) rows keeping highest gain
    small_df = (
        small_df.sort_values("gain", ascending=False)
        .drop_duplicates(subset=["query_id", "product_id"])
        .reset_index(drop=True)
    )

    judgment_cols = ["query_id", "query", "product_id", "esci_label", "gain"]
    judgments = small_df[judgment_cols].copy()

    print("Deduplicating product catalog and building distractor haystack...")
    product_cols = [
        "product_id",
        "product_title",
        "product_description",
        "product_bullet_point",
        "product_brand",
        "product_color",
    ]
    all_products = us_df[product_cols].copy()
    all_products["product_id"] = all_products["product_id"].astype(str)
    all_products = all_products.drop_duplicates(subset=["product_id"]).reset_index(
        drop=True
    )

    judged_pids = set(judgments["product_id"].unique())
    core_catalog = all_products[all_products["product_id"].isin(judged_pids)].copy()
    core_catalog["is_judged_pool"] = True

    unjudged_pool = all_products[~all_products["product_id"].isin(judged_pids)].copy()
    n_sample = min(distractor_size, len(unjudged_pool))
    distractor_catalog = unjudged_pool.sample(n=n_sample, random_state=seed).copy()
    distractor_catalog["is_judged_pool"] = False

    catalog = pd.concat([core_catalog, distractor_catalog], ignore_index=True)

    print("Cleaning HTML tags and assembling unified search_text cards...")
    for col in [
        "product_title",
        "product_brand",
        "product_color",
        "product_bullet_point",
        "product_description",
    ]:
        catalog[col] = catalog[col].map(clean_text)

    catalog["search_text"] = (
        "Title: "
        + catalog["product_title"]
        + " | Brand: "
        + catalog["product_brand"]
        + " | Color: "
        + catalog["product_color"]
        + " | Specs: "
        + catalog["product_bullet_point"].str[:450]
        + " | Details: "
        + catalog["product_description"].str[:350]
    )

    judgments_path = out_dir / "judgments.parquet"
    catalog_path = out_dir / "catalog.parquet"
    judgments.to_parquet(judgments_path, index=False)
    catalog.to_parquet(catalog_path, index=False)

    print("\n=== Ingestion Complete ===")
    print(
        f"Saved judgments : {judgments_path} ({len(judgments):,} rows | {judgments['query_id'].nunique():,} unique queries)"
    )
    print(
        f"Saved catalog   : {catalog_path} ({len(catalog):,} unique products: {len(core_catalog):,} core + {len(distractor_catalog):,} distractors)"
    )


if __name__ == "__main__":
    run_ingestion()
