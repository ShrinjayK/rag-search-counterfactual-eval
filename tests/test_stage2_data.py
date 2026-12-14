# tests/test_stage2_data.py
from pathlib import Path
import pandas as pd


def verify_stage2_artifacts() -> None:
    processed = Path("data/processed")
    for fname in [
        "judgments.parquet",
        "catalog.parquet",
        "queries_split.parquet",
        "judgments_split.parquet",
    ]:
        fpath = processed / fname
        assert fpath.is_file(), f"Missing expected artifact: {fpath}"

    catalog = pd.read_parquet(processed / "catalog.parquet")
    queries = pd.read_parquet(processed / "queries_split.parquet")
    judgments = pd.read_parquet(processed / "judgments_split.parquet")

    assert (
        judgments["esci_label"].isin(["E", "S", "C", "I"]).all()
    ), "Invalid esci_label codes found!"
    assert (
        judgments["gain"].notna().all() and (judgments["gain"] > 0).any()
    ), "Invalid gain values found!"

    print("=== 1. Catalog Integrity Check ===")
    assert catalog[
        "product_id"
    ].is_unique, "Duplicate product_id entries found in catalog!"
    assert (
        catalog["search_text"].str.len() > 10
    ).all(), "Found empty search_text rows!"
    print(f"Total unique catalog products : {len(catalog):,}")
    print(f"  Core judged pool            : {int(catalog['is_judged_pool'].sum()):,}")
    print(
        f"  Unjudged distractor pool    : {int((~catalog['is_judged_pool']).sum()):,}"
    )

    # Verify 100% of judged products exist inside the catalog
    missing_pids = set(judgments["product_id"]) - set(catalog["product_id"])
    assert (
        len(missing_pids) == 0
    ), f"{len(missing_pids)} judged products missing from catalog!"

    print("\n=== 2. Query Split & Leakage Audit ===")
    splits = {s: set(df["query_id"]) for s, df in queries.groupby("split")}
    assert set(splits.keys()) == {"calibration", "validation", "holdout"}
    assert len(splits["calibration"] & splits["validation"]) == 0
    assert len(splits["calibration"] & splits["holdout"]) == 0
    assert len(splits["validation"] & splits["holdout"]) == 0
    print(f"Total unique queries          : {len(queries):,}")
    for s_name in ["calibration", "validation", "holdout"]:
        q_cnt = len(splits[s_name])
        j_cnt = int((judgments["split"] == s_name).sum())
        print(f"  {s_name:<12}: {q_cnt:,} queries | {j_cnt:,} judged pairs")

    print("\n=== 3. ESCI Relevance Label Distribution ===")
    dist = judgments["esci_label"].value_counts(normalize=True) * 100
    for lbl in ["E", "S", "C", "I"]:
        print(f"  Label {lbl}: {dist.get(lbl, 0.0):5.2f}%")

    print("\n=== 4. Query Length Bucket Breakdown ===")
    len_dist = queries["length_bucket"].value_counts(normalize=True) * 100
    for bkt in ["short", "medium", "long_tail"]:
        print(f"  {bkt:<10}: {len_dist.get(bkt, 0.0):5.1f}%")

    print("\nALL STAGE 2 DATA CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    verify_stage2_artifacts()
