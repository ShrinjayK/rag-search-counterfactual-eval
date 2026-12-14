# src/data/split_strata.py
import re
from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

NEGATION_RE = re.compile(
    r"\b(without|no|not|non|free|except|exclude|excluding)\b", re.IGNORECASE
)
NUMERIC_SPEC_RE = re.compile(
    r"(\b\d+(\.\d+)?\s*(gb|tb|mb|ml|oz|lb|lbs|kg|g|mm|cm|in|inch|ft|v|w|mah|pack|ct|pcs|pc)?\b|\busb-?c\b|\bhdmi\b)",
    re.IGNORECASE,
)
USE_CASE_RE = re.compile(
    r"\b(for|compatible with|replacement for|fits|used for|to fit)\b", re.IGNORECASE
)


def classify_length_bucket(word_count: int) -> str:
    if word_count <= 2:
        return "short"
    if word_count <= 5:
        return "medium"
    return "long_tail"


def build_query_splits(config_path: str = "configs/experiment_config.yaml") -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["random_seed"])
    cal_frac = float(cfg["data"]["splits"]["calibration_frac"])
    val_frac = float(cfg["data"]["splits"]["validation_frac"])
    hold_frac = float(cfg["data"]["splits"]["holdout_frac"])
    assert (
        abs((cal_frac + val_frac + hold_frac) - 1.0) < 1e-6
    ), "Split fractions must sum to 1.0"

    processed_dir = Path("data/processed")
    judgments = pd.read_parquet(processed_dir / "judgments.parquet")

    # Aggregate query-level stats strictly by query_id
    query_stats = judgments.groupby(["query_id", "query"], as_index=False).agg(
        num_judged=("product_id", "count"),
        num_exact=("esci_label", lambda s: int((s == "E").sum())),
        num_substitute=("esci_label", lambda s: int((s == "S").sum())),
        max_gain=("gain", "max"),
    )

    query_stats["has_exact"] = query_stats["num_exact"] > 0
    query_stats["word_count"] = query_stats["query"].str.split().str.len()
    query_stats["length_bucket"] = query_stats["word_count"].map(classify_length_bucket)
    query_stats["has_negation"] = query_stats["query"].map(
        lambda q: bool(NEGATION_RE.search(q))
    )
    query_stats["has_numeric_spec"] = query_stats["query"].map(
        lambda q: bool(NUMERIC_SPEC_RE.search(q))
    )
    query_stats["has_use_case"] = query_stats["query"].map(
        lambda q: bool(USE_CASE_RE.search(q))
    )

    # Merge any ultra-rare stratum (< 4 samples) into the largest stratum so two-stage splitting always succeeds
    raw_strata = (
        query_stats["length_bucket"] + "_" + query_stats["has_exact"].astype(str)
    )
    counts = raw_strata.value_counts()
    largest_stratum = str(counts.index[0])
    rare_labels = set(counts[counts < 4].index)
    query_stats["strata_key"] = raw_strata.map(
        lambda s: largest_stratum if s in rare_labels else s
    )

    # Step 1: Split Calibration (50%) vs Temp (50%)
    cal_df, temp_df = train_test_split(
        query_stats,
        test_size=(1.0 - cal_frac),
        random_state=seed,
        stratify=query_stats["strata_key"],
    )

    # Step 2: Split Temp into Validation (25% total) vs Holdout (25% total)
    rel_hold_frac = hold_frac / (val_frac + hold_frac)
    val_df, hold_df = train_test_split(
        temp_df,
        test_size=rel_hold_frac,
        random_state=seed,
        stratify=temp_df["strata_key"],
    )

    cal_df = cal_df.copy()
    val_df = val_df.copy()
    hold_df = hold_df.copy()

    cal_df["split"] = "calibration"
    val_df["split"] = "validation"
    hold_df["split"] = "holdout"

    queries_split = pd.concat([cal_df, val_df, hold_df], ignore_index=True)

    # Verify zero query_id overlap across splits
    cal_ids = set(cal_df["query_id"])
    val_ids = set(val_df["query_id"])
    hold_ids = set(hold_df["query_id"])
    assert (
        len(cal_ids & val_ids) == 0
    ), "Leakage detected between calibration and validation!"
    assert (
        len(cal_ids & hold_ids) == 0
    ), "Leakage detected between calibration and holdout!"
    assert (
        len(val_ids & hold_ids) == 0
    ), "Leakage detected between validation and holdout!"

    # Attach split and query difficulty tags back onto judgments
    merge_cols = [
        "query_id",
        "split",
        "word_count",
        "length_bucket",
        "has_negation",
        "has_numeric_spec",
        "has_use_case",
        "has_exact",
    ]
    judgments_split = judgments.merge(
        queries_split[merge_cols], on="query_id", how="inner"
    )

    queries_split.to_parquet(processed_dir / "queries_split.parquet", index=False)
    judgments_split.to_parquet(processed_dir / "judgments_split.parquet", index=False)

    print("\n=== Query Stratification Complete ===")
    print(queries_split["split"].value_counts().to_string())
    print("\n=== Difficulty Tag Prevalence (% of Queries) ===")
    for tag in ["has_negation", "has_numeric_spec", "has_use_case", "has_exact"]:
        pct = queries_split[tag].mean() * 100
        print(f"  {tag:<18}: {pct:5.1f}%")


if __name__ == "__main__":
    build_query_splits()
