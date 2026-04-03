"""
Step 2.3 - Train / Validation / Test Split
Chargeback Claim Auto-Approval ML Model -- Medical Device Industry

Split strategy:
  - Time-based (not random) -- oldest 70% = train, next 15% = val, newest 15% = test
  - Sort key: claim submission date (DDATE from headers, joined by DONUM)
  - Items within the same claim (DONUM) stay together in the same split

Distributor historical feature fix (leakage prevention):
  - Group 8 features in the feature matrix were computed on the full dataset
  - This step recomputes them using only the training window
  - Val and test sets receive the training-window stats joined by CHPTRNR_XM
  - Distributors with no training history get NaN (handled by the model)

Input:
  sample_data/claim_items_features.csv
  sample_data/claim_headers_synthetic.csv

Output:
  sample_data/split_train.csv
  sample_data/split_val.csv
  sample_data/split_test.csv
  Split report printed to stdout

Usage:
  python train_val_test_split.py
  python train_val_test_split.py --train-pct 0.70 --val-pct 0.15
"""

import argparse
import sys

import numpy as np
import pandas as pd

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TRAIN_PCT = 0.70
VAL_PCT   = 0.15  # test = remainder

LABEL_COL = "ACTUAL_ACTION_CODE"
DIST_COL  = "CHPTRNR_XM"

# Distributor historical columns to recompute on training window only
DIST_HIST_COLS = [
    "distributor_approval_rate",
    "distributor_avg_variance_pct",
    "distributor_dispute_diversity",
    "distributor_resubmission_rate",
    "days_since_last_claim",
]

W = 64

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def banner(title: str):
    print(f"\n{'=' * W}")
    print(f"  {title}")
    print(f"{'=' * W}")


def step(label: str):
    print(f"\n  [{label}]")


def info(msg: str, count=None, total: int = None):
    if count is not None and total is not None:
        pct = f"{count / total * 100:.1f}%" if total > 0 else "N/A"
        print(f"      {msg:<55} {count:>6,}  ({pct})")
    elif count is not None:
        print(f"      {msg:<55} {count:>6,}")
    else:
        print(f"      {msg}")


# ---------------------------------------------------------------------------
# Recompute distributor historical features on training window
# ---------------------------------------------------------------------------

def recompute_dist_features(train: pd.DataFrame, target: pd.DataFrame,
                             train_max_date: pd.Timestamp) -> pd.DataFrame:
    """
    Compute distributor-level historical stats from `train` only,
    then join them into `target` (val or test), replacing the
    full-dataset versions that were written by feature_engineering.py.

    `days_since_last_claim` for val/test rows = distance from that
    distributor's last training-window claim to the reference date
    (train_max_date), so it reflects what would be known at inference time.
    """
    # Drop existing dist hist columns from target
    target = target.drop(columns=[c for c in DIST_HIST_COLS if c in target.columns])

    # Identify dispute one-hot columns present in train
    dispute_cols = [c for c in train.columns if c.startswith("dc_")]

    # approval rate
    train["_approved"] = train[LABEL_COL].isin({"AC01", "AC02"}).astype(float)

    # variance_pct is a numeric feature already engineered; coerce from string
    var_pct_col = None
    if "variance_pct" in train.columns:
        train["_var_pct"] = pd.to_numeric(train["variance_pct"], errors="coerce")
        var_pct_col = "_var_pct"

    # resubmission flag
    resub_src = train.get("is_resubmission", pd.Series(0, index=train.index))
    train["_resub"] = pd.to_numeric(resub_src, errors="coerce").fillna(0)

    agg_dict = {
        "distributor_approval_rate":    ("_approved",  "mean"),
        "distributor_resubmission_rate":("_resub",     "mean"),
        "_item_count":                  ("_approved",  "count"),
    }
    if var_pct_col:
        agg_dict["distributor_avg_variance_pct"] = (var_pct_col, "mean")

    dist_stats = train.groupby(DIST_COL).agg(**agg_dict).reset_index()

    # dispute diversity
    if dispute_cols:
        train_dc = train[[DIST_COL] + dispute_cols].copy()
        for c in dispute_cols:
            train_dc[c] = pd.to_numeric(train_dc[c], errors="coerce").fillna(0)
        div = (
            train_dc.groupby(DIST_COL)[dispute_cols]
            .sum()
            .gt(0)
            .sum(axis=1)
            .reset_index()
            .rename(columns={0: "distributor_dispute_diversity"})
        )
        dist_stats = dist_stats.merge(div, on=DIST_COL, how="left")
    else:
        dist_stats["distributor_dispute_diversity"] = 0

    # days_since_last_claim: distance from distributor's last training claim to train_max_date
    if "_claim_dt" in train.columns:
        last_seen = (
            train.groupby(DIST_COL)["_claim_dt"]
            .max()
            .reset_index()
            .rename(columns={"_claim_dt": "_last_dt"})
        )
        last_seen["days_since_last_claim"] = (
            train_max_date - last_seen["_last_dt"]
        ).dt.days
        dist_stats = dist_stats.merge(last_seen[[DIST_COL, "days_since_last_claim"]],
                                       on=DIST_COL, how="left")
    else:
        dist_stats["days_since_last_claim"] = np.nan

    # Ensure all expected columns exist
    for col in DIST_HIST_COLS:
        if col not in dist_stats.columns:
            dist_stats[col] = np.nan

    dist_stats.drop(columns=["_item_count"], inplace=True, errors="ignore")

    # Merge into target
    target = target.merge(dist_stats[[DIST_COL] + DIST_HIST_COLS],
                          on=DIST_COL, how="left")

    # Clean up temp columns from train
    train.drop(columns=["_approved", "_resub", "_var_pct"], inplace=True, errors="ignore")

    return target


# ---------------------------------------------------------------------------
# Split report
# ---------------------------------------------------------------------------

def print_split_report(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    banner("SPLIT REPORT")
    total = len(train) + len(val) + len(test)
    info("Total items", total)
    info("Train items", len(train), total)
    info("Val   items", len(val),   total)
    info("Test  items", len(test),  total)

    for name, split in [("Train", train), ("Val", val), ("Test", test)]:
        print(f"\n  Label distribution -- {name}:")
        for code, cnt in split[LABEL_COL].value_counts().sort_index().items():
            info(f"    {code}", cnt, len(split))

    print(f"\n  Distributors:")
    all_dists  = set(train[DIST_COL].dropna())
    val_dists  = set(val[DIST_COL].dropna())
    test_dists = set(test[DIST_COL].dropna())
    info("Unique distributors in train", len(all_dists))
    info("Val distributors NOT in train (cold-start)", len(val_dists - all_dists))
    info("Test distributors NOT in train (cold-start)", len(test_dists - all_dists))

    if "claim_date_sort" in train.columns:
        print(f"\n  Date ranges:")
        for name, split in [("Train", train), ("Val", val), ("Test", test)]:
            lo = split["claim_date_sort"].min()
            hi = split["claim_date_sort"].max()
            print(f"      {name:<6}  {str(lo)[:10]}  ->  {str(hi)[:10]}")

    print(f"\n{'=' * W}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run train/val/test split Step 2.3.")
    parser.add_argument("--features",  default="sample_data/claim_items_features.csv")
    parser.add_argument("--headers",   default="sample_data/claim_headers_synthetic.csv")
    parser.add_argument("--train-out", default="sample_data/split_train.csv")
    parser.add_argument("--val-out",   default="sample_data/split_val.csv")
    parser.add_argument("--test-out",  default="sample_data/split_test.csv")
    parser.add_argument("--train-pct", type=float, default=TRAIN_PCT)
    parser.add_argument("--val-pct",   type=float, default=VAL_PCT)
    args = parser.parse_args()

    test_pct = 1.0 - args.train_pct - args.val_pct
    assert test_pct > 0, "train-pct + val-pct must be < 1.0"

    banner("STEP 2.3 -- TRAIN / VAL / TEST SPLIT")

    step("Load")
    features = pd.read_csv(args.features, dtype=str, low_memory=False)
    headers  = pd.read_csv(args.headers,  dtype=str, low_memory=False)
    print(f"      Feature rows loaded       : {len(features):,}")
    print(f"      Headers loaded            : {len(headers):,}")

    step("Attach claim date for sorting")
    # DDATE from headers (already in YYYYMMDD string)
    hdr_dates = headers[["DONUM", "DDATE"]].copy()
    hdr_dates["DDATE"] = pd.to_datetime(hdr_dates["DDATE"], errors="coerce")
    features = features.merge(hdr_dates, on="DONUM", how="left")
    features.rename(columns={"DDATE": "claim_date_sort"}, inplace=True)

    missing_dates = features["claim_date_sort"].isna().sum()
    info("Items with no claim date (will sort last)", missing_dates, len(features))

    step("Sort by claim date (time-based split)")
    # Sort at claim (DONUM) level so all items in the same claim go to the same split.
    # Assign each claim its date, then sort claims, then split claim-wise.
    claim_dates = (
        features.groupby("DONUM")["claim_date_sort"]
        .first()
        .reset_index()
        .sort_values("claim_date_sort", na_position="last")
    )
    n_claims = len(claim_dates)

    train_end_idx = int(n_claims * args.train_pct)
    val_end_idx   = int(n_claims * (args.train_pct + args.val_pct))

    train_claims = set(claim_dates.iloc[:train_end_idx]["DONUM"])
    val_claims   = set(claim_dates.iloc[train_end_idx:val_end_idx]["DONUM"])
    test_claims  = set(claim_dates.iloc[val_end_idx:]["DONUM"])

    train_cutoff = claim_dates.iloc[train_end_idx - 1]["claim_date_sort"]
    val_cutoff   = claim_dates.iloc[val_end_idx - 1]["claim_date_sort"]

    info(f"Total claims", n_claims)
    info(f"Train claims (0 -> {train_end_idx - 1})", len(train_claims))
    info(f"Val   claims ({train_end_idx} -> {val_end_idx - 1})", len(val_claims))
    info(f"Test  claims ({val_end_idx} -> end)", len(test_claims))
    print(f"      Train cutoff date         : {str(train_cutoff)[:10]}")
    print(f"      Val cutoff date           : {str(val_cutoff)[:10]}")

    df_train = features[features["DONUM"].isin(train_claims)].copy()
    df_val   = features[features["DONUM"].isin(val_claims)].copy()
    df_test  = features[features["DONUM"].isin(test_claims)].copy()

    info("Train items", len(df_train), len(features))
    info("Val   items", len(df_val),   len(features))
    info("Test  items", len(df_test),  len(features))

    step("Recompute distributor historical features (training window only)")
    # Attach datetime for recency calculation
    df_train["_claim_dt"] = df_train["claim_date_sort"]
    train_max_date = df_train["_claim_dt"].max()
    print(f"      Training window max date  : {str(train_max_date)[:10]}")

    df_val  = recompute_dist_features(df_train, df_val,  train_max_date)
    df_test = recompute_dist_features(df_train, df_test, train_max_date)

    # Also fix train's own dist hist columns to be training-window consistent
    # (they were computed on full dataset in feature_engineering.py)
    df_train = recompute_dist_features(df_train, df_train.drop(
        columns=[c for c in DIST_HIST_COLS if c in df_train.columns]
    ), train_max_date)

    # Clean up temp column
    df_train.drop(columns=["_claim_dt"], inplace=True, errors="ignore")

    val_missing_dist  = df_val[DIST_HIST_COLS[0]].isna().sum()
    test_missing_dist = df_test[DIST_HIST_COLS[0]].isna().sum()
    info("Val  rows with no training-window dist history", val_missing_dist,  len(df_val))
    info("Test rows with no training-window dist history", test_missing_dist, len(df_test))

    step("Save splits")
    df_train.to_csv(args.train_out, index=False)
    df_val.to_csv(args.val_out,     index=False)
    df_test.to_csv(args.test_out,   index=False)
    print(f"      {args.train_out}  ({len(df_train):,} rows)")
    print(f"      {args.val_out}    ({len(df_val):,} rows)")
    print(f"      {args.test_out}   ({len(df_test):,} rows)")

    print_split_report(df_train, df_val, df_test)


if __name__ == "__main__":
    main()
