"""
Step 2.4 - Handle Class Imbalance
Chargeback Claim Auto-Approval ML Model -- Medical Device Industry

Actions:
  1  Analyze class distribution in training set
  2  Compute sklearn-compatible class weights (for XGBoost / LightGBM sample_weight)
  3  Apply SMOTE on training set (requires imbalanced-learn)
       - Encodes the one categorical feature (product_group1) before SMOTE
       - Decodes it back in the output
       - Applied to training set ONLY -- val/test are never resampled

Input:
  sample_data/split_train.csv

Output:
  sample_data/class_weights.json          class weights dict  {label: weight}
  sample_data/split_train_resampled.csv   SMOTE-resampled training set (if imblearn available)
  Imbalance report printed to stdout

Usage:
  python class_imbalance.py
  python class_imbalance.py --no-smote     skip SMOTE, only produce class_weights.json
"""

import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

LABEL_COL = "ACTUAL_ACTION_CODE"

# Columns that are IDs / metadata -- excluded from SMOTE feature matrix
ID_COLS = ["DONUM", "ITMNR", "CHPTRNR_XM", "SUBBRANCH_XM", "claim_date_sort"]

# One categorical feature that needs encoding before SMOTE
CAT_COLS = ["product_group1"]

# Action code order (for stable display)
ACTION_CODES = ["AC01", "AC02", "AC03", "AC04", "AC05", "AC06", "AC07", "AC08"]

# Imbalance threshold: flag if majority/minority ratio exceeds this
IMBALANCE_THRESHOLD = 5.0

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


def info(msg: str, val=None):
    if val is not None:
        print(f"      {msg:<55} {val}")
    else:
        print(f"      {msg}")


# ---------------------------------------------------------------------------
# Step 1 -- Analyze class distribution
# ---------------------------------------------------------------------------

def analyze_distribution(df: pd.DataFrame) -> dict:
    step("1  Class distribution analysis")
    counts = df[LABEL_COL].value_counts().sort_index()
    total  = len(df)

    print(f"\n      {'Code':<8} {'Count':>7}  {'%':>6}  {'Bar'}")
    print(f"      {'-'*50}")
    for code in ACTION_CODES:
        cnt = counts.get(code, 0)
        pct = cnt / total * 100 if total > 0 else 0
        bar = "#" * int(pct / 2)
        print(f"      {code:<8} {cnt:>7,}  {pct:>5.1f}%  {bar}")

    majority_count = counts.max()
    minority_count = counts.min()
    ratio = majority_count / minority_count if minority_count > 0 else float("inf")

    print(f"\n      Majority class : {counts.idxmax()}  ({majority_count:,})")
    print(f"      Minority class : {counts.idxmin()}  ({minority_count:,})")
    print(f"      Ratio          : {ratio:.1f}x")

    if ratio > IMBALANCE_THRESHOLD:
        print(f"\n      *** IMBALANCED  (ratio {ratio:.1f}x > threshold {IMBALANCE_THRESHOLD}x) ***")
        print(f"      Recommended: use class weights + evaluate with macro F1 / per-class AUC")
    else:
        print(f"\n      Distribution is within acceptable range (ratio {ratio:.1f}x)")

    return {code: int(counts.get(code, 0)) for code in ACTION_CODES}


# ---------------------------------------------------------------------------
# Step 2 -- Compute class weights
# ---------------------------------------------------------------------------

def compute_class_weights(counts: dict) -> dict:
    """
    Replicates sklearn's compute_class_weight('balanced') formula:
        w_c = n_samples / (n_classes * n_c)
    Returns a dict mapping each action code to its float weight.
    Also returns a per-item sample_weight series suitable for XGBoost / LightGBM.
    """
    step("2  Class weight computation  (sklearn 'balanced' formula)")
    n_samples = sum(counts.values())
    n_classes = len([v for v in counts.values() if v > 0])
    weights = {}
    for code in ACTION_CODES:
        n_c = counts.get(code, 0)
        if n_c > 0:
            weights[code] = round(n_samples / (n_classes * n_c), 6)
        else:
            weights[code] = 1.0  # unseen class -- default weight

    print(f"\n      {'Code':<8} {'Count':>7}  {'Weight':>8}")
    print(f"      {'-'*35}")
    for code in ACTION_CODES:
        cnt = counts.get(code, 0)
        w   = weights[code]
        print(f"      {code:<8} {cnt:>7,}  {w:>8.4f}")

    print(f"\n      Usage in XGBoost/LightGBM:")
    print(f"        sample_weight = train[LABEL_COL].map(class_weights)")
    print(f"        model.fit(X_train, y_train, sample_weight=sample_weight)")

    return weights


# ---------------------------------------------------------------------------
# Step 3 -- SMOTE oversampling
# ---------------------------------------------------------------------------

def apply_smote(df: pd.DataFrame, target_strategy: str = "auto") -> pd.DataFrame | None:
    """
    Apply SMOTE to the training set.
    - Encodes product_group1 to integer before SMOTE, decodes after.
    - All other string/bool columns coerced to float.
    - Returns resampled DataFrame with same schema, or None if imblearn unavailable.
    """
    step("3  SMOTE oversampling (training set only)")

    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        print("      imbalanced-learn not installed -- skipping SMOTE")
        print("      Install with:  pip install imbalanced-learn")
        return None

    # Separate IDs, features, label
    id_data    = df[[c for c in ID_COLS if c in df.columns]].copy()
    label_data = df[LABEL_COL].copy()
    feat_cols  = [c for c in df.columns if c not in ID_COLS + [LABEL_COL]]

    X = df[feat_cols].copy()

    # Encode categorical columns
    cat_encoders = {}  # col -> {original_val: int_code}
    for col in CAT_COLS:
        if col not in X.columns:
            continue
        categories = X[col].fillna("__missing__").unique().tolist()
        encoder    = {v: i for i, v in enumerate(sorted(categories))}
        decoder    = {i: v for v, i in encoder.items()}
        X[col]     = X[col].fillna("__missing__").map(encoder).astype(float)
        cat_encoders[col] = (encoder, decoder)

    # Coerce all to float (bool strings, numeric strings)
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # Fill NaN with column median for SMOTE (SMOTE cannot handle NaN)
    col_medians = X.median()
    X_filled    = X.fillna(col_medians)

    print(f"      Feature matrix shape before SMOTE : {X_filled.shape}")
    print(f"      Label counts before SMOTE:")
    for code, cnt in label_data.value_counts().sort_index().items():
        print(f"        {code}: {cnt:,}")

    smote = SMOTE(sampling_strategy=target_strategy, random_state=42, k_neighbors=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            X_res, y_res = smote.fit_resample(X_filled, label_data)
        except Exception as e:
            print(f"      SMOTE failed: {e}")
            return None

    print(f"\n      Feature matrix shape after  SMOTE : {X_res.shape}")
    print(f"      Label counts after  SMOTE:")
    for code, cnt in pd.Series(y_res).value_counts().sort_index().items():
        print(f"        {code}: {cnt:,}")

    # Rebuild DataFrame
    df_res = pd.DataFrame(X_res, columns=feat_cols)

    # Decode categorical columns back to original string values
    for col, (encoder, decoder) in cat_encoders.items():
        if col in df_res.columns:
            df_res[col] = df_res[col].round().astype(int).map(decoder)

    df_res[LABEL_COL] = y_res.values

    # Re-attach ID columns for original rows; synthetic rows get NaN IDs
    n_original = len(df)
    id_part = pd.concat([
        id_data.reset_index(drop=True),
        pd.DataFrame(np.nan, index=range(len(df_res) - n_original), columns=id_data.columns)
    ], ignore_index=True)
    for col in id_part.columns:
        df_res[col] = id_part[col].values

    # Reorder columns to match original
    original_cols = [c for c in df.columns if c in df_res.columns]
    df_res = df_res[original_cols]

    n_synthetic = len(df_res) - n_original
    print(f"\n      Original rows  : {n_original:,}")
    print(f"      Synthetic rows : {n_synthetic:,}")
    print(f"      Total rows     : {len(df_res):,}")

    return df_res


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_recommendation(counts: dict, weights: dict):
    banner("IMBALANCE HANDLING SUMMARY")
    total = sum(counts.values())
    ratio = max(counts.values()) / min(v for v in counts.values() if v > 0)

    print(f"\n  Class ratio (majority / minority)  : {ratio:.1f}x")
    print(f"\n  Recommended strategy for Phase 3 model training:")
    print(f"    1. Apply class weights to training (class_weights.json already saved)")
    print(f"       sample_weight = train[LABEL_COL].map(class_weights)")
    print(f"    2. Evaluate with macro F1-score and per-class AUC -- NOT accuracy")
    print(f"    3. Optionally use SMOTE-resampled set for minority classes (AC06-AC08)")
    print(f"\n  XGBoost / LightGBM tip:")
    print(f"    Pass sample_weight to fit() -- native support, no changes to model API")
    print(f"    CatBoost: use class_weights parameter directly")
    print(f"\n{'=' * W}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Step 2.4 -- class imbalance handling.")
    parser.add_argument("--train",       default="sample_data/split_train.csv")
    parser.add_argument("--weights-out", default="sample_data/class_weights.json")
    parser.add_argument("--smote-out",   default="sample_data/split_train_resampled.csv")
    parser.add_argument("--no-smote",    action="store_true", help="Skip SMOTE step")
    args = parser.parse_args()

    banner("STEP 2.4 -- CLASS IMBALANCE HANDLING")

    print(f"\n  Loading training set...")
    train = pd.read_csv(args.train, dtype=str, low_memory=False)
    print(f"    Rows loaded : {len(train):,}")

    # Step 1: analyze
    counts = analyze_distribution(train)

    # Step 2: class weights
    weights = compute_class_weights(counts)
    with open(args.weights_out, "w") as f:
        json.dump(weights, f, indent=2)
    print(f"\n      Class weights saved -> {args.weights_out}")

    # Step 3: SMOTE
    if not args.no_smote:
        df_resampled = apply_smote(train)
        if df_resampled is not None:
            df_resampled.to_csv(args.smote_out, index=False)
            print(f"\n      Resampled training set saved -> {args.smote_out}")
        else:
            print(f"\n      Resampled file not saved (SMOTE skipped or failed)")
    else:
        print(f"\n  [3  SMOTE skipped (--no-smote flag)]")

    print_recommendation(counts, weights)


if __name__ == "__main__":
    main()
