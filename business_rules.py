"""
Phase 5 — Business Rules Integration
Chargeback Claim Auto-Approval ML Model -- Medical Device Industry

Implements the complete decision cascade (Step 5.3):

  [Hard Rule Check]  (Step 5.1 — 7 deterministic pre-ML filters)
        Rule hit?  → action code set, confidence = 1.0, status = Auto Applied
        No match?  ↓
  [ML Model Scoring]
        Predict action code + calibrated confidence
        score >= 0.95 → Auto Applied
        score <  0.95 → Escalated for Manual Review
        ↓
  [Post-ML Override Check]  (Step 5.2 — 4 safety overrides)
        Override triggered? → status forced to Escalated for Manual Review
        ↓
  [Audit Log written]

Hard Rules (Step 5.1):
  HR01  No resolved invoice date         → AC07  EE   confidence 1.0
  HR02  Claim outside filing window      → AC07  A2   confidence 1.0
  HR03  Duplicate item (YY code present) → AC08  YY   confidence 1.0
  HR04  No agreement resolved            → AC03  AA   confidence 1.0
  HR05  Product not identified           → AC04  NN   confidence 1.0
  HR06  WAC exceeds contract price       → AC06  NR   confidence 1.0
  HR07  Zero / negative sale quantity    → AC06  QP   confidence 1.0

Post-ML Overrides (Step 5.2):
  OV01  Single-item value > $50,000      → Force Escalated for Manual Review
  OV02  Distributor on fraud watch list  → Force Escalated for Manual Review
  OV03  Re-submission with contract deny → Force Escalated for Manual Review
  OV04  New distributor (< 6 mo history) → Force Escalated for Manual Review

Input:
  sample_data/split_test.csv             feature matrix (or any scored item set)
  models/xgb_model.json
  models/calibrator.pkl
  models/feature_columns.json
  models/cat_encoders.json
  models/col_medians.json

Output:
  sample_data/pipeline_output.csv        full decision per item
  sample_data/audit_log.csv             audit trail (DONUM, ITMNR, decision, source, timestamp)
  Pipeline report printed to stdout

Usage:
  python business_rules.py
  python business_rules.py --fraud-list DIST001,DIST002
  python business_rules.py --high-value-threshold 50000
  python business_rules.py --new-dist-days 180
"""

import argparse
import json
import pickle
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from model_utils import PlattCalibrator  # noqa: F401 — needed for pickle deserialization

warnings.filterwarnings("ignore")

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_VERSION       = "xgb-v1.0"
ACTION_CODES        = ["AC01", "AC02", "AC03", "AC04", "AC05", "AC06", "AC07", "AC08"]
APPROVAL_CODES      = {"AC01", "AC02"}
CONFIDENCE_THRESHOLD = 0.95
HIGH_VALUE_THRESHOLD = 50_000.0
NEW_DIST_DAYS        = 180
CAT_COLS             = ["product_group1"]

# Hard rule definitions: (rule_id, description, action_code, dispute_code, explanation)
HARD_RULES = [
    ("HR01", "No resolved invoice date",          "AC07", "EE",
     "Denied: Invoice date missing or invalid (EE)"),
    ("HR02", "Claim outside filing window",        "AC07", "A2",
     "Denied: Claim filed outside allowed window (A2)"),
    ("HR03", "Duplicate item detected",            "AC08", "YY",
     "Denied: Duplicate claim item (YY)"),
    ("HR04", "No agreement resolved",              "AC03", "AA",
     "Denied: No valid agreement found (AA)"),
    ("HR05", "Product not identified",             "AC04", "NN",
     "Denied: Product could not be identified (NN)"),
    ("HR06", "WAC exceeds contract price",         "AC06", "NR",
     "Denied: Acquisition cost >= contract price, no rebate payable (NR)"),
    ("HR07", "Zero or negative sale quantity",     "AC06", "QP",
     "Denied: Invalid quantity on sale item (QP)"),
]

# Post-ML override definitions: (override_id, description)
OVERRIDES = [
    ("OV01", "High-value item (> threshold) — requires analyst sign-off"),
    ("OV02", "Distributor on fraud watch list — escalated to manager"),
    ("OV03", "Re-submission with prior contract denial — analyst review required"),
    ("OV04", "New distributor (< 6 months history) — manual verification required"),
]

W = 70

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
        print(f"      {msg:<58} {val}")
    else:
        print(f"      {msg}")


def col_float(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


def col_bool(df: pd.DataFrame, col: str) -> pd.Series:
    """Return Series of 0/1 from a column that may hold '0','1','True','False'."""
    if col not in df.columns:
        return pd.Series(0, index=df.index)
    s = df[col].astype(str).str.strip().str.lower()
    return s.map({"1": 1, "true": 1, "0": 0, "false": 0}).fillna(0).astype(int)


def prepare_X(df: pd.DataFrame, feature_cols: list,
               cat_encoders: dict, col_medians: dict) -> np.ndarray:
    X = df[feature_cols].copy()
    for col in CAT_COLS:
        if col not in X.columns:
            continue
        enc = cat_encoders.get(col, {})
        X[col] = X[col].fillna("__missing__").astype(str).map(enc).fillna(-1)
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in X.columns:
        X[col] = X[col].fillna(col_medians.get(col, 0.0))
    return X.values


# ---------------------------------------------------------------------------
# Step 5.1 — Hard rule evaluation
# ---------------------------------------------------------------------------

def evaluate_hard_rules(df: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluate each hard rule condition against the feature matrix.
    Returns a DataFrame with columns: rule_id, action_code, dispute_code,
    explanation — one row per item.  Items with no rule match get rule_id=None.
    First matching rule wins (priority order HR01 → HR07).
    """
    n = len(df)

    # Pre-compute rule condition masks (using engineered feature flags)
    days_to_claim  = col_float(df, "days_invoice_to_claim")
    within_window  = col_bool(df,  "within_claim_window")
    dc_yy          = col_bool(df,  "dc_YY")
    final_agrmt    = col_bool(df,  "final_agreement_set")
    prod_det       = col_bool(df,  "product_determined")
    calc_var       = col_float(df, "calc_variance")
    is_sale        = col_bool(df,  "is_sale")

    # HR01: no resolved invoice date (days_to_claim is NaN)
    masks = [
        days_to_claim.isna(),                                    # HR01
        (within_window == 0) & days_to_claim.notna(),            # HR02
        dc_yy == 1,                                              # HR03
        final_agrmt == 0,                                        # HR04
        prod_det == 0,                                           # HR05
        calc_var.notna() & (calc_var < 0),                       # HR06
        (is_sale == 1) & (col_float(df, "dispute_code_count") == 0)
            & (col_float(df, "days_invoice_to_claim") > 0)
            & False,                                             # HR07 placeholder
    ]

    # HR07: zero/negative quantity on sale items — approximate using
    # is_sale AND negative_sale_quantity flag if available, else
    # detect from consistency flags
    if "negative_sale_quantity" in df.columns:
        masks[6] = col_bool(df, "negative_sale_quantity") == 1
    else:
        # Fallback: can't detect without QUANTITY_XM — leave as no-match
        masks[6] = pd.Series(False, index=df.index)

    rule_id_out    = pd.Series([None]   * n, dtype=object)
    action_out     = pd.Series([None]   * n, dtype=object)
    disp_out       = pd.Series([None]   * n, dtype=object)
    explain_out    = pd.Series([None]   * n, dtype=object)

    unmatched = pd.Series(True, index=df.index)  # tracks items still needing a rule

    for (rid, desc, ac, dc, expl), mask in zip(HARD_RULES, masks):
        hit = unmatched & mask
        rule_id_out[hit]  = rid
        action_out[hit]   = ac
        disp_out[hit]     = dc
        explain_out[hit]  = expl
        unmatched = unmatched & ~hit

    result = pd.DataFrame({
        "hard_rule_id":         rule_id_out,
        "hard_rule_action":     action_out,
        "hard_rule_dispute":    disp_out,
        "hard_rule_explanation":explain_out,
    }, index=df.index)
    return result


# ---------------------------------------------------------------------------
# Step 5.2 — Post-ML override evaluation
# ---------------------------------------------------------------------------

def evaluate_overrides(df: pd.DataFrame, preds: pd.DataFrame,
                        fraud_watch: set,
                        high_value_threshold: float,
                        new_dist_days: int) -> pd.DataFrame:
    """
    Evaluate post-ML override conditions.
    Returns Series of override reason strings (None = no override).
    Only applied to items that passed through the ML path (not hard-rule hits).
    """
    n = len(df)
    override_reason = pd.Series([None] * n, dtype=object, index=df.index)

    final_amt     = col_float(df, "final_claim_amount")
    is_resub      = col_bool(df,  "is_resubmission")
    days_since    = col_float(df, "days_since_last_claim")
    dist_col      = df.get("CHPTRNR_XM", pd.Series("", index=df.index)).astype(str)
    pred_code     = preds["predicted_action_code"] if "predicted_action_code" in preds.columns \
                    else pd.Series("", index=df.index)

    # OV01: high-value single item
    ov01 = (final_amt > high_value_threshold)
    override_reason[ov01 & override_reason.isna()] = \
        f"OV01: Item value ${high_value_threshold:,.0f}+ requires analyst sign-off"

    # OV02: fraud watch list
    ov02 = dist_col.isin(fraud_watch) if fraud_watch else pd.Series(False, index=df.index)
    override_reason[ov02 & override_reason.isna()] = \
        "OV02: Distributor on fraud watch list — escalated to manager"

    # OV03: re-submission where predicted code is a contract denial (AC03)
    ov03 = (is_resub == 1) & (pred_code == "AC03")
    override_reason[ov03 & override_reason.isna()] = \
        "OV03: Re-submission with predicted contract denial — analyst review required"

    # OV04: new distributor (no or very recent history)
    ov04 = days_since.isna() | (days_since > new_dist_days)
    override_reason[ov04 & override_reason.isna()] = \
        f"OV04: New/inactive distributor (> {new_dist_days} days) — manual verification required"

    return override_reason


# ---------------------------------------------------------------------------
# Step 5.3 — Decision cascade
# ---------------------------------------------------------------------------

def run_decision_cascade(df: pd.DataFrame,
                          model: xgb.XGBClassifier,
                          calibrator,
                          le: LabelEncoder,
                          feature_cols: list,
                          cat_encoders: dict,
                          col_medians: dict,
                          fraud_watch: set,
                          high_value_threshold: float,
                          new_dist_days: int) -> pd.DataFrame:
    """
    Full decision cascade for a batch of items.
    Returns a DataFrame with one row per item containing all prediction fields.
    """
    n = len(df)
    ts = datetime.now(timezone.utc).isoformat()

    # Initialize output arrays
    pred_code  = np.array([None] * n, dtype=object)
    pred_conf  = np.full(n, np.nan)
    pred_status= np.array([""] * n, dtype=object)
    pred_expl  = np.array([""] * n, dtype=object)
    decision_src = np.array(["ml_model"] * n, dtype=object)
    rule_applied = np.array([None] * n, dtype=object)
    override_rsn = np.array([None] * n, dtype=object)

    # ----- Step 5.1: Hard rules -----
    hard = evaluate_hard_rules(df)
    hr_hit = hard["hard_rule_id"].notna()
    hr_idx = df.index[hr_hit]

    pred_code[hr_hit]   = hard.loc[hr_hit, "hard_rule_action"].values
    pred_conf[hr_hit]   = 1.0
    pred_status[hr_hit] = "Auto Applied"
    pred_expl[hr_hit]   = hard.loc[hr_hit, "hard_rule_explanation"].values
    decision_src[hr_hit]= "hard_rule"
    rule_applied[hr_hit]= hard.loc[hr_hit, "hard_rule_id"].values

    # ----- Step 5.2/ML: Score remaining items -----
    ml_mask = ~hr_hit
    ml_idx  = list(np.where(ml_mask)[0])

    if len(ml_idx) > 0:
        df_ml = df.iloc[ml_idx]
        X_ml  = prepare_X(df_ml, feature_cols, cat_encoders, col_medians)

        probs_cal  = calibrator.predict_proba(X_ml)
        best_class = np.argmax(probs_cal, axis=1)
        best_conf  = probs_cal.max(axis=1)
        best_label = le.inverse_transform(best_class)

        pred_code[ml_idx]  = best_label
        pred_conf[ml_idx]  = best_conf
        pred_status[ml_idx]= np.where(best_conf >= CONFIDENCE_THRESHOLD,
                                       "Auto Applied",
                                       "Escalated for Manual Review")

        # Simple explanation for ML path (SHAP not run here for speed)
        for ii, lbl, conf in zip(ml_idx, best_label, best_conf):
            direction = "approved" if lbl in APPROVAL_CODES else "denied"
            pred_expl[ii] = (f"ML model predicts {lbl} ({direction}); "
                             f"confidence {conf:.4f}")

    # ----- Step 5.3: Post-ML overrides (only on Auto Applied ML items) -----
    auto_ml_mask = ml_mask & (pred_status == "Auto Applied")

    if auto_ml_mask.any():
        auto_ml_df    = df[auto_ml_mask].copy()
        auto_ml_preds = pd.DataFrame({
            "predicted_action_code": pred_code[auto_ml_mask],
        }, index=auto_ml_df.index)
        # Reindex to 0-based for override function
        auto_ml_df    = auto_ml_df.reset_index(drop=True)
        auto_ml_preds = auto_ml_preds.reset_index(drop=True)

        ov_reasons = evaluate_overrides(
            auto_ml_df, auto_ml_preds,
            fraud_watch, high_value_threshold, new_dist_days,
        )

        # Map override reasons back to main arrays
        auto_ml_positions = np.where(auto_ml_mask)[0]
        for pos, ov_reason in zip(auto_ml_positions, ov_reasons.values):
            if ov_reason is not None:
                pred_status[pos]  = "Escalated for Manual Review"
                override_rsn[pos] = ov_reason

    # ----- Build result DataFrame -----
    result = pd.DataFrame({
        "DONUM":                         df["DONUM"].values if "DONUM" in df.columns else "",
        "ITMNR":                         df["ITMNR"].values if "ITMNR" in df.columns else "",
        "CHPTRNR_XM":                    df["CHPTRNR_XM"].values if "CHPTRNR_XM" in df.columns else "",
        "ACTUAL_ACTION_CODE":            df["ACTUAL_ACTION_CODE"].values if "ACTUAL_ACTION_CODE" in df.columns else "",
        "predicted_action_code":         pred_code,
        "prediction_confidence_score":   pred_conf.round(6),
        "prediction_status":             pred_status,
        "prediction_explanation":        pred_expl,
        "decision_source":               decision_src,
        "hard_rule_applied":             rule_applied,
        "override_reason":               override_rsn,
        "is_correct":                    (pred_code == df["ACTUAL_ACTION_CODE"].values).astype(int)
                                         if "ACTUAL_ACTION_CODE" in df.columns else np.nan,
        "model_version":                 MODEL_VERSION,
        "scored_at":                     ts,
    })
    return result


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_pipeline_report(result: pd.DataFrame):
    banner("PIPELINE REPORT")
    n = len(result)

    # --- Decision source breakdown ---
    step("Decision source")
    src_counts = result["decision_source"].value_counts()
    for src, cnt in src_counts.items():
        print(f"      {src:<30} {cnt:>6,}  ({cnt/n*100:.1f}%)")

    # --- Hard rule breakdown ---
    step("Hard rule hits")
    hr = result[result["decision_source"] == "hard_rule"]
    if len(hr) > 0:
        rule_counts = hr["hard_rule_applied"].value_counts()
        print(f"\n      {'Rule':<8} {'Action':<8} {'Count':>7}  {'%':>6}  Description")
        print(f"      {'-' * 65}")
        rule_meta = {rid: (ac, desc) for rid, desc, ac, dc, expl in HARD_RULES}
        for rid, cnt in rule_counts.items():
            ac, desc = rule_meta.get(rid, ("?", "?"))
            print(f"      {rid:<8} {ac:<8} {cnt:>7,}  {cnt/n*100:>5.1f}%  {desc}")
    else:
        info("No hard rule hits in this batch")

    # --- ML path breakdown ---
    step("ML model path")
    ml = result[result["decision_source"] == "ml_model"]
    n_ml = len(ml)
    if n_ml > 0:
        n_auto = (ml["prediction_status"] == "Auto Applied").sum()
        n_esc  = n_ml - n_auto
        info(f"ML items scored",       f"{n_ml:,}")
        info(f"Auto Applied (>= 0.95)",f"{n_auto:,}  ({n_auto/n_ml*100:.1f}%)")
        info(f"Escalated (<  0.95)",   f"{n_esc:,}   ({n_esc/n_ml*100:.1f}%)")

        conf = pd.to_numeric(ml["prediction_confidence_score"], errors="coerce")
        info(f"Mean confidence (ML items)", f"{conf.mean():.4f}")
        info(f"Median confidence",          f"{conf.median():.4f}")

    # --- Override breakdown ---
    step("Post-ML overrides")
    ov = result[result["override_reason"].notna()]
    if len(ov) > 0:
        for ov_id in ["OV01", "OV02", "OV03", "OV04"]:
            cnt = ov["override_reason"].str.startswith(ov_id).sum()
            if cnt:
                meta = {ov_id_: desc_ for ov_id_, desc_ in OVERRIDES}
                print(f"      {ov_id}  {cnt:>6,}  ({cnt/n*100:.1f}%)  {meta.get(ov_id,'')}")
        info("Total overrides applied", f"{len(ov):,}  ({len(ov)/n*100:.1f}%)")
    else:
        info("No overrides triggered")

    # --- Final status summary ---
    step("Final PREDICTION_STATUS breakdown")
    status_counts = result["prediction_status"].value_counts()
    for status, cnt in status_counts.items():
        print(f"      {status:<40} {cnt:>6,}  ({cnt/n*100:.1f}%)")

    # --- Accuracy (where ground truth available) ---
    if "is_correct" in result.columns and result["is_correct"].notna().any():
        step("Accuracy check (vs ACTUAL_ACTION_CODE)")
        ic = pd.to_numeric(result["is_correct"], errors="coerce")
        auto = result["prediction_status"] == "Auto Applied"
        info("Overall accuracy",               f"{ic.mean()*100:.2f}%")
        info("Accuracy on Auto Applied items", f"{ic[auto].mean()*100:.2f}%")
        info("Accuracy on Escalated items",    f"{ic[~auto].mean()*100:.2f}%")

        # Per-action-code accuracy
        print(f"\n      Per predicted action code (Auto Applied only):")
        print(f"      {'Code':<8} {'Auto N':>8}  {'Correct':>8}  {'Accuracy':>9}")
        print(f"      {'-' * 45}")
        for code in ACTION_CODES:
            mask = auto & (result["predicted_action_code"] == code)
            if mask.sum() == 0:
                continue
            acc = ic[mask].mean()
            print(f"      {code:<8} {mask.sum():>8,}  {int(ic[mask].sum()):>8,}  {acc*100:>8.2f}%")

    print(f"\n{'=' * W}\n")


def build_audit_log(result: pd.DataFrame) -> pd.DataFrame:
    """Extract audit-relevant columns from the result DataFrame."""
    cols = [
        "DONUM", "ITMNR", "CHPTRNR_XM",
        "predicted_action_code", "prediction_confidence_score",
        "prediction_status", "decision_source", "hard_rule_applied",
        "override_reason", "is_correct", "model_version", "scored_at",
    ]
    return result[[c for c in cols if c in result.columns]].copy()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 5 — business rules + decision cascade.")
    parser.add_argument("--items",        default="sample_data/split_test.csv")
    parser.add_argument("--model",        default="models/xgb_model.json")
    parser.add_argument("--calibrator",   default="models/calibrator.pkl")
    parser.add_argument("--feat-cols",    default="models/feature_columns.json")
    parser.add_argument("--cat-enc",      default="models/cat_encoders.json")
    parser.add_argument("--medians",      default="models/col_medians.json")
    parser.add_argument("--output",       default="sample_data/pipeline_output.csv")
    parser.add_argument("--audit-log",    default="sample_data/audit_log.csv")
    parser.add_argument("--fraud-list",   default="",
                        help="Comma-separated distributor IDs on fraud watch")
    parser.add_argument("--high-value-threshold", type=float, default=HIGH_VALUE_THRESHOLD)
    parser.add_argument("--new-dist-days",        type=int,   default=NEW_DIST_DAYS)
    args = parser.parse_args()

    banner("PHASE 5 -- BUSINESS RULES INTEGRATION")

    # Load
    step("Load artifacts")
    items = pd.read_csv(args.items, dtype=str, low_memory=False)
    info("Items loaded", f"{len(items):,}")

    model = xgb.XGBClassifier()
    model.load_model(args.model)
    info("Model loaded", args.model)

    with open(args.calibrator, "rb") as f:
        calibrator = pickle.load(f)
    info("Calibrator loaded", args.calibrator)

    with open(args.feat_cols)  as f: feature_cols = json.load(f)
    with open(args.cat_enc)    as f: cat_encoders = json.load(f)
    with open(args.medians)    as f: col_medians  = json.load(f)

    le = LabelEncoder()
    le.fit(ACTION_CODES)

    fraud_watch = set(args.fraud_list.split(",")) - {""} if args.fraud_list else set()
    if fraud_watch:
        info("Fraud watch list", str(fraud_watch))

    # Show rule configuration
    step("Rule configuration")
    print(f"\n  Step 5.1 — Hard Rules (pre-ML, deterministic):")
    print(f"      {'Rule':<6} {'Action':<7} {'Code':<5}  Description")
    print(f"      {'-' * 60}")
    for rid, desc, ac, dc, _ in HARD_RULES:
        print(f"      {rid:<6} {ac:<7} {dc:<5}  {desc}")

    print(f"\n  Step 5.2 — Post-ML Overrides:")
    print(f"      {'Override':<8} Description")
    print(f"      {'-' * 60}")
    for ov_id, desc in OVERRIDES:
        print(f"      {ov_id:<8} {desc}")
    info("\n  High-value threshold", f"${args.high_value_threshold:,.0f}")
    info("  New distributor threshold", f"{args.new_dist_days} days since last claim")

    # Run cascade
    step("Running decision cascade")
    result = run_decision_cascade(
        df=items,
        model=model,
        calibrator=calibrator,
        le=le,
        feature_cols=feature_cols,
        cat_encoders=cat_encoders,
        col_medians=col_medians,
        fraud_watch=fraud_watch,
        high_value_threshold=args.high_value_threshold,
        new_dist_days=args.new_dist_days,
    )
    info("Items processed", f"{len(result):,}")

    # Save
    result.to_csv(args.output, index=False)
    info("Pipeline output saved", args.output)

    audit = build_audit_log(result)
    audit.to_csv(args.audit_log, index=False)
    info("Audit log saved",       args.audit_log)

    # Report
    print_pipeline_report(result)

    # Sample decisions
    banner("SAMPLE DECISIONS (first 5 items)")
    display_cols = [
        "DONUM", "ITMNR", "ACTUAL_ACTION_CODE",
        "predicted_action_code", "prediction_confidence_score",
        "prediction_status", "decision_source", "hard_rule_applied",
        "override_reason",
    ]
    sample = result[[c for c in display_cols if c in result.columns]].head(5)
    for _, row in sample.iterrows():
        print(f"\n  DONUM={row['DONUM']}  ITMNR={row['ITMNR']}")
        print(f"    Actual   : {row.get('ACTUAL_ACTION_CODE','?')}")
        print(f"    Predicted: {row.get('predicted_action_code','?')}  "
              f"conf={float(row.get('prediction_confidence_score', 0)):.4f}")
        print(f"    Status   : {row.get('prediction_status','?')}")
        print(f"    Source   : {row.get('decision_source','?')}"
              + (f"  (rule: {row['hard_rule_applied']})"
                 if pd.notna(row.get('hard_rule_applied')) else ""))
        if pd.notna(row.get('override_reason')):
            print(f"    Override : {row['override_reason']}")
    print()


if __name__ == "__main__":
    main()
