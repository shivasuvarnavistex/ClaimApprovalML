"""
Phase 4 — Evaluation & Validation
Chargeback Claim Auto-Approval ML Model -- Medical Device Industry

Steps:
  4.1  Full metrics report
         - Per-class precision / recall / F1
         - Macro F1, weighted F1
         - Per-class AUC-ROC
         - Auto-apply rate, escalation rate, accuracy @ 0.95
         - Expected Calibration Error (ECE)
  4.2  Business validation
         - Confusion matrix in both item count AND dollar terms
         - $ correctly auto-approved vs. incorrectly auto-approved (over-pay risk)
         - $ correctly auto-denied  vs. incorrectly auto-denied  (under-pay risk)
  4.3  SHAP explainability
         - TreeExplainer SHAP values on test set
         - Top-3 feature drivers per item
         - Human-readable explanation string per item
         - Aggregate SHAP: which features drive approvals vs. denials most?

Input:
  sample_data/test_predictions.csv
  sample_data/split_test.csv          (features + final_claim_amount)
  models/xgb_model.json
  models/feature_columns.json
  models/cat_encoders.json
  models/col_medians.json

Output:
  sample_data/test_predictions_explained.csv    predictions + SHAP explanation per item
  sample_data/evaluation_report.json            all numeric metrics in JSON
  Evaluation report printed to stdout

Usage:
  python evaluate.py
  python evaluate.py --no-shap          skip SHAP (faster)
"""

import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    classification_report, roc_auc_score,
    f1_score, precision_score, recall_score, confusion_matrix,
)

warnings.filterwarnings("ignore")

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

LABEL_COL         = "ACTUAL_ACTION_CODE"
PRED_COL          = "predicted_action_code"
CONF_COL          = "prediction_confidence_score"
STATUS_COL        = "prediction_status"
ACTION_CODES      = ["AC01", "AC02", "AC03", "AC04", "AC05", "AC06", "AC07", "AC08"]
APPROVAL_CODES    = {"AC01", "AC02"}
DENIAL_CODES      = {"AC03", "AC04", "AC05", "AC06", "AC07", "AC08"}
CONFIDENCE_THRESHOLD = 0.95
ECE_N_BINS        = 10

CAT_COLS = ["product_group1"]

W = 68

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


def dollar(v: float) -> str:
    return f"${v:>14,.2f}"


def prepare_X(df: pd.DataFrame, feature_cols: list,
               cat_encoders: dict, col_medians: dict) -> np.ndarray:
    X = df[feature_cols].copy()
    for col in CAT_COLS:
        if col not in X.columns:
            continue
        encoder = cat_encoders.get(col, {})
        X[col] = X[col].fillna("__missing__").astype(str).map(encoder).fillna(-1)
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in X.columns:
        X[col] = X[col].fillna(col_medians.get(col, 0.0))
    return X.values


# ---------------------------------------------------------------------------
# Step 4.1 — Full metrics
# ---------------------------------------------------------------------------

def expected_calibration_error(y_true: np.ndarray, y_conf: np.ndarray,
                                n_bins: int = ECE_N_BINS) -> float:
    """
    ECE = sum_b (|B_b| / n) * |acc_b - conf_b|
    Lower is better. 0 = perfectly calibrated.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    ece  = 0.0
    n    = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask   = (y_conf >= lo) & (y_conf < hi)
        if mask.sum() == 0:
            continue
        acc  = y_true[mask].mean()
        conf = y_conf[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)
    return round(float(ece), 6)


def step_4_1_metrics(preds: pd.DataFrame) -> dict:
    banner("STEP 4.1 -- METRICS")
    n       = len(preds)
    y_true  = preds[LABEL_COL].values
    y_pred  = preds[PRED_COL].values
    y_conf  = preds[CONF_COL].astype(float).values
    is_auto = preds[STATUS_COL] == "Auto Applied"

    # --- Per-class report ---
    step("Per-class precision / recall / F1")
    print()
    print(classification_report(y_true, y_pred, labels=ACTION_CODES,
                                 target_names=ACTION_CODES, digits=4,
                                 zero_division=0))

    macro_f1    = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    info("Macro F1",    f"{macro_f1:.4f}")
    info("Weighted F1", f"{weighted_f1:.4f}")

    # --- Per-class AUC ---
    step("Per-class AUC-ROC (one-vs-rest)")
    prob_cols = [f"prob_{c}" for c in ACTION_CODES]
    y_prob    = preds[prob_cols].astype(float).values  # (n, 8)
    y_bin     = np.array([y_true == c for c in ACTION_CODES]).T.astype(int)
    per_auc   = {}
    try:
        aucs = roc_auc_score(y_bin, y_prob, multi_class="ovr", average=None,
                             labels=list(range(8)))
        print(f"\n      {'Code':<8} {'AUC':>7}  {'Bar'}")
        print(f"      {'-' * 40}")
        for code, auc in zip(ACTION_CODES, aucs):
            bar = "#" * int(auc * 20)
            print(f"      {code:<8} {auc:.4f}  {bar}")
            per_auc[code] = round(float(auc), 4)
        macro_auc = float(np.mean(aucs))
        info(f"\n  Macro AUC", f"{macro_auc:.4f}")
    except Exception as e:
        info(f"AUC skipped: {e}")
        macro_auc = None

    # --- Threshold analysis ---
    step("Confidence threshold analysis (threshold = 0.95)")
    n_auto   = is_auto.sum()
    n_esc    = n - n_auto
    correct  = (y_true == y_pred)
    auto_acc = correct[is_auto].mean() if n_auto > 0 else np.nan
    esc_acc  = correct[~is_auto].mean() if n_esc > 0 else np.nan

    print(f"\n      {'':30} {'Count':>7}  {'%':>6}  {'Accuracy':>9}")
    print(f"      {'-' * 60}")
    print(f"      {'Auto Applied (>= 0.95)':<30} {n_auto:>7,}  "
          f"{n_auto/n*100:>5.1f}%  {auto_acc*100:>8.2f}%")
    print(f"      {'Escalated (< 0.95)':<30} {n_esc:>7,}  "
          f"{n_esc/n*100:>5.1f}%  {esc_acc*100:>8.2f}%")
    print(f"      {'Total':<30} {n:>7,}  {'100.0%':>6}  {correct.mean()*100:>8.2f}%")

    # --- ECE ---
    step("Expected Calibration Error (ECE)")
    ece = expected_calibration_error(correct.astype(float), y_conf)

    print(f"\n      Confidence bins (lower = better calibration):")
    bins = np.linspace(0, 1, ECE_N_BINS + 1)
    print(f"      {'Bin range':<20} {'N':>6}  {'Accuracy':>9}  {'Avg conf':>9}  {'|Acc-Conf|':>10}")
    print(f"      {'-' * 60}")
    for i in range(ECE_N_BINS):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_conf >= lo) & (y_conf < hi)
        if mask.sum() == 0:
            continue
        acc_b  = correct[mask].mean()
        conf_b = y_conf[mask].mean()
        print(f"      [{lo:.1f} - {hi:.1f})       {mask.sum():>6,}  "
              f"{acc_b*100:>8.1f}%  {conf_b*100:>8.1f}%  {abs(acc_b-conf_b)*100:>9.2f}%")
    info(f"\n  ECE (weighted avg)", f"{ece:.4f}  (0 = perfect, 0.05 = acceptable)")

    metrics = {
        "macro_f1":    round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_auc":   round(macro_auc, 4) if macro_auc else None,
        "per_class_auc": per_auc,
        "auto_apply_rate":   round(n_auto / n, 4),
        "escalation_rate":   round(n_esc / n, 4),
        "accuracy_at_095":   round(float(auto_acc), 4) if not np.isnan(auto_acc) else None,
        "overall_accuracy":  round(float(correct.mean()), 4),
        "ece":               ece,
        "n_test":            n,
        "n_auto_applied":    int(n_auto),
        "n_escalated":       int(n_esc),
    }
    return metrics


# ---------------------------------------------------------------------------
# Step 4.2 — Business validation ($ terms)
# ---------------------------------------------------------------------------

def step_4_2_business(preds: pd.DataFrame, test_features: pd.DataFrame) -> dict:
    banner("STEP 4.2 -- BUSINESS VALIDATION ($)")

    # Join financial amount from features
    fin = test_features[["DONUM", "ITMNR", "final_claim_amount"]].copy()
    fin["DONUM"] = fin["DONUM"].astype(str).str.strip()
    fin["ITMNR"] = fin["ITMNR"].astype(str).str.strip()
    fin["final_claim_amount"] = pd.to_numeric(fin["final_claim_amount"], errors="coerce").fillna(0)

    p = preds.copy()
    p["DONUM"] = p["DONUM"].astype(str).str.strip()
    p["ITMNR"] = p["ITMNR"].astype(str).str.strip()
    p = p.merge(fin, on=["DONUM", "ITMNR"], how="left")
    p["final_claim_amount"] = p["final_claim_amount"].fillna(0)

    n         = len(p)
    total_amt = p["final_claim_amount"].sum()
    is_auto   = p[STATUS_COL] == "Auto Applied"
    correct   = p[LABEL_COL] == p[PRED_COL]

    step("Auto-applied items -- financial breakdown")

    auto_correct   = is_auto &  correct
    auto_incorrect = is_auto & ~correct
    esc_correct    = ~is_auto &  correct
    esc_incorrect  = ~is_auto & ~correct

    auto_correct_amt   = p.loc[auto_correct,   "final_claim_amount"].sum()
    auto_incorrect_amt = p.loc[auto_incorrect, "final_claim_amount"].sum()
    esc_correct_amt    = p.loc[esc_correct,    "final_claim_amount"].sum()
    esc_incorrect_amt  = p.loc[esc_incorrect,  "final_claim_amount"].sum()

    print(f"\n      {'Category':<45} {'Items':>7}  {'Amount':>16}")
    print(f"      {'-' * 72}")
    for label, mask, amt in [
        ("Auto Applied -- CORRECT (paid/denied rightly)", auto_correct,   auto_correct_amt),
        ("Auto Applied -- WRONG   (financial risk)",      auto_incorrect, auto_incorrect_amt),
        ("Escalated   -- CORRECT  (analyst confirms)",   esc_correct,    esc_correct_amt),
        ("Escalated   -- WRONG    (analyst corrects)",   esc_incorrect,  esc_incorrect_amt),
    ]:
        cnt = mask.sum()
        print(f"      {label:<45} {cnt:>7,}  {dollar(amt)}")

    print(f"\n      {'Total test items':<45} {n:>7,}  {dollar(total_amt)}")

    step("Approval vs. Denial breakdown ($ at risk per error type)")

    # True approvals (AC01/AC02) auto-applied as denials = under-pay risk
    true_approval  = p[LABEL_COL].isin(APPROVAL_CODES)
    pred_denial    = p[PRED_COL].isin(DENIAL_CODES)
    true_denial    = p[LABEL_COL].isin(DENIAL_CODES)
    pred_approval  = p[PRED_COL].isin(APPROVAL_CODES)

    wrong_deny_auto  = is_auto & true_approval & pred_denial    # should pay, auto-denied
    wrong_pay_auto   = is_auto & true_denial   & pred_approval  # should deny, auto-approved

    wda_amt = p.loc[wrong_deny_auto, "final_claim_amount"].sum()
    wpa_amt = p.loc[wrong_pay_auto,  "final_claim_amount"].sum()

    print(f"\n      Over-pay risk  (auto-approved what should be denied):")
    print(f"        Items:  {wrong_pay_auto.sum():,}    Amount: {dollar(wpa_amt)}")
    print(f"\n      Under-pay risk (auto-denied what should be approved):")
    print(f"        Items:  {wrong_deny_auto.sum():,}    Amount: {dollar(wda_amt)}")

    step("$ Confusion matrix (rows = true, columns = predicted) [approval / denial grouped]")

    groups = {
        "Approve (AC01-02)": APPROVAL_CODES,
        "Deny    (AC03-08)": DENIAL_CODES,
    }
    group_names = list(groups.keys())

    def group_of(code_series):
        return code_series.apply(
            lambda c: "Approve (AC01-02)" if c in APPROVAL_CODES else "Deny    (AC03-08)"
        )

    p["_true_grp"] = group_of(p[LABEL_COL])
    p["_pred_grp"] = group_of(p[PRED_COL])

    print(f"\n      -- Item count --")
    print(f"      {'True \\ Predicted':<25} {'Approve':>10}  {'Deny':>10}")
    print(f"      {'-' * 50}")
    for tg in group_names:
        row_mask = p["_true_grp"] == tg
        for pg in group_names:
            cnt = (row_mask & (p["_pred_grp"] == pg)).sum()
        counts = [(row_mask & (p["_pred_grp"] == pg)).sum() for pg in group_names]
        print(f"      {tg:<25} {counts[0]:>10,}  {counts[1]:>10,}")

    print(f"\n      -- Dollar amount --")
    print(f"      {'True \\ Predicted':<25} {'Approve':>16}  {'Deny':>16}")
    print(f"      {'-' * 62}")
    for tg in group_names:
        row_mask = p["_true_grp"] == tg
        amts = [p.loc[row_mask & (p["_pred_grp"] == pg), "final_claim_amount"].sum()
                for pg in group_names]
        print(f"      {tg:<25} {dollar(amts[0])}  {dollar(amts[1])}")

    fin_metrics = {
        "total_test_amount":            round(float(total_amt), 2),
        "auto_correct_amount":          round(float(auto_correct_amt), 2),
        "auto_incorrect_amount":        round(float(auto_incorrect_amt), 2),
        "over_pay_risk_amount":         round(float(wpa_amt), 2),
        "under_pay_risk_amount":        round(float(wda_amt), 2),
        "auto_incorrect_items":         int(auto_incorrect.sum()),
        "wrong_pay_auto_items":         int(wrong_pay_auto.sum()),
        "wrong_deny_auto_items":        int(wrong_deny_auto.sum()),
    }
    return fin_metrics


# ---------------------------------------------------------------------------
# Step 4.3 — SHAP explainability
# ---------------------------------------------------------------------------

FEATURE_LABELS = {
    "agreement_determined":           "Agreement resolved by system",
    "agreement_provided_matches_det": "Distributor agreement ID matches",
    "agreement_was_overridden":       "Agreement manually corrected",
    "final_agreement_set":            "Final agreement set",
    "product_determined":             "Product identified by system",
    "product_was_overridden":         "Product manually corrected",
    "partner2_cleansing_complete":    "Sold-to customer fully cleansed",
    "partner2_resolved":              "Sold-to customer resolved",
    "partner3_cleansing_complete":    "Ship-to customer fully cleansed",
    "partner_name_similarity":        "Customer name similarity score",
    "uom_determined":                 "Unit of measure resolved",
    "uom_provided_matches_det":       "Distributor UOM matches system",
    "variance_within_tolerance":      "Variance within tolerance",
    "variance_pct":                   "Variance as % of claim amount",
    "auto_adjustment_applied":        "Auto-adjustment applied",
    "submitted_contract_price_matches":"Submitted price matches contract",
    "accepted_amount_status":         "Item accepted by system",
    "days_invoice_to_claim":          "Days from invoice to claim",
    "within_claim_window":            "Filed within claim window",
    "is_resubmission":                "Re-submitted item",
    "dispute_code_count":             "Number of dispute codes",
    "has_contract_dispute":           "Contract dispute code present",
    "has_product_dispute":            "Product dispute code present",
    "has_customer_dispute":           "Customer dispute code present",
    "has_price_dispute":              "Price dispute code present",
    "has_date_dispute":               "Date dispute code present",
    "has_duplicate_flag":             "Duplicate flag (YY) present",
    "distributor_approval_rate":      "Distributor historical approval rate",
}


def shap_explanation_text(top_features: list, pred_code: str) -> str:
    """Generate a short human-readable explanation from top SHAP features."""
    is_approval = pred_code in APPROVAL_CODES
    direction   = "Approved" if is_approval else "Denied"
    parts = []
    for feat, shap_val in top_features[:3]:
        label = FEATURE_LABELS.get(feat, feat.replace("_", " "))
        sign  = "supports" if shap_val > 0 else "reduces"
        parts.append(f"{label} ({sign} {direction.lower()})")
    return f"Predicted {pred_code}: " + "; ".join(parts)


def step_4_3_shap(test_features: pd.DataFrame, feature_cols: list,
                   cat_encoders: dict, col_medians: dict,
                   model: xgb.XGBClassifier,
                   preds: pd.DataFrame) -> pd.DataFrame:
    banner("STEP 4.3 -- SHAP EXPLAINABILITY")

    try:
        import shap
    except ImportError:
        print("  shap not installed -- skipping  (pip install shap)")
        return preds

    step("Computing SHAP values (TreeExplainer)")
    X = prepare_X(test_features, feature_cols, cat_encoders, col_medians)

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    # shap_values: shape (n_samples, n_features, n_classes) for multi-class XGBoost

    # For each item, take SHAP values for the predicted class
    pred_int = np.array([ACTION_CODES.index(c) for c in preds[PRED_COL]])

    # shap_values may be list of arrays (one per class) or 3D array
    if isinstance(shap_values, list):
        # list of (n, f) arrays, one per class
        shap_array = np.stack(shap_values, axis=2)   # (n, f, k)
    else:
        shap_array = shap_values   # (n, f, k) or (n, f)

    n = len(pred_int)
    top_feats_list   = []
    explanation_list = []

    print(f"      Processing {n:,} items...")
    for i in range(n):
        cls_idx = pred_int[i]
        if shap_array.ndim == 3:
            sv = shap_array[i, :, cls_idx]
        else:
            sv = shap_array[i, :]

        # Top-3 by absolute SHAP value
        top_idx = np.argsort(np.abs(sv))[::-1][:3]
        top_feats = [(feature_cols[j], float(sv[j])) for j in top_idx]
        top_feats_list.append(top_feats)

        explanation_list.append(
            shap_explanation_text(top_feats, preds[PRED_COL].iloc[i])
        )

    info("SHAP values computed", f"{n:,} items")

    # --- Aggregate SHAP: mean |SHAP| per feature across all items ---
    step("Aggregate SHAP: top features by mean absolute impact")
    if shap_array.ndim == 3:
        mean_abs_shap = np.abs(shap_array).mean(axis=(0, 2))  # (n_features,)
    else:
        mean_abs_shap = np.abs(shap_array).mean(axis=0)

    top20_idx = np.argsort(mean_abs_shap)[::-1][:20]
    print(f"\n      {'Rank':<5} {'Feature':<45} {'Mean |SHAP|':>12}")
    print(f"      {'-' * 65}")
    for rank, idx in enumerate(top20_idx, 1):
        bar = "#" * int(mean_abs_shap[idx] / mean_abs_shap[top20_idx[0]] * 20)
        print(f"      {rank:<5} {feature_cols[idx]:<45} {mean_abs_shap[idx]:>12.4f}  {bar}")

    # --- SHAP by feature group ---
    step("SHAP impact by feature group")
    groups = {
        "Agreement":    [i for i, f in enumerate(feature_cols) if "agreement" in f or "agrmt" in f.lower()],
        "Product":      [i for i, f in enumerate(feature_cols) if "product" in f],
        "Partner":      [i for i, f in enumerate(feature_cols) if "partner" in f],
        "UOM":          [i for i, f in enumerate(feature_cols) if "uom" in f],
        "Pricing":      [i for i, f in enumerate(feature_cols) if any(k in f for k in ["variance", "price", "amount", "wac", "adjustment", "claim_amount", "is_sale"])],
        "Date":         [i for i, f in enumerate(feature_cols) if any(k in f for k in ["days", "date", "window", "period", "resubmission"])],
        "Dispute codes":[i for i, f in enumerate(feature_cols) if f.startswith("dc_") or "dispute" in f],
        "Distributor":  [i for i, f in enumerate(feature_cols) if "distributor" in f or "since_last" in f],
    }
    print(f"\n      {'Group':<20} {'Mean |SHAP|':>12}  {'Bar'}")
    print(f"      {'-' * 50}")
    group_shap = {}
    for gname, idxs in groups.items():
        if not idxs:
            continue
        if shap_array.ndim == 3:
            g_shap = np.abs(shap_array[:, idxs, :]).mean()
        else:
            g_shap = np.abs(shap_array[:, idxs]).mean()
        group_shap[gname] = float(g_shap)

    max_gs = max(group_shap.values()) if group_shap else 1
    for gname, gs in sorted(group_shap.items(), key=lambda x: -x[1]):
        bar = "#" * int(gs / max_gs * 20)
        print(f"      {gname:<20} {gs:>12.4f}  {bar}")

    # --- Attach explanation to predictions ---
    preds = preds.copy()
    preds["shap_top1_feature"]   = [t[0][0] if t else "" for t in top_feats_list]
    preds["shap_top2_feature"]   = [t[1][0] if len(t) > 1 else "" for t in top_feats_list]
    preds["shap_top3_feature"]   = [t[2][0] if len(t) > 2 else "" for t in top_feats_list]
    preds["shap_top1_value"]     = [round(t[0][1], 4) if t else np.nan for t in top_feats_list]
    preds["shap_top2_value"]     = [round(t[1][1], 4) if len(t) > 1 else np.nan for t in top_feats_list]
    preds["shap_top3_value"]     = [round(t[2][1], 4) if len(t) > 2 else np.nan for t in top_feats_list]
    preds["prediction_explanation"] = explanation_list

    return preds


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 4 evaluation.")
    parser.add_argument("--predictions", default="sample_data/test_predictions.csv")
    parser.add_argument("--test-features",default="sample_data/split_test.csv")
    parser.add_argument("--model",       default="models/xgb_model.json")
    parser.add_argument("--feat-cols",   default="models/feature_columns.json")
    parser.add_argument("--cat-enc",     default="models/cat_encoders.json")
    parser.add_argument("--medians",     default="models/col_medians.json")
    parser.add_argument("--out",         default="sample_data/test_predictions_explained.csv")
    parser.add_argument("--report-out",  default="sample_data/evaluation_report.json")
    parser.add_argument("--no-shap",     action="store_true")
    args = parser.parse_args()

    banner("PHASE 4 -- EVALUATION & VALIDATION")

    # Load
    print(f"\n  Loading artifacts...")
    preds        = pd.read_csv(args.predictions,    dtype=str,  low_memory=False)
    test_feats   = pd.read_csv(args.test_features,  dtype=str,  low_memory=False)

    with open(args.feat_cols)  as f: feature_cols = json.load(f)
    with open(args.cat_enc)    as f: cat_encoders = json.load(f)
    with open(args.medians)    as f: col_medians  = json.load(f)

    model = xgb.XGBClassifier()
    model.load_model(args.model)

    # Coerce numeric prediction columns
    preds[CONF_COL] = pd.to_numeric(preds[CONF_COL], errors="coerce")
    for c in ACTION_CODES:
        preds[f"prob_{c}"] = pd.to_numeric(preds[f"prob_{c}"], errors="coerce")

    # Set LABEL_COL alias on preds (actual_action_code -> ACTUAL_ACTION_CODE)
    if "actual_action_code" in preds.columns and LABEL_COL not in preds.columns:
        preds = preds.rename(columns={"actual_action_code": LABEL_COL})

    print(f"    Test predictions  : {len(preds):,} rows")
    print(f"    Test features     : {len(test_feats):,} rows")
    print(f"    Feature columns   : {len(feature_cols)}")

    # Step 4.1
    metrics = step_4_1_metrics(preds)

    # Step 4.2
    fin_metrics = step_4_2_business(preds, test_feats)

    # Step 4.3
    if not args.no_shap:
        preds = step_4_3_shap(test_feats, feature_cols, cat_encoders,
                               col_medians, model, preds)
    else:
        step("4.3  SHAP skipped (--no-shap)")

    # Save predictions with explanations
    preds.to_csv(args.out, index=False)
    print(f"\n  Explained predictions saved -> {args.out}")

    # Save evaluation report JSON
    report = {**metrics, **fin_metrics}
    with open(args.report_out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Evaluation report saved    -> {args.report_out}")

    # Final summary
    banner("EVALUATION SUMMARY")
    print(f"\n  Model performance:")
    info("Macro F1",             f"{metrics['macro_f1']:.4f}")
    info("Macro AUC",            f"{metrics['macro_auc']:.4f}" if metrics['macro_auc'] else "N/A")
    info("Expected Calibration Error (ECE)",  f"{metrics['ece']:.4f}")
    print(f"\n  Operational metrics (test set):")
    info("Auto Applied rate",    f"{metrics['auto_apply_rate']*100:.1f}%")
    info("Escalation rate",      f"{metrics['escalation_rate']*100:.1f}%")
    info("Accuracy @ Auto Apply",f"{metrics['accuracy_at_095']*100:.2f}%")
    print(f"\n  Financial risk:")
    info("Total $ in test set",  dollar(fin_metrics['total_test_amount']))
    info("$ at over-pay risk (auto-approved incorrectly)",
         dollar(fin_metrics['over_pay_risk_amount']))
    info("$ at under-pay risk (auto-denied incorrectly)",
         dollar(fin_metrics['under_pay_risk_amount']))
    print(f"\n{'=' * W}\n")


if __name__ == "__main__":
    main()
