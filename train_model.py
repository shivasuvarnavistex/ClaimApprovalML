"""
Step 3.2 / 3.3 / 3.4 - Model Training Pipeline
Chargeback Claim Auto-Approval ML Model -- Medical Device Industry

Pipeline:
  1  Prepare feature matrix (encode categoricals, impute, align columns)
  2  5-fold stratified cross-validation on training set
  3  Optuna hyperparameter tuning (--tune flag; default: best known params)
  4  Final model fit on full training set with class weights
  5  Platt scaling probability calibration (CalibratedClassifierCV)
  6  Evaluate on validation set (per-class precision/recall/F1 + AUC)
  7  Apply 95% confidence threshold  --> PREDICTION_STATUS
  8  Evaluate on test set (held-out final numbers)
  9  Save model artifacts to models/

Input:
  sample_data/split_train.csv
  sample_data/split_val.csv
  sample_data/split_test.csv
  sample_data/class_weights.json

Output:
  models/xgb_model.json               trained XGBoost model
  models/calibrator.pkl               fitted probability calibrator
  models/feature_columns.json         ordered feature list used at training
  models/label_encoder.json           label -> int mapping
  sample_data/val_predictions.csv     val set with predictions + PREDICTION_STATUS
  sample_data/test_predictions.csv    test set with predictions + PREDICTION_STATUS
  Training report printed to stdout

Usage:
  python train_model.py
  python train_model.py --tune          run Optuna tuning (adds ~5-10 min)
  python train_model.py --no-calib      skip probability calibration
  python train_model.py --use-smote     train on SMOTE-resampled set instead of weighted
"""

import argparse
import json
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, roc_auc_score,
    confusion_matrix, f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from model_utils import PlattCalibrator

warnings.filterwarnings("ignore", category=UserWarning)

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

LABEL_COL     = "ACTUAL_ACTION_CODE"
ACTION_CODES  = ["AC01", "AC02", "AC03", "AC04", "AC05", "AC06", "AC07", "AC08"]
CONFIDENCE_THRESHOLD = 0.95

# Columns excluded from feature matrix
NON_FEATURE_COLS = [
    "DONUM", "ITMNR", "CHPTRNR_XM", "SUBBRANCH_XM",
    "ACTUAL_ACTION_CODE", "claim_date_sort",
]

# Categorical column that requires label-encoding
CAT_COLS = ["product_group1"]

# Default XGBoost hyperparameters (well-tuned for multi-class chargeback data)
DEFAULT_PARAMS = {
    "objective":        "multi:softprob",
    "num_class":        8,
    "n_estimators":     500,
    "max_depth":        6,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "eval_metric":      "mlogloss",
    "use_label_encoder":False,
    "random_state":     42,
    "n_jobs":           -1,
    "verbosity":        0,
}

W = 64

# PlattCalibrator imported from model_utils (shared with inference scripts)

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
# Feature preparation
# ---------------------------------------------------------------------------

def prepare_features(df: pd.DataFrame,
                     feature_cols: list,
                     cat_encoders: dict,
                     col_medians: dict,
                     fit: bool = False) -> np.ndarray:
    """
    Given a DataFrame and an ordered feature column list:
    - Label-encode categoricals (fit if fit=True, else transform)
    - Coerce all columns to float
    - Fill NaN with training medians
    Returns numpy array of shape (n_rows, n_features).
    """
    X = df[feature_cols].copy()

    for col in CAT_COLS:
        if col not in X.columns:
            continue
        if fit:
            cats = X[col].fillna("__missing__").astype(str).unique().tolist()
            encoder = {v: i for i, v in enumerate(sorted(cats))}
            cat_encoders[col] = encoder
        else:
            encoder = cat_encoders.get(col, {})
        X[col] = X[col].fillna("__missing__").astype(str).map(encoder).fillna(-1)

    # Coerce to float
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    if fit:
        for col in X.columns:
            col_medians[col] = float(X[col].median()) if X[col].notna().any() else 0.0

    for col in X.columns:
        X[col] = X[col].fillna(col_medians.get(col, 0.0))

    return X.values


def get_feature_cols(train: pd.DataFrame) -> list:
    """Return ordered list of feature columns (excludes IDs, label, date)."""
    return [c for c in train.columns if c not in NON_FEATURE_COLS]


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def run_cross_val(X: np.ndarray, y: np.ndarray,
                  weights: np.ndarray, params: dict) -> None:
    step("2  5-fold stratified cross-validation")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_f1s = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        model = xgb.XGBClassifier(**params)
        model.fit(
            X[tr_idx], y[tr_idx],
            sample_weight=weights[tr_idx],
            eval_set=[(X[va_idx], y[va_idx])],
            verbose=False,
        )
        preds = model.predict(X[va_idx])
        f1 = f1_score(y[va_idx], preds, average="macro")
        fold_f1s.append(f1)
        print(f"      Fold {fold}  macro F1 = {f1:.4f}")

    mean_f1 = np.mean(fold_f1s)
    std_f1  = np.std(fold_f1s)
    print(f"\n      CV macro F1 = {mean_f1:.4f}  (+/- {std_f1:.4f})")


# ---------------------------------------------------------------------------
# Optuna tuning
# ---------------------------------------------------------------------------

def tune_hyperparams(X: np.ndarray, y: np.ndarray,
                     weights: np.ndarray, n_trials: int = 30) -> dict:
    step("3  Optuna hyperparameter tuning")
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            "objective":        "multi:softprob",
            "num_class":        8,
            "n_estimators":     trial.suggest_int("n_estimators", 200, 800),
            "max_depth":        trial.suggest_int("max_depth", 3, 8),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "use_label_encoder":False,
            "eval_metric":      "mlogloss",
            "random_state":     42,
            "n_jobs":           -1,
            "verbosity":        0,
        }
        fold_scores = []
        for tr_idx, va_idx in skf.split(X, y):
            m = xgb.XGBClassifier(**params)
            m.fit(X[tr_idx], y[tr_idx], sample_weight=weights[tr_idx], verbose=False)
            preds = m.predict(X[va_idx])
            fold_scores.append(f1_score(y[va_idx], preds, average="macro"))
        return np.mean(fold_scores)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    best.update({
        "objective": "multi:softprob", "num_class": 8,
        "use_label_encoder": False, "eval_metric": "mlogloss",
        "random_state": 42, "n_jobs": -1, "verbosity": 0,
    })
    print(f"      Best trial macro F1 : {study.best_value:.4f}")
    print(f"      Best params         : {study.best_params}")
    return best


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model, calibrator, X: np.ndarray, y_true_int: np.ndarray,
             le: LabelEncoder, split_name: str) -> pd.DataFrame:
    step(f"Evaluate on {split_name} set")

    # Raw model probs -> calibrated probs
    probs_raw  = model.predict_proba(X)            # (n, 8)
    probs_cal  = calibrator.predict_proba(X)       # (n, 8)

    pred_int   = np.argmax(probs_cal, axis=1)
    pred_label = le.inverse_transform(pred_int)
    conf_score = probs_cal.max(axis=1)

    true_label = le.inverse_transform(y_true_int)

    # Per-class report
    print(f"\n  Classification Report ({split_name}):")
    print(classification_report(true_label, pred_label, labels=ACTION_CODES,
                                 target_names=ACTION_CODES, digits=4, zero_division=0))

    # Macro F1
    macro_f1 = f1_score(true_label, pred_label, average="macro", zero_division=0)
    info(f"  Macro F1", f"{macro_f1:.4f}")

    # Per-class AUC (one-vs-rest)
    y_bin = np.zeros((len(y_true_int), 8))
    for i, code in enumerate(ACTION_CODES):
        y_bin[:, i] = (le.inverse_transform(y_true_int) == code).astype(int)
    try:
        auc_scores = roc_auc_score(y_bin, probs_cal, multi_class="ovr",
                                   average=None, labels=list(range(8)))
        print(f"\n  Per-class AUC-ROC ({split_name}):")
        for code, auc in zip(ACTION_CODES, auc_scores):
            bar = "#" * int(auc * 20)
            print(f"      {code}   {auc:.4f}  {bar}")
        info(f"  Macro AUC", f"{np.mean(auc_scores):.4f}")
    except Exception as e:
        info(f"  AUC skipped: {e}")

    # Confidence threshold analysis
    auto_mask   = conf_score >= CONFIDENCE_THRESHOLD
    n_auto      = auto_mask.sum()
    n_total     = len(y_true_int)
    n_escalated = n_total - n_auto

    auto_correct = (pred_label[auto_mask] == true_label[auto_mask]).sum() if n_auto > 0 else 0

    print(f"\n  Confidence Threshold ({CONFIDENCE_THRESHOLD}) -- {split_name}:")
    print(f"      Auto Applied          : {n_auto:>6,}  ({n_auto/n_total*100:.1f}%)")
    print(f"      Escalated for Review  : {n_escalated:>6,}  ({n_escalated/n_total*100:.1f}%)")
    if n_auto > 0:
        print(f"      Accuracy @ Auto Apply : {auto_correct/n_auto*100:.2f}%  "
              f"({auto_correct:,} / {n_auto:,} correct)")

    # Build predictions DataFrame
    df_preds = pd.DataFrame({
        "predicted_action_code":       pred_label,
        "prediction_confidence_score": conf_score.round(6),
        "prediction_status": np.where(auto_mask, "Auto Applied",
                                      "Escalated for Manual Review"),
        "actual_action_code":          true_label,
        "is_correct":                  (pred_label == true_label).astype(int),
    })
    # Add per-class probability columns
    for i, code in enumerate(ACTION_CODES):
        df_preds[f"prob_{code}"] = probs_cal[:, i].round(6)

    return df_preds


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train XGBoost model Steps 3.2-3.4.")
    parser.add_argument("--train",     default="sample_data/split_train.csv")
    parser.add_argument("--val",       default="sample_data/split_val.csv")
    parser.add_argument("--test",      default="sample_data/split_test.csv")
    parser.add_argument("--weights",   default="sample_data/class_weights.json")
    parser.add_argument("--use-smote", action="store_true",
                        help="Train on SMOTE-resampled set instead of class weights")
    parser.add_argument("--tune",      action="store_true",
                        help="Run Optuna hyperparameter tuning")
    parser.add_argument("--tune-trials", type=int, default=30)
    parser.add_argument("--no-calib",  action="store_true",
                        help="Skip Platt scaling calibration")
    parser.add_argument("--val-out",   default="sample_data/val_predictions.csv")
    parser.add_argument("--test-out",  default="sample_data/test_predictions.csv")
    args = parser.parse_args()

    banner("STEP 3.2 / 3.3 / 3.4 -- MODEL TRAINING PIPELINE")

    # ------------------------------------------------------------------
    # Step 1 -- Load data
    # ------------------------------------------------------------------
    step("1  Load splits")
    if args.use_smote:
        train_path = "sample_data/split_train_resampled.csv"
        print(f"      Using SMOTE-resampled training set")
    else:
        train_path = args.train

    train = pd.read_csv(train_path,  dtype=str, low_memory=False)
    val   = pd.read_csv(args.val,    dtype=str, low_memory=False)
    test  = pd.read_csv(args.test,   dtype=str, low_memory=False)

    info("Train rows", f"{len(train):,}")
    info("Val   rows", f"{len(val):,}")
    info("Test  rows", f"{len(test):,}")

    with open(args.weights) as f:
        class_weights = json.load(f)

    # ------------------------------------------------------------------
    # Step 1b -- Build feature matrix
    # ------------------------------------------------------------------
    feature_cols = get_feature_cols(train)
    info("Feature columns", len(feature_cols))

    # Label encoder: AC01..AC08 -> 0..7
    le = LabelEncoder()
    le.fit(ACTION_CODES)
    y_train = le.transform(train[LABEL_COL])
    y_val   = le.transform(val[LABEL_COL])
    y_test  = le.transform(test[LABEL_COL])

    cat_encoders = {}
    col_medians  = {}

    X_train = prepare_features(train, feature_cols, cat_encoders, col_medians, fit=True)
    X_val   = prepare_features(val,   feature_cols, cat_encoders, col_medians, fit=False)
    X_test  = prepare_features(test,  feature_cols, cat_encoders, col_medians, fit=False)

    info("X_train shape", str(X_train.shape))

    # Sample weights from class weights
    if not args.use_smote:
        sample_weights = np.array([class_weights[c] for c in train[LABEL_COL]])
    else:
        sample_weights = np.ones(len(train))   # SMOTE already balanced

    # ------------------------------------------------------------------
    # Step 2 -- Cross-validation
    # ------------------------------------------------------------------
    cv_params = DEFAULT_PARAMS.copy()
    run_cross_val(X_train, y_train, sample_weights, cv_params)

    # ------------------------------------------------------------------
    # Step 3 -- Optional Optuna tuning
    # ------------------------------------------------------------------
    if args.tune:
        best_params = tune_hyperparams(X_train, y_train, sample_weights,
                                        n_trials=args.tune_trials)
    else:
        best_params = DEFAULT_PARAMS.copy()
        step("3  Hyperparameter tuning -- skipped (using defaults, pass --tune to enable)")

    # ------------------------------------------------------------------
    # Step 4 -- Final model fit
    # ------------------------------------------------------------------
    step("4  Final model fit (full training set)")
    model = xgb.XGBClassifier(**best_params)
    model.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    val_pred_raw   = model.predict(X_val)
    val_f1_uncalib = f1_score(y_val, val_pred_raw, average="macro", zero_division=0)
    info("Val macro F1 (uncalibrated)", f"{val_f1_uncalib:.4f}")

    # Top-10 feature importances
    importances = model.feature_importances_
    top10_idx   = np.argsort(importances)[::-1][:10]
    print(f"\n      Top-10 feature importances:")
    for rank, idx in enumerate(top10_idx, 1):
        print(f"        {rank:>2}. {feature_cols[idx]:<45} {importances[idx]:.4f}")

    # ------------------------------------------------------------------
    # Step 5 -- Probability calibration (Platt scaling on val set)
    # ------------------------------------------------------------------
    if not args.no_calib:
        step("5  Probability calibration (Platt scaling on val set)")
        calibrator = PlattCalibrator(model)
        calibrator.fit(X_val, y_val)
        info("Calibration fitted on val set", f"{len(X_val):,} rows")
    else:
        step("5  Calibration skipped (--no-calib)")
        # Use PlattCalibrator with identity LR (no calibration, just pass-through)
        calibrator = PlattCalibrator(model)
        calibrator.lr = None  # will use base model directly
        calibrator.predict_proba = lambda X: model.predict_proba(X)

    # ------------------------------------------------------------------
    # Step 6 -- Evaluate on val set
    # ------------------------------------------------------------------
    banner("EVALUATION")
    val_preds  = evaluate(model, calibrator, X_val,  y_val,  le, "Validation")

    # ------------------------------------------------------------------
    # Step 7/8 -- Evaluate on test set
    # ------------------------------------------------------------------
    test_preds = evaluate(model, calibrator, X_test, y_test, le, "Test")

    # ------------------------------------------------------------------
    # Save predictions
    # ------------------------------------------------------------------
    # Attach ID columns back
    for df_split, df_pred, path in [
        (val,  val_preds,  args.val_out),
        (test, test_preds, args.test_out),
    ]:
        id_cols_present = [c for c in ["DONUM", "ITMNR", "CHPTRNR_XM"] if c in df_split.columns]
        combined = pd.concat([
            df_split[id_cols_present].reset_index(drop=True),
            df_pred.reset_index(drop=True)
        ], axis=1)
        combined.to_csv(path, index=False)
        print(f"\n  Predictions saved -> {path}")

    # ------------------------------------------------------------------
    # Save model artifacts
    # ------------------------------------------------------------------
    step("Save model artifacts")

    model.save_model("models/xgb_model.json")
    info("XGBoost model", "models/xgb_model.json")

    if not args.no_calib:
        with open("models/calibrator.pkl", "wb") as f:
            pickle.dump(calibrator, f)
        info("Calibrator", "models/calibrator.pkl")

    with open("models/feature_columns.json", "w") as f:
        json.dump(feature_cols, f, indent=2)
    info("Feature columns", "models/feature_columns.json")

    with open("models/label_encoder.json", "w") as f:
        json.dump({"classes": list(le.classes_),
                   "mapping": {c: int(i) for i, c in enumerate(le.classes_)}}, f, indent=2)
    info("Label encoder", "models/label_encoder.json")

    with open("models/cat_encoders.json", "w") as f:
        json.dump(cat_encoders, f, indent=2)
    info("Cat encoders", "models/cat_encoders.json")

    with open("models/col_medians.json", "w") as f:
        json.dump(col_medians, f, indent=2)
    info("Column medians (imputation)", "models/col_medians.json")

    # Confusion matrix on test set
    banner("CONFUSION MATRIX (Test Set)")
    test_true = test_preds["actual_action_code"].values
    test_pred = test_preds["predicted_action_code"].values
    cm = confusion_matrix(test_true, test_pred, labels=ACTION_CODES)
    header = "         " + "  ".join(f"{c:>5}" for c in ACTION_CODES)
    print(f"\n  {header}")
    print(f"  {'-' * len(header)}")
    for i, code in enumerate(ACTION_CODES):
        row = "  ".join(f"{v:>5}" for v in cm[i])
        print(f"  {code} (true) | {row}")

    print(f"\n  Rows = true class,  Columns = predicted class")

    banner("TRAINING COMPLETE")
    auto_rate  = (test_preds["prediction_status"] == "Auto Applied").mean()
    esc_rate   = 1 - auto_rate
    auto_acc   = test_preds.loc[
        test_preds["prediction_status"] == "Auto Applied", "is_correct"
    ].mean()
    print(f"\n  Test set summary:")
    print(f"      Auto Applied rate           : {auto_rate*100:.1f}%")
    print(f"      Escalated for Review rate   : {esc_rate*100:.1f}%")
    print(f"      Accuracy @ Auto Apply       : {auto_acc*100:.2f}%")
    print(f"\n  Artifacts in models/")
    print(f"{'=' * W}\n")


if __name__ == "__main__":
    main()
