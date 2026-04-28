"""
Phase 6 — Deployment
Chargeback Claim Auto-Approval ML Model -- Medical Device Industry

FastAPI scoring service implementing Step 6.1 (API Design) and Step 6.3 (Architecture).

Endpoint:
  POST /api/v1/claims/score
  GET  /api/v1/health
  GET  /api/v1/model/info

Decision cascade (same as business_rules.py):
  [Hard Rule Check]  →  [ML Scoring]  →  [Post-ML Override]  →  [Audit Log]

Feature engineering is performed inline from raw claim fields — the caller
does NOT need to pre-compute features.  Only the distributor historical
rates are loaded from a pre-built lookup table (models/dist_history.csv)
so the API does not need access to historical training data at runtime.

Usage:
  python api.py                        starts server on http://localhost:8000
  python api.py --host 0.0.0.0 --port 8000

Interactive docs:  http://localhost:8000/docs
"""

import argparse
import json
import logging
import pickle
import sys
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import uvicorn
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sklearn.preprocessing import LabelEncoder

from model_utils import PlattCalibrator  # noqa: F401 — needed for pickle

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_VERSION        = "xgb-v1.0"
ACTION_CODES         = ["AC01", "AC02", "AC03", "AC04", "AC05", "AC06", "AC07", "AC08"]
APPROVAL_CODES       = {"AC01", "AC02"}
CONFIDENCE_THRESHOLD = 0.95
HIGH_VALUE_THRESHOLD = 50_000.0
NEW_DIST_DAYS        = 180
CLAIM_WINDOW_DAYS    = 365

ALL_DISPUTE_CODES = sorted([
    "AA", "BB", "CC", "DD", "EE", "FF", "GG", "HH", "II", "JJ",
    "KK", "LL", "MM", "NN", "OO", "PP", "QQ", "RR", "SS", "TA",
    "UU", "VV", "WW", "XD", "XP", "YY",
    "A2", "A3", "A5", "CT", "ID", "NR", "PB", "QP", "RI",
])

DISPUTE_GROUPS = {
    "has_contract_dispute":    {"AA", "BB", "CC", "DD"},
    "has_product_dispute":     {"KK", "LL", "MM", "NN"},
    "has_customer_dispute":    {"FF", "GG", "HH", "II", "JJ"},
    "has_distributor_dispute": {"OO", "PP", "QQ", "XD"},
    "has_price_dispute":       {"SS", "UU", "XP", "ID", "NR"},
    "has_uom_dispute":         {"RR", "A3", "A5"},
    "has_date_dispute":        {"EE", "A2", "DD"},
    "has_duplicate_flag":      {"YY"},
    "has_tolerance_adjustment":{"TA"},
}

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

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model registry (loaded once at startup)
# ---------------------------------------------------------------------------

class ModelRegistry:
    model:         xgb.XGBClassifier = None
    calibrator:    PlattCalibrator   = None
    feature_cols:  list              = None
    cat_encoders:  dict              = None
    col_medians:   dict              = None
    label_encoder: LabelEncoder      = None
    dist_history:  pd.DataFrame      = None
    fraud_watch:   set               = set()
    loaded_at:     str               = None

registry = ModelRegistry()


def load_artifacts(model_dir: str = "models",
                   train_path: str = "sample_data/split_train.csv",
                   fraud_list: list = None):
    """Load all model artifacts into the global registry at startup."""
    d = Path(model_dir)

    registry.model = xgb.XGBClassifier()
    registry.model.load_model(str(d / "xgb_model.json"))

    with open(d / "calibrator.pkl", "rb") as f:
        registry.calibrator = pickle.load(f)

    with open(d / "feature_columns.json") as f:
        registry.feature_cols = json.load(f)

    with open(d / "cat_encoders.json") as f:
        registry.cat_encoders = json.load(f)

    with open(d / "col_medians.json") as f:
        registry.col_medians = json.load(f)

    registry.label_encoder = LabelEncoder()
    registry.label_encoder.fit(ACTION_CODES)

    # Build or load distributor history lookup
    dist_hist_path = d / "dist_history.csv"
    if dist_hist_path.exists():
        registry.dist_history = pd.read_csv(dist_hist_path, dtype=str)
        log.info("Distributor history loaded from %s", dist_hist_path)
    elif Path(train_path).exists():
        registry.dist_history = _build_dist_history(train_path)
        registry.dist_history.to_csv(dist_hist_path, index=False)
        log.info("Distributor history computed and saved to %s", dist_hist_path)
    else:
        registry.dist_history = pd.DataFrame()
        log.warning("No distributor history available — historical features will be NaN")

    registry.fraud_watch  = set(fraud_list) if fraud_list else set()
    registry.loaded_at    = datetime.now(timezone.utc).isoformat()
    log.info("Model registry loaded — version %s", MODEL_VERSION)


def _build_dist_history(train_path: str) -> pd.DataFrame:
    """Compute per-distributor historical rates from training data."""
    train = pd.read_csv(train_path, dtype=str, low_memory=False)

    if "CHPTRNR_XM" not in train.columns:
        return pd.DataFrame()

    approved = train["ACTUAL_ACTION_CODE"].isin(APPROVAL_CODES).astype(float)
    resub    = (train.get("is_resubmission", pd.Series("0", index=train.index))
                .astype(str).str.strip().str.lower()
                .map({"1": 1.0, "true": 1.0, "0": 0.0, "false": 0.0}).fillna(0))
    var_pct  = pd.to_numeric(train.get("variance_pct",
                pd.Series(np.nan, index=train.index)), errors="coerce")

    dc_cols  = [c for c in train.columns if c.startswith("dc_")]

    dist_df = pd.DataFrame({
        "CHPTRNR_XM":     train["CHPTRNR_XM"],
        "_approved":      approved,
        "_resub":         resub,
        "_var_pct":       var_pct,
    })

    stats = dist_df.groupby("CHPTRNR_XM").agg(
        distributor_approval_rate    =("_approved", "mean"),
        distributor_resubmission_rate=("_resub",    "mean"),
        distributor_avg_variance_pct =("_var_pct",  "mean"),
    ).reset_index()

    if dc_cols:
        for c in dc_cols:
            train[c] = pd.to_numeric(train[c], errors="coerce").fillna(0)
        div = (train.groupby("CHPTRNR_XM")[dc_cols]
               .sum().gt(0).sum(axis=1)
               .reset_index().rename(columns={0: "distributor_dispute_diversity"}))
        stats = stats.merge(div, on="CHPTRNR_XM", how="left")
    else:
        stats["distributor_dispute_diversity"] = 0

    # Last claim date per distributor
    if "claim_date_sort" in train.columns:
        last_dt = (pd.to_datetime(train["claim_date_sort"], errors="coerce")
                   .groupby(train["CHPTRNR_XM"]).max().reset_index())
        last_dt.columns = ["CHPTRNR_XM", "_last_claim_date"]
        stats = stats.merge(last_dt, on="CHPTRNR_XM", how="left")
    else:
        stats["_last_claim_date"] = pd.NaT

    return stats


# ---------------------------------------------------------------------------
# Pydantic schemas (Step 6.1 request / response)
# ---------------------------------------------------------------------------

class DisputeCodeEntry(BaseModel):
    ITMNR:        str
    DISPUTE_CODE: str

class ClaimItem(BaseModel):
    ITMNR:              str
    CNTRB_XM:           Optional[str] = None   # A = sale, B = return
    ORIGN:              Optional[str] = None   # O / R
    DETMTRNR_XM:        Optional[str] = None
    OVRMTRNR_XM:        Optional[str] = None
    PRDGRP1H_XM:        Optional[str] = None
    QUANTITY_XM:        Optional[float] = None
    PRVUOM_XM:          Optional[str] = None
    DETUOM_XM:          Optional[str] = None
    OVRUOM_XM:          Optional[str] = None
    PRVINVOICEDATE_XM:  Optional[str] = None
    OVRINVOICEDATE_XM:  Optional[str] = None
    INVOICEDATE_XM:     Optional[str] = None
    PRVAGRMT_XM:        Optional[str] = None
    DETAGRMT_XM:        Optional[str] = None
    OVRAGRMT_XM:        Optional[str] = None
    AGRMT:              Optional[str] = None
    DETPRGRM_XM:        Optional[str] = None
    PTRNR2NAME_XM:      Optional[str] = None
    PTRNR2CLNAME_XM:    Optional[str] = None
    PTRNR2CLEAN_XM:     Optional[str] = None
    PTRNR2FINAL_XM:     Optional[str] = None
    PTRNR3CLEAN_XM:     Optional[str] = None
    PTRNR3FINAL_XM:     Optional[str] = None
    SBAMT:              Optional[float] = None
    CLAMT:              Optional[float] = None
    CALCVAR_XM:         Optional[float] = None
    ITMTL:              Optional[float] = None
    AAAMT:              Optional[float] = None
    SUBCONPRC_XM:       Optional[float] = None
    FINCTRPR_XM:        Optional[float] = None
    DISTYPRC_XM:        Optional[float] = None
    FINWAC_XM:          Optional[float] = None
    FINCHBAMT_XM:       Optional[float] = None
    AASTS:              Optional[str] = None
    REFDC:              Optional[str] = None
    REFIT:              Optional[str] = None

class ClaimHeader(BaseModel):
    CHPTRNR_XM:  Optional[str] = None
    SUBBRANCH_XM:Optional[str] = None
    DDATE:       Optional[str] = None
    FRDAT:       Optional[str] = None
    TODAT:       Optional[str] = None
    SBAMT:       Optional[float] = None

class ScoreRequest(BaseModel):
    DONUM:         str
    header:        ClaimHeader
    items:         list[ClaimItem]
    dispute_codes: list[DisputeCodeEntry] = Field(default_factory=list)

class ItemPrediction(BaseModel):
    ITMNR:                       str
    PREDICTED_ACTION_CODE:       str
    PREDICTION_CONFIDENCE_SCORE: float
    PREDICTION_EXPLANATION:      str
    PREDICTION_STATUS:           str
    decision_source:             str
    hard_rule_applied:           Optional[str] = None
    override_reason:             Optional[str] = None

class ScoreResponse(BaseModel):
    DONUM:                str
    items_auto_applied:   int
    items_escalated:      int
    item_predictions:     list[ItemPrediction]
    model_version:        str
    scored_at:            str

# --- Item-centric single-item endpoint schemas ---

class DisputeCodesBlock(BaseModel):
    codes: list[str] = Field(default_factory=list)

class ItemScoreRequest(BaseModel):
    DONUM:              str
    # Item fields
    ITMNR:              str
    CNTRB_XM:           Optional[str]   = None
    ORIGN:              Optional[str]   = None
    DETMTRNR_XM:        Optional[str]   = None
    OVRMTRNR_XM:        Optional[str]   = None
    PRDGRP1H_XM:        Optional[str]   = None
    QUANTITY_XM:        Optional[float] = None
    PRVUOM_XM:          Optional[str]   = None
    DETUOM_XM:          Optional[str]   = None
    OVRUOM_XM:          Optional[str]   = None
    PRVINVOICEDATE_XM:  Optional[str]   = None
    OVRINVOICEDATE_XM:  Optional[str]   = None
    INVOICEDATE_XM:     Optional[str]   = None
    PRVAGRMT_XM:        Optional[str]   = None
    DETAGRMT_XM:        Optional[str]   = None
    OVRAGRMT_XM:        Optional[str]   = None
    AGRMT:              Optional[str]   = None
    DETPRGRM_XM:        Optional[str]   = None
    PTRNR2NAME_XM:      Optional[str]   = None
    PTRNR2CLNAME_XM:    Optional[str]   = None
    PTRNR2CLEAN_XM:     Optional[str]   = None
    PTRNR2FINAL_XM:     Optional[str]   = None
    PTRNR3CLEAN_XM:     Optional[str]   = None
    PTRNR3FINAL_XM:     Optional[str]   = None
    SBAMT:              Optional[float] = None
    CLAMT:              Optional[float] = None
    CALCVAR_XM:         Optional[float] = None
    ITMTL:              Optional[float] = None
    AAAMT:              Optional[float] = None
    SUBCONPRC_XM:       Optional[float] = None
    FINCTRPR_XM:        Optional[float] = None
    DISTYPRC_XM:        Optional[float] = None
    FINWAC_XM:          Optional[float] = None
    FINCHBAMT_XM:       Optional[float] = None
    AASTS:              Optional[str]   = None
    REFDC:              Optional[str]   = None
    REFIT:              Optional[str]   = None
    # Header fields (hdr_ prefix to avoid collision with item SBAMT)
    hdr_CHPTRNR_XM:     Optional[str]   = None
    hdr_SUBBRANCH_XM:   Optional[str]   = None
    hdr_DDATE:          Optional[str]   = None
    hdr_FRDAT:          Optional[str]   = None
    hdr_TODAT:          Optional[str]   = None
    hdr_SBAMT:          Optional[float] = None
    # Dispute codes embedded in the item
    dispute_codes:      DisputeCodesBlock = Field(default_factory=DisputeCodesBlock)

class ItemScoreResponse(BaseModel):
    DONUM:                       str
    ITMNR:                       str
    PREDICTED_ACTION_CODE:       str
    PREDICTION_CONFIDENCE_SCORE: float
    PREDICTION_EXPLANATION:      str
    PREDICTION_STATUS:           str
    decision_source:             str
    hard_rule_applied:           Optional[str] = None
    override_reason:             Optional[str] = None
    model_version:               str
    scored_at:                   str

# ---------------------------------------------------------------------------
# Feature engineering (inline, from raw claim fields)
# ---------------------------------------------------------------------------

def _nb(v) -> bool:
    """not blank"""
    return v is not None and str(v).strip() not in ("", "None", "nan")

def _isnan(v) -> bool:
    """True only if v is a float NaN — int 0 is NOT nan."""
    try:
        return isinstance(v, float) and np.isnan(v)
    except Exception:
        return False

def _f(v, default=np.nan) -> float:
    try:
        return float(v) if v is not None else default
    except (ValueError, TypeError):
        return default

def _parse_date(s):
    if not _nb(s):
        return None
    for fmt in ["%Y%m%d", "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y"]:
        try:
            return pd.to_datetime(str(s).strip()[:10], format=fmt)
        except Exception:
            continue
    return None

def _str_sim(a, b) -> float:
    if not _nb(a) or not _nb(b):
        return np.nan
    return SequenceMatcher(None, str(a).upper(), str(b).upper()).ratio()


def build_feature_row(item: ClaimItem,
                       header: ClaimHeader,
                       dispute_codes_for_item: list[str],
                       dist_history_row: dict) -> dict:
    """
    Convert one raw claim item + header + dispute codes into the feature dict
    expected by the XGBoost model.  All 81 features must be present.
    Missing values are left as np.nan and imputed via col_medians at score time.
    """
    f = {}

    # --- Group 1: Agreement ---
    f["agreement_determined"]              = int(_nb(item.DETAGRMT_XM))
    f["agreement_provided_matches_det"]    = int(
        _nb(item.PRVAGRMT_XM) and _nb(item.DETAGRMT_XM) and
        str(item.PRVAGRMT_XM).strip().upper() == str(item.DETAGRMT_XM).strip().upper()
    )
    f["agreement_was_overridden"]          = int(_nb(item.OVRAGRMT_XM))
    f["final_agreement_set"]               = int(_nb(item.AGRMT))

    # --- Group 2: Product ---
    f["product_determined"]                = int(_nb(item.DETMTRNR_XM))
    f["product_was_overridden"]            = int(_nb(item.OVRMTRNR_XM))
    f["product_group1"]                    = item.PRDGRP1H_XM if _nb(item.PRDGRP1H_XM) else None

    # --- Group 3: Partner ---
    f["partner2_cleansing_complete"]       = int(str(item.PTRNR2CLEAN_XM or "").strip().upper() == "X")
    f["partner2_resolved"]                 = int(_nb(item.PTRNR2FINAL_XM))
    f["partner3_cleansing_complete"]       = int(str(item.PTRNR3CLEAN_XM or "").strip().upper() == "X")
    f["partner3_resolved"]                 = int(_nb(item.PTRNR3FINAL_XM))
    f["partner_name_similarity"]           = _str_sim(item.PTRNR2NAME_XM, item.PTRNR2CLNAME_XM)

    # --- Group 4: UOM ---
    f["uom_determined"]                    = int(_nb(item.DETUOM_XM))
    f["uom_provided_matches_det"]          = int(
        _nb(item.PRVUOM_XM) and _nb(item.DETUOM_XM) and
        str(item.PRVUOM_XM).strip().upper() == str(item.DETUOM_XM).strip().upper()
    )
    f["uom_was_overridden"]                = int(_nb(item.OVRUOM_XM))

    # --- Group 5: Pricing & Variance ---
    calcv  = _f(item.CALCVAR_XM)
    clamt  = _f(item.CLAMT)
    itmtl  = _f(item.ITMTL)
    aaamt  = _f(item.AAAMT)
    subcon = _f(item.SUBCONPRC_XM)
    finctr = _f(item.FINCTRPR_XM)
    distyp = _f(item.DISTYPRC_XM)
    finwac = _f(item.FINWAC_XM)

    f["calc_variance"]                     = calcv
    f["variance_within_tolerance"]         = int(
        not np.isnan(calcv) and not np.isnan(itmtl) and itmtl > 0 and abs(calcv) <= itmtl
    )
    f["variance_pct"]                      = (
        float(np.clip(calcv / abs(clamt), -5.0, 5.0))
        if not np.isnan(calcv) and not np.isnan(clamt) and abs(clamt) > 0.001
        else np.nan
    )
    f["auto_adjustment_applied"]           = int(not np.isnan(aaamt) and aaamt > 0)
    f["submitted_contract_price_matches"]  = int(
        not np.isnan(subcon) and not np.isnan(finctr) and finctr > 0 and
        abs(subcon - finctr) <= 0.02
    )
    f["submitted_wac_matches"]             = int(
        not np.isnan(distyp) and not np.isnan(finwac) and finwac > 0 and
        abs(distyp - finwac) <= 0.02
    )
    aasts = str(item.AASTS or "").strip().upper()
    f["accepted_amount_status"]            = 1 if aasts == "A" else (0 if aasts == "R" else np.nan)
    f["final_claim_amount"]                = _f(item.FINCHBAMT_XM)
    f["is_sale"]                           = int(str(item.CNTRB_XM or "").strip().upper() == "A")

    # --- Group 6: Date / Timeliness ---
    inv_date   = _parse_date(item.INVOICEDATE_XM or item.OVRINVOICEDATE_XM or item.PRVINVOICEDATE_XM)
    claim_date = _parse_date(header.DDATE)
    fr_date    = _parse_date(header.FRDAT)
    to_date    = _parse_date(header.TODAT)

    days_to_claim = (claim_date - inv_date).days if (claim_date and inv_date) else np.nan
    f["days_invoice_to_claim"]             = days_to_claim
    f["within_claim_window"]               = int(
        not _isnan(days_to_claim) and 0 <= days_to_claim <= CLAIM_WINDOW_DAYS
    ) if not _isnan(days_to_claim) else 0
    f["invoice_date_provided"]             = int(_nb(item.PRVINVOICEDATE_XM))
    f["invoice_date_overridden"]           = int(_nb(item.OVRINVOICEDATE_XM))
    f["is_resubmission"]                   = int(str(item.ORIGN or "").strip().upper() == "R")
    f["claim_period_days"]                 = (
        (to_date - fr_date).days if (to_date and fr_date) else np.nan
    )

    # --- Group 7: Dispute codes ---
    code_set = set(dispute_codes_for_item)
    f["dispute_code_count"]                = len(code_set)
    for flag, codes in DISPUTE_GROUPS.items():
        f[flag] = int(bool(code_set & codes))
    f["dispute_code_denial_rate"]          = np.nan   # requires training-window lookup
    for code in ALL_DISPUTE_CODES:
        f[f"dc_{code}"] = int(code in code_set)

    # --- Group 8: Distributor historical ---
    f["distributor_approval_rate"]         = _f(dist_history_row.get("distributor_approval_rate"))
    f["distributor_avg_variance_pct"]      = _f(dist_history_row.get("distributor_avg_variance_pct"))
    f["distributor_dispute_diversity"]     = _f(dist_history_row.get("distributor_dispute_diversity"))
    f["distributor_resubmission_rate"]     = _f(dist_history_row.get("distributor_resubmission_rate"))

    # days_since_last_claim relative to today
    last_dt = dist_history_row.get("_last_claim_date")
    if last_dt and _nb(last_dt):
        try:
            f["days_since_last_claim"] = (
                pd.Timestamp.now() - pd.to_datetime(last_dt)
            ).days
        except Exception:
            f["days_since_last_claim"] = np.nan
    else:
        f["days_since_last_claim"] = np.nan

    return f


def features_to_matrix(feature_rows: list[dict]) -> np.ndarray:
    """Convert list of feature dicts to numpy matrix aligned to training feature_cols."""
    feature_cols  = registry.feature_cols
    cat_encoders  = registry.cat_encoders
    col_medians   = registry.col_medians

    df = pd.DataFrame(feature_rows, columns=feature_cols)

    # Encode categoricals
    for col in ["product_group1"]:
        if col not in df.columns:
            continue
        enc = cat_encoders.get(col, {})
        df[col] = df[col].fillna("__missing__").astype(str).map(enc).fillna(-1)

    # Coerce to float and impute
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(col_medians.get(col, 0.0))

    return df[feature_cols].values


# ---------------------------------------------------------------------------
# Hard rule check (single item)
# ---------------------------------------------------------------------------

def check_hard_rules(item: ClaimItem, dispute_codes: list[str],
                      days_to_claim) -> Optional[tuple]:
    """
    Returns (rule_id, action_code, explanation) if a hard rule fires, else None.
    Priority: HR01 → HR07 (first match wins).
    """
    code_set = set(dispute_codes)

    conditions = [
        (isinstance(days_to_claim, float) and np.isnan(days_to_claim),                   # HR01
         "HR01", "AC07", "Denied: Invoice date missing or invalid (EE)"),
        (not _isnan(days_to_claim) and days_to_claim > CLAIM_WINDOW_DAYS,                  # HR02
         "HR02", "AC07", "Denied: Claim filed outside allowed window (A2)"),
        ("YY" in code_set,                                                                # HR03
         "HR03", "AC08", "Denied: Duplicate claim item (YY)"),
        (not _nb(item.AGRMT),                                                             # HR04
         "HR04", "AC03", "Denied: No valid agreement found (AA)"),
        (not _nb(item.DETMTRNR_XM) and not _nb(item.OVRMTRNR_XM),                        # HR05
         "HR05", "AC04", "Denied: Product could not be identified (NN)"),
        (_f(item.CALCVAR_XM) < 0 and not np.isnan(_f(item.CALCVAR_XM)),                  # HR06
         "HR06", "AC06", "Denied: Acquisition cost >= contract price, no rebate payable (NR)"),
        (str(item.CNTRB_XM or "").strip().upper() == "A" and
         item.QUANTITY_XM is not None and float(item.QUANTITY_XM) <= 0,                  # HR07
         "HR07", "AC06", "Denied: Invalid quantity on sale item (QP)"),
    ]

    for cond, rid, ac, expl in conditions:
        if cond:
            return (rid, ac, expl)
    return None


# ---------------------------------------------------------------------------
# Post-ML override check (single item)
# ---------------------------------------------------------------------------

def check_overrides(item: ClaimItem, header: ClaimHeader,
                     dist_row: dict, pred_code: str) -> Optional[str]:
    """Returns override reason string if triggered, else None."""
    dist_id = str(header.CHPTRNR_XM or "").strip()

    if dist_id in registry.fraud_watch:
        return "OV02: Distributor on fraud watch list — escalated to manager"

    final_amt = _f(item.FINCHBAMT_XM)
    if not np.isnan(final_amt) and final_amt > HIGH_VALUE_THRESHOLD:
        return f"OV01: Item value ${final_amt:,.0f} exceeds ${HIGH_VALUE_THRESHOLD:,.0f} — analyst sign-off required"

    if str(item.ORIGN or "").strip().upper() == "R" and pred_code == "AC03":
        return "OV03: Re-submission with predicted contract denial — analyst review required"

    dslc = _f(dist_row.get("days_since_last_claim"))
    if np.isnan(dslc) or dslc > NEW_DIST_DAYS:
        return f"OV04: New/inactive distributor (>{NEW_DIST_DAYS}d) — manual verification required"

    return None


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Chargeback Claim Auto-Approval API",
    description="ML scoring service for distributor-to-manufacturer chargeback claims (medical device industry)",
    version=MODEL_VERSION,
)


@app.on_event("startup")
async def startup():
    load_artifacts()


@app.get("/api/v1/health")
async def health():
    return {
        "status":        "ok",
        "model_version": MODEL_VERSION,
        "loaded_at":     registry.loaded_at,
    }


@app.get("/api/v1/model/info")
async def model_info():
    return {
        "model_version":   MODEL_VERSION,
        "n_features":      len(registry.feature_cols) if registry.feature_cols else 0,
        "action_codes":    ACTION_CODES,
        "threshold":       CONFIDENCE_THRESHOLD,
        "hard_rules":      [{"id": r[0], "description": r[1], "action": r[2]}
                            for r in HARD_RULES],
        "post_ml_overrides": [
            {"id": "OV01", "description": f"Single item > ${HIGH_VALUE_THRESHOLD:,.0f}"},
            {"id": "OV02", "description": "Distributor on fraud watch list"},
            {"id": "OV03", "description": "Re-submission with predicted contract denial"},
            {"id": "OV04", "description": f"New distributor (>{NEW_DIST_DAYS}d inactive)"},
        ],
        "loaded_at": registry.loaded_at,
    }


@app.post("/api/v1/claims/score", response_model=ScoreResponse)
async def score_claim(request: ScoreRequest):
    if not request.items:
        raise HTTPException(status_code=400, detail="items list is empty")

    ts       = datetime.now(timezone.utc).isoformat()
    dist_id  = str(request.header.CHPTRNR_XM or "").strip()

    # Look up distributor history
    dist_row = {}
    if not registry.dist_history.empty and dist_id:
        matches = registry.dist_history[registry.dist_history["CHPTRNR_XM"] == dist_id]
        if not matches.empty:
            dist_row = matches.iloc[0].to_dict()

    # Build dispute code lookup: ITMNR -> [codes]
    dc_by_item: dict[str, list[str]] = {}
    for dc in request.dispute_codes:
        dc_by_item.setdefault(dc.ITMNR, []).append(dc.DISPUTE_CODE.strip().upper())

    # Score each item
    predictions: list[ItemPrediction] = []

    # Collect items that need ML scoring (no hard rule hit)
    ml_items:       list[tuple[int, ClaimItem]] = []  # (original_index, item)
    ml_feature_rows: list[dict]                  = []

    item_results: list[dict] = [None] * len(request.items)

    for idx, item in enumerate(request.items):
        codes        = dc_by_item.get(item.ITMNR, [])
        feat_row     = build_feature_row(item, request.header, codes, dist_row)
        days_to_claim = feat_row.get("days_invoice_to_claim", np.nan)

        # Hard rule check
        hr = check_hard_rules(item, codes, days_to_claim)
        if hr:
            rid, ac, expl = hr
            item_results[idx] = {
                "ITMNR":                       item.ITMNR,
                "PREDICTED_ACTION_CODE":       ac,
                "PREDICTION_CONFIDENCE_SCORE": 1.0,
                "PREDICTION_EXPLANATION":      expl,
                "PREDICTION_STATUS":           "Auto Applied",
                "decision_source":             "hard_rule",
                "hard_rule_applied":           rid,
                "override_reason":             None,
            }
        else:
            ml_items.append((idx, item))
            ml_feature_rows.append(feat_row)

    # Batch ML scoring
    if ml_feature_rows:
        X          = features_to_matrix(ml_feature_rows)
        probs      = registry.calibrator.predict_proba(X)
        pred_cls   = np.argmax(probs, axis=1)
        pred_conf  = probs.max(axis=1)
        pred_label = registry.label_encoder.inverse_transform(pred_cls)

        for (orig_idx, item), label, conf, prob_row in zip(
                ml_items, pred_label, pred_conf, probs):

            status = ("Auto Applied"
                      if conf >= CONFIDENCE_THRESHOLD
                      else "Escalated for Manual Review")

            override = None
            if status == "Auto Applied":
                override = check_overrides(item, request.header, dist_row, label)
                if override:
                    status = "Escalated for Manual Review"

            prob_parts = ", ".join(
                f"{c}:{p:.3f}" for c, p in zip(ACTION_CODES, prob_row)
                if p > 0.01
            )
            direction = "approved" if label in APPROVAL_CODES else "denied"
            expl = (f"ML model predicts {label} ({direction}); "
                    f"confidence {conf:.4f}. Top probabilities: [{prob_parts}]")
            if override:
                expl += f" | Override: {override}"

            item_results[orig_idx] = {
                "ITMNR":                       item.ITMNR,
                "PREDICTED_ACTION_CODE":       label,
                "PREDICTION_CONFIDENCE_SCORE": round(float(conf), 6),
                "PREDICTION_EXPLANATION":      expl,
                "PREDICTION_STATUS":           status,
                "decision_source":             "ml_model",
                "hard_rule_applied":           None,
                "override_reason":             override,
            }

    predictions = [ItemPrediction(**r) for r in item_results]
    n_auto = sum(1 for p in predictions if p.PREDICTION_STATUS == "Auto Applied")

    log.info("Scored claim %s: %d items, %d auto-applied, %d escalated",
             request.DONUM, len(predictions), n_auto, len(predictions) - n_auto)

    return ScoreResponse(
        DONUM=request.DONUM,
        items_auto_applied=n_auto,
        items_escalated=len(predictions) - n_auto,
        item_predictions=predictions,
        model_version=MODEL_VERSION,
        scored_at=ts,
    )


@app.post("/api/v1/items/score", response_model=ItemScoreResponse)
async def score_item(request: ItemScoreRequest):
    ts = datetime.now(timezone.utc).isoformat()

    header = ClaimHeader(
        CHPTRNR_XM=request.hdr_CHPTRNR_XM,
        SUBBRANCH_XM=request.hdr_SUBBRANCH_XM,
        DDATE=request.hdr_DDATE,
        FRDAT=request.hdr_FRDAT,
        TODAT=request.hdr_TODAT,
        SBAMT=request.hdr_SBAMT,
    )

    item = ClaimItem(
        ITMNR=request.ITMNR,
        CNTRB_XM=request.CNTRB_XM,
        ORIGN=request.ORIGN,
        DETMTRNR_XM=request.DETMTRNR_XM,
        OVRMTRNR_XM=request.OVRMTRNR_XM,
        PRDGRP1H_XM=request.PRDGRP1H_XM,
        QUANTITY_XM=request.QUANTITY_XM,
        PRVUOM_XM=request.PRVUOM_XM,
        DETUOM_XM=request.DETUOM_XM,
        OVRUOM_XM=request.OVRUOM_XM,
        PRVINVOICEDATE_XM=request.PRVINVOICEDATE_XM,
        OVRINVOICEDATE_XM=request.OVRINVOICEDATE_XM,
        INVOICEDATE_XM=request.INVOICEDATE_XM,
        PRVAGRMT_XM=request.PRVAGRMT_XM,
        DETAGRMT_XM=request.DETAGRMT_XM,
        OVRAGRMT_XM=request.OVRAGRMT_XM,
        AGRMT=request.AGRMT,
        DETPRGRM_XM=request.DETPRGRM_XM,
        PTRNR2NAME_XM=request.PTRNR2NAME_XM,
        PTRNR2CLNAME_XM=request.PTRNR2CLNAME_XM,
        PTRNR2CLEAN_XM=request.PTRNR2CLEAN_XM,
        PTRNR2FINAL_XM=request.PTRNR2FINAL_XM,
        PTRNR3CLEAN_XM=request.PTRNR3CLEAN_XM,
        PTRNR3FINAL_XM=request.PTRNR3FINAL_XM,
        SBAMT=request.SBAMT,
        CLAMT=request.CLAMT,
        CALCVAR_XM=request.CALCVAR_XM,
        ITMTL=request.ITMTL,
        AAAMT=request.AAAMT,
        SUBCONPRC_XM=request.SUBCONPRC_XM,
        FINCTRPR_XM=request.FINCTRPR_XM,
        DISTYPRC_XM=request.DISTYPRC_XM,
        FINWAC_XM=request.FINWAC_XM,
        FINCHBAMT_XM=request.FINCHBAMT_XM,
        AASTS=request.AASTS,
        REFDC=request.REFDC,
        REFIT=request.REFIT,
    )

    dist_id = str(header.CHPTRNR_XM or "").strip()
    dist_row = {}
    if not registry.dist_history.empty and dist_id:
        matches = registry.dist_history[registry.dist_history["CHPTRNR_XM"] == dist_id]
        if not matches.empty:
            dist_row = matches.iloc[0].to_dict()

    codes = [c.strip().upper() for c in request.dispute_codes.codes]
    feat_row = build_feature_row(item, header, codes, dist_row)
    days_to_claim = feat_row.get("days_invoice_to_claim", np.nan)

    hr = check_hard_rules(item, codes, days_to_claim)
    if hr:
        rid, ac, expl = hr
        log.info("Scored item %s/%s: hard rule %s → %s", request.DONUM, item.ITMNR, rid, ac)
        return ItemScoreResponse(
            DONUM=request.DONUM,
            ITMNR=item.ITMNR,
            PREDICTED_ACTION_CODE=ac,
            PREDICTION_CONFIDENCE_SCORE=1.0,
            PREDICTION_EXPLANATION=expl,
            PREDICTION_STATUS="Auto Applied",
            decision_source="hard_rule",
            hard_rule_applied=rid,
            override_reason=None,
            model_version=MODEL_VERSION,
            scored_at=ts,
        )

    X         = features_to_matrix([feat_row])
    probs     = registry.calibrator.predict_proba(X)
    prob_row  = probs[0]
    pred_cls  = int(np.argmax(prob_row))
    conf      = float(prob_row.max())
    label     = registry.label_encoder.inverse_transform([pred_cls])[0]

    status = "Auto Applied" if conf >= CONFIDENCE_THRESHOLD else "Escalated for Manual Review"

    override = None
    if status == "Auto Applied":
        override = check_overrides(item, header, dist_row, label)
        if override:
            status = "Escalated for Manual Review"

    prob_parts = ", ".join(
        f"{c}:{p:.3f}" for c, p in zip(ACTION_CODES, prob_row) if p > 0.01
    )
    direction = "approved" if label in APPROVAL_CODES else "denied"
    expl = (f"ML model predicts {label} ({direction}); "
            f"confidence {conf:.4f}. Top probabilities: [{prob_parts}]")
    if override:
        expl += f" | Override: {override}"

    log.info("Scored item %s/%s: %s conf=%.4f status=%s",
             request.DONUM, item.ITMNR, label, conf, status)

    return ItemScoreResponse(
        DONUM=request.DONUM,
        ITMNR=item.ITMNR,
        PREDICTED_ACTION_CODE=label,
        PREDICTION_CONFIDENCE_SCORE=round(conf, 6),
        PREDICTION_EXPLANATION=expl,
        PREDICTION_STATUS=status,
        decision_source="ml_model",
        hard_rule_applied=None,
        override_reason=override,
        model_version=MODEL_VERSION,
        scored_at=ts,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the claim scoring API.")
    parser.add_argument("--host",       default="127.0.0.1")
    parser.add_argument("--port",       type=int, default=8000)
    parser.add_argument("--reload",     action="store_true")
    parser.add_argument("--fraud-list", default="",
                        help="Comma-separated distributor IDs on fraud watch")
    args = parser.parse_args()

    if args.fraud_list:
        registry.fraud_watch = set(args.fraud_list.split(",")) - {""}

    uvicorn.run(
        "api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
