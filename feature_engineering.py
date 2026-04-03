"""
Step 2.2 - Feature Engineering
Chargeback Claim Auto-Approval ML Model -- Medical Device Industry

Feature groups produced:
  1  Agreement signals
  2  Product signals
  3  Partner / End Customer signals
  4  UOM signals
  5  Pricing & Variance signals
  6  Date / Timeliness signals
  7  Dispute Code signals  (group flags + one-hot per code)
  8  Distributor / Branch historical features

Input:
  sample_data/claim_items_cleaned.csv
  sample_data/claim_headers_synthetic.csv
  sample_data/item_dispute_codes_synthetic.csv

Output:
  sample_data/claim_items_features.csv    full feature matrix (no raw text blobs)
  sample_data/feature_manifest.csv        one row per feature with type/group description

Usage:
  python feature_engineering.py
  python feature_engineering.py --items sample_data/claim_items_cleaned.csv

IMPORTANT -- temporal leakage note
  Distributor-level historical rates (group 8) are computed across the
  entire dataset in this script.  In Step 2.3 (train/val/test split) they
  MUST be recomputed using only the training window and then joined to the
  val/test sets via distributor ID, to prevent look-ahead leakage.
"""

import argparse
import sys
from difflib import SequenceMatcher

import pandas as pd
import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Full 35-code HDMA dispute code reference set
ALL_DISPUTE_CODES = sorted([
    "AA", "BB", "CC", "DD", "EE",          # contract / date overlap
    "FF", "GG", "HH", "II", "JJ",          # customer eligibility
    "KK", "LL", "MM", "NN",                # product identification
    "OO", "PP", "QQ",                      # distributor / submission
    "RR",                                  # UOM
    "SS", "UU",                            # price / WAC
    "TA",                                  # tolerance adjustment
    "VV", "WW",                            # misc admin
    "XD",                                  # distributor data error
    "XP",                                  # price override
    "YY",                                  # duplicate
    "A2",                                  # outside filing window
    "A3", "A5",                            # UOM alphanumeric
    "CT",                                  # contract termination
    "ID",                                  # invoice date issue
    "NR",                                  # no rebate
    "PB",                                  # price basis
    "QP",                                  # quantity / price
    "RI",                                  # resubmission issue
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

# Claim filing window (days from invoice to claim submission)
CLAIM_WINDOW_DAYS = 365

# Price match tolerance (absolute $)
PRICE_MATCH_TOL = 0.02

W = 64   # report column width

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


def not_blank(series: pd.Series) -> pd.Series:
    """Return 1 where the series has a non-null, non-empty value."""
    return series.notna() & (series.astype(str).str.strip() != "") & (series.astype(str) != "None")


def bool_col_to_int(series: pd.Series) -> pd.Series:
    """Convert a column that may contain True/False strings or actual booleans to 0/1 int."""
    s = series.astype(str).str.strip().str.lower()
    return s.map({"true": 1, "false": 0, "1": 1, "0": 0}).fillna(0).astype(int)


def str_similarity(a, b) -> float:
    """Simple string similarity [0, 1] using SequenceMatcher."""
    if pd.isna(a) or pd.isna(b) or str(a).strip() == "" or str(b).strip() == "":
        return np.nan
    return SequenceMatcher(None, str(a).upper(), str(b).upper()).ratio()


def to_numeric_safe(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


# ---------------------------------------------------------------------------
# Feature Group 1 -- Agreement signals
# ---------------------------------------------------------------------------

def feat_agreement(df: pd.DataFrame) -> pd.DataFrame:
    step("1  Agreement signals")
    n = len(df)

    # already computed in cleaning step D
    # agreement_determined, final_agreement_set are already bool columns

    # agreement_provided_matches_det
    df["agreement_provided_matches_det"] = (
        not_blank(df["PRVAGRMT_XM"]) &
        not_blank(df["DETAGRMT_XM"]) &
        (df["PRVAGRMT_XM"].astype(str).str.strip().str.upper() ==
         df["DETAGRMT_XM"].astype(str).str.strip().str.upper())
    ).astype(int)

    # agreement_was_overridden
    df["agreement_was_overridden"] = not_blank(df["OVRAGRMT_XM"]).astype(int)

    # Cast existing bool flags (stored as "True"/"False" strings from cleaning) to int
    for col in ["agreement_determined", "final_agreement_set"]:
        if col in df.columns:
            df[col] = bool_col_to_int(df[col])

    info("agreement_determined = 1",          df["agreement_determined"].sum(), n)
    info("agreement_provided_matches_det = 1", df["agreement_provided_matches_det"].sum(), n)
    info("agreement_was_overridden = 1",       df["agreement_was_overridden"].sum(), n)
    info("final_agreement_set = 1",            df["final_agreement_set"].sum(), n)
    return df


# ---------------------------------------------------------------------------
# Feature Group 2 -- Product signals
# ---------------------------------------------------------------------------

def feat_product(df: pd.DataFrame) -> pd.DataFrame:
    step("2  Product signals")
    n = len(df)

    # product_determined already in df (from cleaning D)
    df["product_determined"] = bool_col_to_int(df["product_determined"])

    # product_was_overridden
    df["product_was_overridden"] = not_blank(df["OVRMTRNR_XM"]).astype(int)

    # product_group1: label-encode PRDGRP1H_XM (keep as category string for tree models)
    # Store raw value; encoding to int is done in the model pipeline
    df["product_group1"] = (
        df["PRDGRP1H_XM"]
        .astype(str)
        .str.strip()
        .replace({"nan": None, "None": None, "": None})
    )

    info("product_determined = 1",    df["product_determined"].sum(), n)
    info("product_was_overridden = 1", df["product_was_overridden"].sum(), n)
    info("product_group1 distinct values", df["product_group1"].nunique())
    return df


# ---------------------------------------------------------------------------
# Feature Group 3 -- Partner / End Customer signals
# ---------------------------------------------------------------------------

def feat_partner(df: pd.DataFrame) -> pd.DataFrame:
    step("3  Partner / End Customer signals")
    n = len(df)

    # partner2_cleansing_complete
    df["partner2_cleansing_complete"] = (
        df["PTRNR2CLEAN_XM"].astype(str).str.strip().str.upper() == "X"
    ).astype(int)

    # partner3_cleansing_complete
    df["partner3_cleansing_complete"] = (
        df["PTRNR3CLEAN_XM"].astype(str).str.strip().str.upper() == "X"
    ).astype(int)

    # partner2_resolved / partner3_resolved already in df (from cleaning D)
    df["partner2_resolved"] = bool_col_to_int(df["partner2_resolved"])
    df["partner3_resolved"] = bool_col_to_int(df["partner3_resolved"])

    # partner_name_similarity: how closely the provided name matches cleansed name
    info("Computing partner name similarity (may take a moment)...")
    df["partner_name_similarity"] = [
        str_similarity(a, b)
        for a, b in zip(df["PTRNR2NAME_XM"], df["PTRNR2CLNAME_XM"])
    ]

    info("partner2_cleansing_complete = 1", df["partner2_cleansing_complete"].sum(), n)
    info("partner3_cleansing_complete = 1", df["partner3_cleansing_complete"].sum(), n)
    info("partner2_resolved = 1",           df["partner2_resolved"].sum(), n)
    info("partner3_resolved = 1",           df["partner3_resolved"].sum(), n)
    sim_valid = df["partner_name_similarity"].notna()
    info("partner_name_similarity valid",   sim_valid.sum(), n)
    if sim_valid.sum() > 0:
        info(f"  mean similarity = {df['partner_name_similarity'].mean():.3f}")
    return df


# ---------------------------------------------------------------------------
# Feature Group 4 -- UOM signals
# ---------------------------------------------------------------------------

def feat_uom(df: pd.DataFrame) -> pd.DataFrame:
    step("4  UOM signals")
    n = len(df)

    # uom_determined already in df
    df["uom_determined"] = bool_col_to_int(df["uom_determined"])

    # uom_provided_matches_det
    df["uom_provided_matches_det"] = (
        not_blank(df["PRVUOM_XM"]) &
        not_blank(df["DETUOM_XM"]) &
        (df["PRVUOM_XM"].astype(str).str.strip().str.upper() ==
         df["DETUOM_XM"].astype(str).str.strip().str.upper())
    ).astype(int)

    # uom_was_overridden
    df["uom_was_overridden"] = not_blank(df["OVRUOM_XM"]).astype(int)

    info("uom_determined = 1",          df["uom_determined"].sum(), n)
    info("uom_provided_matches_det = 1", df["uom_provided_matches_det"].sum(), n)
    info("uom_was_overridden = 1",       df["uom_was_overridden"].sum(), n)
    return df


# ---------------------------------------------------------------------------
# Feature Group 5 -- Pricing & Variance signals
# ---------------------------------------------------------------------------

def feat_pricing(df: pd.DataFrame) -> pd.DataFrame:
    step("5  Pricing & Variance signals")
    n = len(df)

    sbamt  = to_numeric_safe(df["SBAMT"])
    clamt  = to_numeric_safe(df["CLAMT"])
    calcv  = to_numeric_safe(df["CALCVAR_XM"])
    itmtl  = to_numeric_safe(df["ITMTL"])
    aaamt  = to_numeric_safe(df["AAAMT"])
    subcon = to_numeric_safe(df["SUBCONPRC_XM"])
    finctr = to_numeric_safe(df["FINCTRPR_XM"])
    distyp = to_numeric_safe(df["DISTYPRC_XM"])
    finwac = to_numeric_safe(df["FINWAC_XM"])
    finchb = to_numeric_safe(df["FINCHBAMT_XM"])

    # calc_variance (absolute numeric)
    df["calc_variance"] = calcv

    # variance_within_tolerance: abs(calcv) <= itmtl where itmtl > 0
    df["variance_within_tolerance"] = (
        calcv.notna() & itmtl.notna() & (itmtl > 0) & (calcv.abs() <= itmtl)
    ).astype(int)

    # variance_pct = calcvar / clamt  (signed; capped at +-500% to handle near-zero clamt)
    with np.errstate(divide="ignore", invalid="ignore"):
        vp = np.where(
            clamt.notna() & (clamt.abs() > 0.001),
            (calcv / clamt.abs()).clip(-5.0, 5.0),
            np.nan,
        )
    df["variance_pct"] = vp

    # auto_adjustment_applied
    df["auto_adjustment_applied"] = (aaamt.notna() & (aaamt > 0)).astype(int)

    # submitted_contract_price_matches
    df["submitted_contract_price_matches"] = (
        subcon.notna() & finctr.notna() & (finctr > 0) &
        ((subcon - finctr).abs() <= PRICE_MATCH_TOL)
    ).astype(int)

    # submitted_wac_matches
    df["submitted_wac_matches"] = (
        distyp.notna() & finwac.notna() & (finwac > 0) &
        ((distyp - finwac).abs() <= PRICE_MATCH_TOL)
    ).astype(int)

    # accepted_amount_status: A -> 1, R -> 0, else NaN
    df["accepted_amount_status"] = (
        df["AASTS"].astype(str).str.strip().str.upper()
        .map({"A": 1, "R": 0})
    )

    # final_claim_amount (numeric)
    df["final_claim_amount"] = finchb

    # is_sale (CNTRB_XM == A)
    df["is_sale"] = (
        df["CNTRB_XM"].astype(str).str.strip().str.upper() == "A"
    ).astype(int)

    info("variance_within_tolerance = 1",        df["variance_within_tolerance"].sum(), n)
    info("auto_adjustment_applied = 1",           df["auto_adjustment_applied"].sum(), n)
    info("submitted_contract_price_matches = 1",  df["submitted_contract_price_matches"].sum(), n)
    info("submitted_wac_matches = 1",             df["submitted_wac_matches"].sum(), n)
    info("accepted_amount_status = 1 (Accepted)", (df["accepted_amount_status"] == 1).sum(), n)
    return df


# ---------------------------------------------------------------------------
# Feature Group 6 -- Date / Timeliness signals
# ---------------------------------------------------------------------------

def feat_dates(df: pd.DataFrame, headers: pd.DataFrame) -> pd.DataFrame:
    step("6  Date / Timeliness signals")
    n = len(df)

    # days_invoice_to_claim (already computed as days_to_claim in cleaning)
    df["days_invoice_to_claim"] = to_numeric_safe(df["days_to_claim"])

    # within_claim_window
    df["within_claim_window"] = (
        df["days_invoice_to_claim"].notna() &
        (df["days_invoice_to_claim"] >= 0) &
        (df["days_invoice_to_claim"] <= CLAIM_WINDOW_DAYS)
    ).astype(int)

    # invoice_date_provided
    df["invoice_date_provided"] = not_blank(df["PRVINVOICEDATE_XM"]).astype(int)

    # invoice_date_overridden
    df["invoice_date_overridden"] = not_blank(df["OVRINVOICEDATE_XM"]).astype(int)

    # is_resubmission
    df["is_resubmission"] = (
        df["ORIGN"].astype(str).str.strip().str.upper() == "R"
    ).astype(int)

    # claim_period_days: TODAT - FRDAT from header
    def parse_yyyymmdd(s):
        try:
            return pd.to_datetime(str(s).strip()[:8], format="%Y%m%d", errors="coerce")
        except Exception:
            return pd.NaT

    if "FRDAT" in df.columns and "TODAT" in df.columns:
        fr = pd.to_datetime(df["FRDAT"], errors="coerce")
        to = pd.to_datetime(df["TODAT"], errors="coerce")
        df["claim_period_days"] = (to - fr).dt.days
    elif "FRDAT" in headers.columns and "TODAT" in headers.columns:
        hdr_dates = headers[["DONUM", "FRDAT", "TODAT"]].copy()
        hdr_dates["FRDAT"] = pd.to_datetime(hdr_dates["FRDAT"], errors="coerce")
        hdr_dates["TODAT"] = pd.to_datetime(hdr_dates["TODAT"], errors="coerce")
        hdr_dates["claim_period_days"] = (hdr_dates["TODAT"] - hdr_dates["FRDAT"]).dt.days
        df = df.merge(hdr_dates[["DONUM", "claim_period_days"]], on="DONUM", how="left")
    else:
        df["claim_period_days"] = np.nan

    info("within_claim_window = 1",      df["within_claim_window"].sum(), n)
    info("invoice_date_provided = 1",    df["invoice_date_provided"].sum(), n)
    info("invoice_date_overridden = 1",  df["invoice_date_overridden"].sum(), n)
    info("is_resubmission = 1",          df["is_resubmission"].sum(), n)
    cpd_valid = df["claim_period_days"].notna().sum()
    info("claim_period_days valid",      cpd_valid, n)

    return df


# ---------------------------------------------------------------------------
# Feature Group 7 -- Dispute Code signals
# ---------------------------------------------------------------------------

def feat_dispute_codes(df: pd.DataFrame, dispute_codes: pd.DataFrame) -> pd.DataFrame:
    step("7  Dispute Code signals")
    n = len(df)

    # Aggregate codes per (DONUM, ITMNR)
    dc = dispute_codes[["DONUM", "ITMNR", "DISPUTE_CODE"]].copy()
    dc["DONUM"]  = dc["DONUM"].astype(str).str.strip()
    dc["ITMNR"]  = dc["ITMNR"].astype(str).str.strip()
    dc["DISPUTE_CODE"] = dc["DISPUTE_CODE"].astype(str).str.strip().str.upper()

    # Collect set of codes per item
    code_sets = dc.groupby(["DONUM", "ITMNR"])["DISPUTE_CODE"].apply(set).reset_index()
    code_sets.columns = ["DONUM", "ITMNR", "_code_set"]

    df["DONUM_str"] = df["DONUM"].astype(str).str.strip()
    df["ITMNR_str"] = df["ITMNR"].astype(str).str.strip()
    df = df.merge(code_sets.rename(columns={"DONUM": "DONUM_str", "ITMNR": "ITMNR_str"}),
                  on=["DONUM_str", "ITMNR_str"], how="left")
    df["_code_set"] = df["_code_set"].apply(lambda x: x if isinstance(x, set) else set())
    df.drop(columns=["DONUM_str", "ITMNR_str"], inplace=True)

    # dispute_code_count
    df["dispute_code_count"] = df["_code_set"].apply(len)

    # Group flags
    for flag_col, code_set in DISPUTE_GROUPS.items():
        df[flag_col] = df["_code_set"].apply(
            lambda s, cs=code_set: int(bool(s & cs))
        )

    # One-hot per code
    for code in ALL_DISPUTE_CODES:
        df[f"dc_{code}"] = df["_code_set"].apply(lambda s, c=code: int(c in s))

    # Dispute code denial rate (across full dataset -- see leakage note in module docstring)
    # Join ACTUAL_ACTION_CODE back to dispute codes and compute per-code denial rate
    item_label = df[["DONUM", "ITMNR", "ACTUAL_ACTION_CODE"]].copy()
    item_label["DONUM"] = item_label["DONUM"].astype(str).str.strip()
    item_label["ITMNR"] = item_label["ITMNR"].astype(str).str.strip()
    dc_labeled = dc.merge(
        item_label.rename(columns={"DONUM": "DONUM", "ITMNR": "ITMNR"}),
        on=["DONUM", "ITMNR"], how="left"
    )
    if "ACTUAL_ACTION_CODE" in dc_labeled.columns:
        dc_labeled["is_denied"] = ~dc_labeled["ACTUAL_ACTION_CODE"].isin({"AC01", "AC02"})
        code_denial_rate = (
            dc_labeled.groupby("DISPUTE_CODE")["is_denied"]
            .mean()
            .rename("code_denial_rate")
        )
        # Per item: mean denial rate across all codes on the item
        def mean_code_denial_rate(code_set):
            rates = [code_denial_rate.get(c, np.nan) for c in code_set]
            valid = [r for r in rates if not np.isnan(r)]
            return np.mean(valid) if valid else np.nan

        df["dispute_code_denial_rate"] = df["_code_set"].apply(mean_code_denial_rate)
    else:
        df["dispute_code_denial_rate"] = np.nan

    df.drop(columns=["_code_set"], inplace=True)

    info("dispute_code_count > 0",    (df["dispute_code_count"] > 0).sum(), n)
    for flag_col in DISPUTE_GROUPS:
        info(f"  {flag_col} = 1", df[flag_col].sum(), n)

    return df


# ---------------------------------------------------------------------------
# Feature Group 8 -- Distributor / Branch historical features
# ---------------------------------------------------------------------------

def feat_distributor_history(df: pd.DataFrame, headers: pd.DataFrame) -> pd.DataFrame:
    step("8  Distributor / Branch historical features")
    n = len(df)

    # Join distributor and branch IDs from headers if not already present
    if "CHPTRNR_XM" not in df.columns or "SUBBRANCH_XM" not in df.columns:
        hdr_ids = headers[["DONUM", "CHPTRNR_XM", "SUBBRANCH_XM"]].copy()
        hdr_ids["DONUM"] = hdr_ids["DONUM"].astype(str).str.strip()
        df_donum = df["DONUM"].astype(str).str.strip()
        # Use temporary key to avoid column collision
        df["_DONUM_key"] = df_donum
        hdr_ids = hdr_ids.rename(columns={"DONUM": "_DONUM_key"})
        df = df.merge(hdr_ids, on="_DONUM_key", how="left")
        df.drop(columns=["_DONUM_key"], inplace=True)

    # Compute per-distributor aggregates
    sbamt  = to_numeric_safe(df["SBAMT"])
    clamt  = to_numeric_safe(df["CLAMT"])
    calcv  = to_numeric_safe(df["CALCVAR_XM"])

    df["_is_approved"]     = df["ACTUAL_ACTION_CODE"].isin({"AC01", "AC02"}).astype(int)
    df["_is_resubmission"] = (df["ORIGN"].astype(str).str.strip().str.upper() == "R").astype(int)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["_var_pct"] = np.where(
            clamt.notna() & (clamt.abs() > 0.001),
            (calcv / clamt.abs()).clip(-5.0, 5.0),
            np.nan,
        )

    # Dispute diversity per item (count distinct codes on item, averaged per distributor)
    dispute_cols = [f"dc_{c}" for c in ALL_DISPUTE_CODES if f"dc_{c}" in df.columns]

    dist_stats = df.groupby("CHPTRNR_XM").agg(
        _dist_approval_rate   =("_is_approved",    "mean"),
        _dist_avg_var_pct     =("_var_pct",         "mean"),
        _dist_resubmission_rate=("_is_resubmission","mean"),
        _dist_item_count      =("_is_approved",    "count"),
    ).reset_index()

    # dispute diversity: number of distinct codes used by distributor
    if dispute_cols:
        dist_div = (
            df.groupby("CHPTRNR_XM")[dispute_cols]
            .sum()
            .gt(0)
            .sum(axis=1)
            .reset_index()
            .rename(columns={0: "_dist_dispute_diversity"})
        )
        dist_stats = dist_stats.merge(dist_div, on="CHPTRNR_XM", how="left")
    else:
        dist_stats["_dist_dispute_diversity"] = 0

    # days_since_last_claim: needs claim_date; compute per distributor
    if "claim_date" in df.columns:
        claim_dt = pd.to_datetime(df["claim_date"], errors="coerce")
        latest_date = claim_dt.max()
        dist_recency = (
            pd.DataFrame({"CHPTRNR_XM": df["CHPTRNR_XM"], "_cd": claim_dt})
            .groupby("CHPTRNR_XM")["_cd"]
            .max()
            .reset_index()
            .rename(columns={"_cd": "_last_claim_date"})
        )
        dist_recency["_days_since_last_claim"] = (
            latest_date - dist_recency["_last_claim_date"]
        ).dt.days
        dist_stats = dist_stats.merge(
            dist_recency[["CHPTRNR_XM", "_days_since_last_claim"]],
            on="CHPTRNR_XM", how="left"
        )
    else:
        dist_stats["_days_since_last_claim"] = np.nan

    # Merge distributor stats back to items
    df = df.merge(dist_stats, on="CHPTRNR_XM", how="left")

    # Rename to final feature names
    df.rename(columns={
        "_dist_approval_rate":      "distributor_approval_rate",
        "_dist_avg_var_pct":        "distributor_avg_variance_pct",
        "_dist_resubmission_rate":  "distributor_resubmission_rate",
        "_dist_dispute_diversity":  "distributor_dispute_diversity",
        "_days_since_last_claim":   "days_since_last_claim",
    }, inplace=True)

    # Drop temp columns
    df.drop(columns=["_is_approved", "_is_resubmission", "_var_pct",
                      "_dist_item_count"], inplace=True, errors="ignore")

    info("distributor_approval_rate valid",
         df["distributor_approval_rate"].notna().sum(), n)
    info("  mean distributor_approval_rate",
         None if df["distributor_approval_rate"].isna().all()
         else round(df["distributor_approval_rate"].mean(), 3))
    info("distributor_dispute_diversity valid",
         df["distributor_dispute_diversity"].notna().sum(), n)

    return df


# ---------------------------------------------------------------------------
# Feature manifest
# ---------------------------------------------------------------------------

FEATURE_MANIFEST = [
    # Group 1 -- Agreement
    ("agreement_determined",              "agreement", "bool",    "System resolved agreement ID"),
    ("agreement_provided_matches_det",    "agreement", "bool",    "Distributor's agreement matches system-resolved"),
    ("agreement_was_overridden",          "agreement", "bool",    "Agreement needed manual correction"),
    ("final_agreement_set",               "agreement", "bool",    "Final agreement exists for calculation"),
    # Group 2 -- Product
    ("product_determined",                "product",   "bool",    "System identified the product"),
    ("product_was_overridden",            "product",   "bool",    "Product needed manual correction"),
    ("product_group1",                    "product",   "category","Product hierarchy group 1"),
    # Group 3 -- Partner
    ("partner2_cleansing_complete",       "partner",   "bool",    "Sold-to end customer fully cleansed"),
    ("partner2_resolved",                 "partner",   "bool",    "Sold-to mapped to customer master"),
    ("partner3_cleansing_complete",       "partner",   "bool",    "Ship-to end customer fully cleansed"),
    ("partner3_resolved",                 "partner",   "bool",    "Ship-to mapped to customer master"),
    ("partner_name_similarity",           "partner",   "numeric", "Jaro-Winkler similarity of provided vs cleansed name"),
    # Group 4 -- UOM
    ("uom_determined",                    "uom",       "bool",    "System resolved unit of measure"),
    ("uom_provided_matches_det",          "uom",       "bool",    "Distributor UOM matches system UOM"),
    ("uom_was_overridden",                "uom",       "bool",    "UOM needed manual correction"),
    # Group 5 -- Pricing & Variance
    ("calc_variance",                     "pricing",   "numeric", "Absolute variance between submitted and calculated amount"),
    ("variance_within_tolerance",         "pricing",   "bool",    "Variance within allowed tolerance (ITMTL)"),
    ("variance_pct",                      "pricing",   "numeric", "Variance as fraction of calculated amount"),
    ("auto_adjustment_applied",           "pricing",   "bool",    "System applied an auto-adjustment"),
    ("submitted_contract_price_matches",  "pricing",   "bool",    "Submitted price matches determined contract price"),
    ("submitted_wac_matches",             "pricing",   "bool",    "Submitted WAC matches determined WAC"),
    ("accepted_amount_status",            "pricing",   "bool",    "A=1 accepted / R=0 rejected item status"),
    ("final_claim_amount",                "pricing",   "numeric", "Final payable amount (0 = denied)"),
    ("is_sale",                           "pricing",   "bool",    "CNTRB_XM = A (sale vs return)"),
    # Group 6 -- Date / Timeliness
    ("days_invoice_to_claim",             "date",      "numeric", "Days from invoice date to claim submission"),
    ("within_claim_window",               "date",      "bool",    f"Claim filed within {CLAIM_WINDOW_DAYS}-day window"),
    ("invoice_date_provided",             "date",      "bool",    "Distributor provided an invoice date"),
    ("invoice_date_overridden",           "date",      "bool",    "Invoice date was manually corrected"),
    ("is_resubmission",                   "date",      "bool",    "ORIGN = R (re-submitted item)"),
    ("claim_period_days",                 "date",      "numeric", "Length of claim period (TODAT - FRDAT)"),
    # Group 7 -- Dispute codes (summary)
    ("dispute_code_count",                "dispute",   "numeric", "Total number of dispute codes on item"),
    ("has_contract_dispute",              "dispute",   "bool",    "Any of: AA BB CC DD"),
    ("has_product_dispute",               "dispute",   "bool",    "Any of: KK LL MM NN"),
    ("has_customer_dispute",              "dispute",   "bool",    "Any of: FF GG HH II JJ"),
    ("has_distributor_dispute",           "dispute",   "bool",    "Any of: OO PP QQ XD"),
    ("has_price_dispute",                 "dispute",   "bool",    "Any of: SS UU XP ID NR"),
    ("has_uom_dispute",                   "dispute",   "bool",    "Any of: RR A3 A5"),
    ("has_date_dispute",                  "dispute",   "bool",    "Any of: EE A2 DD"),
    ("has_duplicate_flag",                "dispute",   "bool",    "YY present"),
    ("has_tolerance_adjustment",          "dispute",   "bool",    "TA present"),
    ("dispute_code_denial_rate",          "dispute",   "numeric", "Mean historical denial rate for codes on item"),
] + [
    (f"dc_{c}", "dispute_onehot", "bool", f"Dispute code {c} present")
    for c in ALL_DISPUTE_CODES
] + [
    # Group 8 -- Distributor history
    ("distributor_approval_rate",         "distributor", "numeric", "Historical item-level approval rate for distributor"),
    ("distributor_avg_variance_pct",      "distributor", "numeric", "Distributor average variance pct historically"),
    ("distributor_dispute_diversity",     "distributor", "numeric", "Number of distinct dispute codes used by distributor"),
    ("distributor_resubmission_rate",     "distributor", "numeric", "Fraction of distributor items that are re-submissions"),
    ("days_since_last_claim",             "distributor", "numeric", "Days since distributor last submitted a claim"),
]

# Keys kept in output but NOT used as model features
ID_COLS   = ["DONUM", "ITMNR", "CHPTRNR_XM", "SUBBRANCH_XM"]
LABEL_COL = "ACTUAL_ACTION_CODE"

# Columns to DROP from output (raw text / redundant / leakage)
DROP_COLS = [
    "PREDICTED_ACTION_CODE", "PREDICTION_CONFIDENCE_SCORE",
    "PREDICTION_EXPLANATION", "PREDICTION_STATUS",
    # cleaning intermediates
    "invoice_date_final", "invoice_date_source", "claim_date", "days_to_claim",
    # raw text address / name blobs (high-cardinality, not directly useful)
    "PTRNR2ADRL1_XM", "PTRNR2CLADRL1_XM",
]


def print_summary(df: pd.DataFrame, feature_names: list):
    banner("FEATURE ENGINEERING SUMMARY")
    n = len(df)
    info("Total items", n)
    info("Total feature columns produced", len(feature_names))

    groups = {}
    for fname, group, ftype, _ in FEATURE_MANIFEST:
        groups.setdefault(group, []).append(fname)

    print(f"\n  Feature count by group:")
    for g, cols in groups.items():
        present = [c for c in cols if c in df.columns]
        print(f"      {g:<20} {len(present):>3} features")

    print(f"\n  Label distribution ({LABEL_COL}):")
    for code, cnt in df[LABEL_COL].value_counts().sort_index().items():
        info(f"    {code}", cnt, n)

    print(f"\n{'=' * W}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run feature engineering Step 2.2.")
    parser.add_argument("--items",   default="sample_data/claim_items_cleaned.csv")
    parser.add_argument("--headers", default="sample_data/claim_headers_synthetic.csv")
    parser.add_argument("--codes",   default="sample_data/item_dispute_codes_synthetic.csv")
    parser.add_argument("--output",  default="sample_data/claim_items_features.csv")
    parser.add_argument("--manifest",default="sample_data/feature_manifest.csv")
    args = parser.parse_args()

    banner("STEP 2.2 -- FEATURE ENGINEERING")

    print(f"\n  Loading data...")
    items   = pd.read_csv(args.items,   dtype=str, low_memory=False)
    headers = pd.read_csv(args.headers, dtype=str, low_memory=False)
    codes   = pd.read_csv(args.codes,   dtype=str, low_memory=False)
    print(f"    Items loaded        : {len(items):,}")
    print(f"    Headers loaded      : {len(headers):,}")
    print(f"    Dispute rows loaded : {len(codes):,}")

    df = items.copy()

    # --- Run feature groups ---
    df = feat_agreement(df)
    df = feat_product(df)
    df = feat_partner(df)
    df = feat_uom(df)
    df = feat_pricing(df)
    df = feat_dates(df, headers)
    df = feat_dispute_codes(df, codes)
    df = feat_distributor_history(df, headers)

    # --- Build final feature list ---
    all_feature_names = [row[0] for row in FEATURE_MANIFEST if row[0] in df.columns]

    # --- Drop raw / redundant / leakage columns from output ---
    cols_to_keep = ID_COLS + [LABEL_COL] + all_feature_names
    cols_to_keep = [c for c in cols_to_keep if c in df.columns]
    # Deduplicate preserving order
    seen = set()
    cols_to_keep = [c for c in cols_to_keep if not (c in seen or seen.add(c))]

    df_out = df[cols_to_keep].copy()

    # Drop any extra raw cols explicitly listed
    df_out.drop(columns=[c for c in DROP_COLS if c in df_out.columns], inplace=True)

    # --- Save feature matrix ---
    df_out.to_csv(args.output, index=False)
    print(f"\n  Feature matrix saved -> {args.output}")
    print(f"  Shape: {df_out.shape[0]:,} rows x {df_out.shape[1]} columns")

    # --- Save feature manifest ---
    manifest_rows = [
        {"feature": name, "group": grp, "type": ftype, "description": desc}
        for name, grp, ftype, desc in FEATURE_MANIFEST
        if name in df_out.columns
    ]
    pd.DataFrame(manifest_rows).to_csv(args.manifest, index=False)
    print(f"  Feature manifest saved -> {args.manifest}")

    # --- Summary ---
    print_summary(df_out, all_feature_names)


if __name__ == "__main__":
    main()
