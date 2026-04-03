"""
Step 2.1 - Data Cleaning
Chargeback Claim Auto-Approval ML Model -- Medical Device Industry

Cleaning steps:
  A  Filter unlabeled (pending) items
  B  String normalization
  C  Date standardization and reconciliation
  D  Blank encoding for determined fields (informative missingness)
  E  Consistency checks and flagging
  F  Outlier detection on amount fields
  G  Currency normalization (no-op when all USD)

Input:
  sample_data/claim_items_synthetic.csv
  sample_data/claim_headers_synthetic.csv

Output:
  sample_data/claim_items_cleaned.csv
  Cleaning report printed to stdout

Usage:
  python data_cleaning.py
  python data_cleaning.py --items sample_data/claim_items_synthetic.csv
"""

import argparse
import sys
from datetime import datetime

import pandas as pd
import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

VALID_ACTION_CODES = {"AC01", "AC02", "AC03", "AC04", "AC05", "AC06", "AC07", "AC08"}

DETERMINED_FIELD_FLAGS = [
    ("DETMTRNR_XM",    "product_determined"),
    ("DETAGRMT_XM",    "agreement_determined"),
    ("DETUOM_XM",      "uom_determined"),
    ("PTRNR2FINAL_XM", "partner2_resolved"),
    ("PTRNR3FINAL_XM", "partner3_resolved"),
    ("DETPRGRM_XM",    "program_determined"),
    ("AGRMT",          "final_agreement_set"),
]

AMOUNT_FIELDS_FOR_OUTLIER = ["SBAMT", "CALCVAR_XM", "QUANTITY_XM", "NETPR"]

IQR_MULTIPLIER = 3.0   # conservative -- high-value medical devices are legitimate

BASE_CURRENCY  = "USD"

DATE_FORMATS = ["%Y%m%d", "%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y"]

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


def info(msg: str, count: int = None, total: int = None):
    if count is not None and total is not None:
        pct = f"{count / total * 100:.1f}%" if total > 0 else "N/A"
        print(f"      {msg:<50} {count:>6,}  ({pct})")
    elif count is not None:
        print(f"      {msg:<50} {count:>6,}")
    else:
        print(f"      {msg}")


def parse_date_flexible(s) -> datetime | None:
    """Try multiple date formats; return None if all fail."""
    if pd.isna(s) or str(s).strip() == "":
        return None
    s = str(s).strip()[:20]
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def to_date(s) -> datetime | None:
    """Parse YYYYMMDD dates (standard format used by determined/override fields)."""
    if pd.isna(s) or str(s).strip() == "":
        return None
    try:
        return datetime.strptime(str(s).strip()[:8], "%Y%m%d")
    except ValueError:
        return None


def is_blank(val) -> bool:
    return pd.isna(val) or str(val).strip() == ""


# ---------------------------------------------------------------------------
# Clean A -- Filter unlabeled items
# ---------------------------------------------------------------------------

def clean_a_filter_pending(df: pd.DataFrame, total_in: int) -> pd.DataFrame:
    step("A  Filter unlabeled / pending items")
    before = len(df)
    df = df[df["ACTUAL_ACTION_CODE"].isin(VALID_ACTION_CODES)].copy()
    excluded = before - len(df)
    info("Items excluded (no label / still pending)", excluded, total_in)
    info("Items retained for training", len(df), total_in)
    return df


# ---------------------------------------------------------------------------
# Clean B -- String normalization
# ---------------------------------------------------------------------------

def clean_b_strings(df: pd.DataFrame) -> pd.DataFrame:
    step("B  String normalization")
    str_cols = df.select_dtypes(include=["object", "str"]).columns.tolist()
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({"nan": None, "": None})
    info(f"String columns normalized (stripped + blank -> None)", len(str_cols))
    return df


# ---------------------------------------------------------------------------
# Clean C -- Date standardization and reconciliation
# ---------------------------------------------------------------------------

def clean_c_dates(df: pd.DataFrame, headers: pd.DataFrame) -> pd.DataFrame:
    step("C  Date standardization and reconciliation")

    # Bring DDATE from header if not already present
    if "DDATE" not in df.columns:
        df = df.merge(headers[["DONUM", "DDATE"]], on="DONUM", how="left")

    # C1: Parse PRVINVOICEDATE_XM (free-text string from distributor)
    df["_prv_inv_date"] = df["PRVINVOICEDATE_XM"].apply(parse_date_flexible)
    parse_failed = df["_prv_inv_date"].isna() & df["PRVINVOICEDATE_XM"].notna()
    info("PRVINVOICEDATE_XM parse failures", parse_failed.sum(), len(df))

    # C2: Reconcile invoice date hierarchy
    #     Override > Determined > Parsed Provided
    def reconcile_invoice_date(row):
        ovr = to_date(row.get("OVRINVOICEDATE_XM"))
        if ovr:
            return ovr, "override"
        det = to_date(row.get("INVOICEDATE_XM"))
        if det:
            return det, "determined"
        prv = row.get("_prv_inv_date")
        if prv:
            return prv, "parsed_provided"
        return None, "missing"

    reconciled = df.apply(reconcile_invoice_date, axis=1)
    df["invoice_date_final"]  = reconciled.apply(lambda x: x[0])
    df["invoice_date_source"] = reconciled.apply(lambda x: x[1])

    src_counts = df["invoice_date_source"].value_counts()
    for src, cnt in src_counts.items():
        info(f"  Invoice date source: {src}", cnt, len(df))

    missing_inv = (df["invoice_date_source"] == "missing").sum()
    info("Items with no resolvable invoice date (EE territory)", missing_inv, len(df))

    # C3: Derive days_to_claim
    df["claim_date"] = df["DDATE"].apply(to_date)
    df["days_to_claim"] = df.apply(
        lambda r: (r["claim_date"] - r["invoice_date_final"]).days
        if r["claim_date"] and r["invoice_date_final"] else None,
        axis=1
    )

    neg_days = (df["days_to_claim"].notna() & (df["days_to_claim"] < 0)).sum()
    info("Items with negative days_to_claim (invoice after claim date)", neg_days, len(df))

    # Drop working columns
    df.drop(columns=["_prv_inv_date"], inplace=True)

    return df


# ---------------------------------------------------------------------------
# Clean D -- Blank encoding for determined fields
# ---------------------------------------------------------------------------

def clean_d_blank_encoding(df: pd.DataFrame) -> pd.DataFrame:
    step("D  Blank encoding for determined fields")
    for src_col, flag_col in DETERMINED_FIELD_FLAGS:
        if src_col in df.columns:
            df[flag_col] = df[src_col].apply(lambda v: not is_blank(v))
            n_false = (~df[flag_col]).sum()
            info(f"  {flag_col} = False (unresolved)", n_false, len(df))
        else:
            df[flag_col] = False
            info(f"  {src_col} not found in data -- {flag_col} set False for all")
    return df


# ---------------------------------------------------------------------------
# Clean E -- Consistency checks
# ---------------------------------------------------------------------------

def clean_e_consistency(df: pd.DataFrame) -> pd.DataFrame:
    step("E  Consistency checks and flagging")

    checks = {}

    # E1: FINCHBAMT_XM > 0 when AASTS = R (accepted amount conflicts with rejected status)
    fin = pd.to_numeric(df["FINCHBAMT_XM"], errors="coerce").fillna(0)
    checks["amount_status_conflict"] = (fin > 0) & (df["AASTS"] == "R")

    # E2: Variance calc mismatch: CALCVAR_XM should equal round(SBAMT - CLAMT, 2)
    sbamt = pd.to_numeric(df["SBAMT"],      errors="coerce")
    clamt = pd.to_numeric(df["CLAMT"],      errors="coerce")
    calcv = pd.to_numeric(df["CALCVAR_XM"], errors="coerce")
    expected_var = (sbamt - clamt).round(2)
    checks["variance_calc_mismatch"] = (
        clamt.notna() & (clamt > 0) &
        calcv.notna() & expected_var.notna() &
        ((calcv - expected_var).abs() > 0.05)
    )

    # E3: Negative or zero quantity on sale items
    qty = pd.to_numeric(df["QUANTITY_XM"], errors="coerce")
    checks["negative_sale_quantity"] = (df["CNTRB_XM"] == "A") & (qty <= 0)

    # E4: PO date after invoice date
    po_dates  = df["PODATE_XM"].apply(to_date)
    inv_dates = df["invoice_date_final"] if "invoice_date_final" in df.columns \
                else df["INVOICEDATE_XM"].apply(to_date)
    checks["po_after_invoice"] = po_dates.notna() & inv_dates.notna() & (po_dates > inv_dates)

    # E5: Ship date after invoice date
    ship_dates = df["SHIPDATE_XM"].apply(to_date)
    checks["ship_after_invoice"] = ship_dates.notna() & inv_dates.notna() & (ship_dates > inv_dates)

    # E6: Invoice date after claim date (negative days_to_claim)
    if "days_to_claim" in df.columns:
        checks["invoice_after_claim"] = df["days_to_claim"].notna() & (df["days_to_claim"] < 0)
    else:
        checks["invoice_after_claim"] = pd.Series(False, index=df.index)

    # E7: Re-submission missing reference
    checks["resubmission_missing_ref"] = (
        (df["ORIGN"] == "R") &
        (df["REFDC"].apply(is_blank) | df["REFIT"].apply(is_blank))
    )

    # E8: WAC >= contract price (no rebate payable)
    distyprc  = pd.to_numeric(df["DISTYPRC_XM"],  errors="coerce")
    finctrpr  = pd.to_numeric(df["FINCTRPR_XM"],  errors="coerce")
    checks["wac_exceeds_contract_price"] = (
        distyprc.notna() & finctrpr.notna() & (finctrpr > 0) & (distyprc >= finctrpr)
    )

    # E9: Zero or negative submitted amount
    checks["zero_submitted_amount"] = sbamt.notna() & (sbamt <= 0)

    # Apply all flags
    total_flagged = 0
    for flag_name, mask in checks.items():
        df[flag_name] = mask.astype(bool)
        cnt = mask.sum()
        total_flagged += cnt
        info(f"  {flag_name}", cnt, len(df))

    any_flag = pd.DataFrame(checks).any(axis=1)
    info("Items with at least one consistency flag", any_flag.sum(), len(df))

    return df


# ---------------------------------------------------------------------------
# Clean F -- Outlier detection
# ---------------------------------------------------------------------------

def clean_f_outliers(df: pd.DataFrame) -> pd.DataFrame:
    step("F  Outlier detection on amount fields")

    outlier_mask = pd.Series(False, index=df.index)
    for col in AMOUNT_FIELDS_FOR_OUTLIER:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) < 10:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lo  = q1 - IQR_MULTIPLIER * iqr
        hi  = q3 + IQR_MULTIPLIER * iqr
        col_series = pd.to_numeric(df[col], errors="coerce")
        col_outlier = col_series.notna() & ((col_series < lo) | (col_series > hi))
        outlier_mask |= col_outlier
        info(f"  {col}: [{lo:.2f}, {hi:.2f}]  outliers", col_outlier.sum(), len(df))

    df["amount_outlier"] = outlier_mask
    info("Items flagged as outliers (any amount field)", outlier_mask.sum(), len(df))
    return df


# ---------------------------------------------------------------------------
# Clean G -- Currency normalization
# ---------------------------------------------------------------------------

def clean_g_currency(df: pd.DataFrame) -> pd.DataFrame:
    step("G  Currency normalization")
    non_usd = df["CURCY"].notna() & (df["CURCY"] != BASE_CURRENCY)
    info(f"Items not in {BASE_CURRENCY} (require exchange rate conversion)", non_usd.sum(), len(df))
    if non_usd.sum() == 0:
        info("All items already in USD -- no conversion needed")
    else:
        info("NOTE: implement exchange rate lookup before production use")
    return df


# ---------------------------------------------------------------------------
# Cleaning report summary
# ---------------------------------------------------------------------------

def print_summary(total_in: int, df_out: pd.DataFrame):
    banner("CLEANING REPORT SUMMARY")
    total_out = len(df_out)
    info("Total items loaded (input)", total_in)
    info("Total items in cleaned output", total_out)
    info("Items removed", total_in - total_out)

    consistency_flags = [
        "amount_status_conflict", "variance_calc_mismatch", "negative_sale_quantity",
        "po_after_invoice", "ship_after_invoice", "invoice_after_claim",
        "resubmission_missing_ref", "wac_exceeds_contract_price", "zero_submitted_amount",
    ]
    determination_flags = [f for _, f in DETERMINED_FIELD_FLAGS]

    print(f"\n  Determination flags (informative blanks -> False):")
    for col in determination_flags:
        if col in df_out.columns:
            n_false = (~df_out[col]).sum()
            info(f"    {col} = False", n_false, total_out)

    print(f"\n  Consistency flags (kept as model features):")
    for col in consistency_flags:
        if col in df_out.columns:
            n = df_out[col].sum()
            info(f"    {col}", n, total_out)

    if "amount_outlier" in df_out.columns:
        print(f"\n  Amount outliers:")
        info("    amount_outlier = True", df_out["amount_outlier"].sum(), total_out)

    if "invoice_date_source" in df_out.columns:
        print(f"\n  Invoice date resolution:")
        for src, cnt in df_out["invoice_date_source"].value_counts().items():
            info(f"    source: {src}", cnt, total_out)

    print(f"\n  New columns added to cleaned output:")
    new_cols = (
        ["invoice_date_final", "invoice_date_source", "days_to_claim", "claim_date"]
        + determination_flags
        + consistency_flags
        + ["amount_outlier"]
    )
    for col in new_cols:
        if col in df_out.columns:
            print(f"      {col}")

    print(f"\n{'=' * W}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run data cleaning Step 2.1.")
    parser.add_argument("--items",    default="sample_data/claim_items_synthetic.csv")
    parser.add_argument("--headers",  default="sample_data/claim_headers_synthetic.csv")
    parser.add_argument("--output",   default="sample_data/claim_items_cleaned.csv")
    args = parser.parse_args()

    banner("STEP 2.1 -- DATA CLEANING")

    # Load
    print(f"\n  Loading data...")
    items   = pd.read_csv(args.items,   dtype=str, low_memory=False)
    headers = pd.read_csv(args.headers, dtype=str, low_memory=False)
    total_in = len(items)
    print(f"    Items loaded   : {total_in:,}")
    print(f"    Claims loaded  : {len(headers):,}")

    # Run cleaning pipeline
    df = items.copy()
    df = clean_a_filter_pending(df, total_in)
    df = clean_b_strings(df)
    df = clean_c_dates(df, headers)
    df = clean_d_blank_encoding(df)
    df = clean_e_consistency(df)
    df = clean_f_outliers(df)
    df = clean_g_currency(df)

    # Save
    df.to_csv(args.output, index=False)
    print(f"\n  Cleaned file saved -> {args.output}")

    # Summary
    print_summary(total_in, df)


if __name__ == "__main__":
    main()
