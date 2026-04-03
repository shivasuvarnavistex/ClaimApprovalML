"""
EDA Step 1.3 -- Exploratory Data Analysis
Chargeback Claim Auto-Approval ML Model -- Medical Device Industry

Covers:
  1.  Target label distribution
  2a. Distributor-level credibility metrics
  2b. Branch-level credibility metrics
  2c. Credibility score (composite) with tier assignment
  3.  Determination success rates
  4.  Provided vs. determined mismatches
  5.  Variance and pricing distribution
  6.  Dispute code analysis
  7.  Claim age and timeliness
  8.  Re-submission patterns
  9.  Partner cleansing quality
  10. Class imbalance check

Usage:
  python eda_step1_3.py
  python eda_step1_3.py --items sample_data/claim_items_synthetic.csv
"""

import argparse
import sys
from datetime import datetime

import pandas as pd

# Ensure UTF-8 output on Windows terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# -- Config --------------------------------------------------------------------

ACTION_CODE_LABELS = {
    "AC01": "Full Approval",
    "AC02": "Partial / Tolerance Adj.",
    "AC03": "Denied: Contract Issue",
    "AC04": "Denied: Product Issue",
    "AC05": "Denied: Customer Issue",
    "AC06": "Denied: Price Issue",
    "AC07": "Denied: Claim Too Old",
    "AC08": "Denied: Duplicate",
}

CREDIBILITY_WEIGHTS = {
    "approval_rate":           0.30,
    "agreement_match_rate":    0.20,
    "partner_cleansing_rate":  0.20,
    "product_resolution_rate": 0.15,
    "on_time_rate":            0.10,   # 1 − late_claim_rate
    "non_duplicate_rate":      0.05,   # 1 − duplicate_rate
}

CREDIBILITY_TIERS = [
    (0.80, "High   -- Reliable submitter"),
    (0.55, "Medium -- Generally reliable"),
    (0.30, "Low    -- Frequently inaccurate"),
    (0.00, "New/Unknown -- Insufficient history"),
]

MIN_CLAIMS_FOR_CREDIBILITY = 5   # fewer claims -> "New/Unknown" tier
LATE_CLAIM_DAYS = 90             # filing window in days

SECTION_WIDTH = 62


# -- Helpers -------------------------------------------------------------------

def section(title: str):
    print(f"\n{'=' * SECTION_WIDTH}")
    print(f"  {title}")
    print(f"{'=' * SECTION_WIDTH}")


def subsection(title: str):
    print(f"\n  -- {title}")


def pct(n, total):
    return f"{n / total * 100:.1f}%" if total > 0 else "N/A"


def parse_date(s):
    if pd.isna(s) or str(s).strip() == "":
        return pd.NaT
    try:
        return datetime.strptime(str(s).strip()[:8], "%Y%m%d")
    except Exception:
        return pd.NaT


def credibility_tier(score, n_claims):
    if n_claims < MIN_CLAIMS_FOR_CREDIBILITY:
        return "New/Unknown -- Insufficient history"
    for threshold, label in CREDIBILITY_TIERS:
        if score >= threshold:
            return label
    return "New/Unknown -- Insufficient history"


def compute_credibility(grp: pd.DataFrame) -> dict:
    n = len(grp)
    approval_rate          = (grp["ACTUAL_ACTION_CODE"] == "AC01").sum() / n
    agreement_match_rate   = (grp["agreement_match"] == True).sum() / n
    product_resolution_rate= (grp["DETMTRNR_XM"].notna() & (grp["DETMTRNR_XM"] != "")).sum() / n
    partner_cleansing_rate = (grp["PTRNR2CLEAN_XM"] == "X").sum() / n
    late_claim_rate        = (grp["ACTUAL_ACTION_CODE"] == "AC07").sum() / n
    duplicate_rate         = (grp["ACTUAL_ACTION_CODE"] == "AC08").sum() / n

    score = (
        CREDIBILITY_WEIGHTS["approval_rate"]           * approval_rate
      + CREDIBILITY_WEIGHTS["agreement_match_rate"]    * agreement_match_rate
      + CREDIBILITY_WEIGHTS["partner_cleansing_rate"]  * partner_cleansing_rate
      + CREDIBILITY_WEIGHTS["product_resolution_rate"] * product_resolution_rate
      + CREDIBILITY_WEIGHTS["on_time_rate"]            * (1 - late_claim_rate)
      + CREDIBILITY_WEIGHTS["non_duplicate_rate"]      * (1 - duplicate_rate)
    )

    return {
        "n_items":                 n,
        "approval_rate":           round(approval_rate, 4),
        "agreement_match_rate":    round(agreement_match_rate, 4),
        "product_resolution_rate": round(product_resolution_rate, 4),
        "partner_cleansing_rate":  round(partner_cleansing_rate, 4),
        "late_claim_rate":         round(late_claim_rate, 4),
        "duplicate_rate":          round(duplicate_rate, 4),
        "credibility_score":       round(score, 4),
        "credibility_tier":        credibility_tier(score, n),
    }


# -- Main EDA ------------------------------------------------------------------

def run_eda(items_path: str, headers_path: str, disputes_path: str):

    # -- Load data -------------------------------------------------------------
    print(f"\nLoading data...")
    items    = pd.read_csv(items_path,    dtype=str, low_memory=False)
    headers  = pd.read_csv(headers_path, dtype=str, low_memory=False)
    disputes = pd.read_csv(disputes_path, dtype=str, low_memory=False)

    # Numeric conversions
    for col in ["CALCVAR_XM", "CLAMT", "SBAMT", "ITMTL", "DISTYPRC_XM", "FINCTRPR_XM"]:
        if col in items.columns:
            items[col] = pd.to_numeric(items[col], errors="coerce")

    # Join header fields (DDATE, distributor, branch) onto items first
    hdr_cols = headers[["DONUM", "DDATE", "CHPTRNR_XM", "SUBBRANCH_XM"]].copy()
    items = items.merge(hdr_cols, on="DONUM", how="left")

    # Date conversion
    items["claim_date"]    = items["DDATE"].apply(parse_date)
    items["invoice_date"]  = items["INVOICEDATE_XM"].apply(parse_date)
    items["days_to_claim"] = (items["claim_date"] - items["invoice_date"]).dt.days

    # Derived flags
    items["agreement_match"] = (
        items["PRVAGRMT_XM"].str.strip() == items["DETAGRMT_XM"].str.strip()
    )
    items["product_resolved"]  = items["DETMTRNR_XM"].notna() & (items["DETMTRNR_XM"].str.strip() != "")
    items["partner2_cleansed"] = items["PTRNR2CLEAN_XM"].str.strip() == "X"
    items["partner2_resolved"] = items["PTRNR2FINAL_XM"].notna() & (items["PTRNR2FINAL_XM"].str.strip() != "")
    items["variance_pct"] = items.apply(
        lambda r: r["CALCVAR_XM"] / r["CLAMT"] if pd.notna(r["CLAMT"]) and r["CLAMT"] > 0 else None, axis=1
    )
    items["within_tolerance"] = items["CALCVAR_XM"] <= items["ITMTL"]
    items["is_resubmission"]  = items["ORIGN"].str.strip() == "R"

    total_items = len(items)
    print(f"  Items loaded   : {total_items:,}")
    print(f"  Claims loaded  : {len(headers):,}")
    print(f"  Disputes loaded: {len(disputes):,}")

    # ═══════════════════════════════════════════════════════════════════════════
    section("ANALYSIS 1 -- TARGET LABEL DISTRIBUTION")
    # ═══════════════════════════════════════════════════════════════════════════

    dist = items["ACTUAL_ACTION_CODE"].value_counts().sort_index()
    print(f"\n  {'Code':<6} {'Label':<28} {'Count':>7}  {'%':>6}  {'Imbalance Flag'}")
    print(f"  {'-'*5} {'-'*27} {'-'*7}  {'-'*6}  {'-'*20}")
    for code, cnt in dist.items():
        p = cnt / total_items * 100
        label = ACTION_CODE_LABELS.get(code, code)
        flag  = "! Consider oversampling" if p < 3 else ""
        print(f"  {code:<6} {label:<28} {cnt:>7,}  {p:>5.1f}%  {flag}")
    print(f"\n  Total items: {total_items:,}")

    # ═══════════════════════════════════════════════════════════════════════════
    section("ANALYSIS 2a -- DISTRIBUTOR-LEVEL CREDIBILITY")
    # ═══════════════════════════════════════════════════════════════════════════

    dist_cred = items.groupby("CHPTRNR_XM").apply(compute_credibility).reset_index()
    dist_cred.columns = ["CHPTRNR_XM", "metrics"]
    dist_cred = pd.concat(
        [dist_cred["CHPTRNR_XM"], dist_cred["metrics"].apply(pd.Series)], axis=1
    )

    print(f"\n  {'Distributor':<16} {'Items':>6}  {'Approval':>8}  {'Agr Match':>9}  "
          f"{'Prod Res':>8}  {'Ptnr Clns':>9}  {'Late%':>6}  {'Dup%':>5}  "
          f"{'Score':>6}  Tier")
    print(f"  {'-'*15} {'-'*6}  {'-'*8}  {'-'*9}  {'-'*8}  {'-'*9}  "
          f"{'-'*6}  {'-'*5}  {'-'*6}  {'-'*30}")

    for _, row in dist_cred.sort_values("credibility_score", ascending=False).iterrows():
        print(
            f"  {row['CHPTRNR_XM']:<16} {int(row['n_items']):>6,}  "
            f"{row['approval_rate']:>7.1%}  {row['agreement_match_rate']:>8.1%}  "
            f"{row['product_resolution_rate']:>8.1%}  {row['partner_cleansing_rate']:>8.1%}  "
            f"{row['late_claim_rate']:>5.1%}  {row['duplicate_rate']:>4.1%}  "
            f"{row['credibility_score']:>6.4f}  {row['credibility_tier']}"
        )

    # ═══════════════════════════════════════════════════════════════════════════
    section("ANALYSIS 2b -- BRANCH-LEVEL CREDIBILITY")
    # ═══════════════════════════════════════════════════════════════════════════

    branch_cred = (
        items.groupby(["CHPTRNR_XM", "SUBBRANCH_XM"])
        .apply(compute_credibility)
        .reset_index()
    )
    branch_cred.columns = ["CHPTRNR_XM", "SUBBRANCH_XM", "metrics"]
    branch_cred = pd.concat(
        [branch_cred[["CHPTRNR_XM", "SUBBRANCH_XM"]],
         branch_cred["metrics"].apply(pd.Series)], axis=1
    )

    # Merge distributor score for deviation calculation
    dist_scores = dist_cred[["CHPTRNR_XM", "approval_rate"]].rename(
        columns={"approval_rate": "dist_approval_rate"}
    )
    branch_cred = branch_cred.merge(dist_scores, on="CHPTRNR_XM", how="left")
    branch_cred["branch_deviation"] = (
        branch_cred["approval_rate"] - branch_cred["dist_approval_rate"]
    ).round(4)

    def deviation_flag(d):
        if d < -0.15: return "! Outlier - low performer"
        if d >  0.15: return "+ Outperformer"
        return ""

    print(f"\n  {'Distributor':<16} {'Branch':<12} {'Items':>5}  "
          f"{'Approval':>8}  {'Deviation':>9}  {'Score':>6}  Note")
    print(f"  {'-'*15} {'-'*11} {'-'*5}  {'-'*8}  {'-'*9}  {'-'*6}  {'-'*25}")

    for _, row in branch_cred.sort_values(
        ["CHPTRNR_XM", "credibility_score"], ascending=[True, False]
    ).iterrows():
        flag = deviation_flag(row["branch_deviation"])
        print(
            f"  {row['CHPTRNR_XM']:<16} {str(row['SUBBRANCH_XM']):<12} "
            f"{int(row['n_items']):>5,}  "
            f"{row['approval_rate']:>7.1%}  "
            f"{row['branch_deviation']:>+8.1%}  "
            f"{row['credibility_score']:>6.4f}  {flag}"
        )

    # ═══════════════════════════════════════════════════════════════════════════
    section("ANALYSIS 2c -- CREDIBILITY SCORE TIER SUMMARY")
    # ═══════════════════════════════════════════════════════════════════════════

    subsection("Distributor tiers")
    tier_dist = dist_cred["credibility_tier"].value_counts()
    for tier, cnt in tier_dist.items():
        print(f"    {cnt:>3} distributor(s)  ->  {tier}")

    subsection("Branch tiers")
    tier_branch = branch_cred["credibility_tier"].value_counts()
    for tier, cnt in tier_branch.items():
        print(f"    {cnt:>3} branch(es)      ->  {tier}")

    subsection("Outlier branches (deviation < −15%)")
    outliers = branch_cred[branch_cred["branch_deviation"] < -0.15][
        ["CHPTRNR_XM", "SUBBRANCH_XM", "approval_rate", "branch_deviation", "credibility_score"]
    ]
    if outliers.empty:
        print("    None found.")
    else:
        print(outliers.to_string(index=False))

    # ═══════════════════════════════════════════════════════════════════════════
    section("ANALYSIS 3 -- DETERMINATION SUCCESS RATES")
    # ═══════════════════════════════════════════════════════════════════════════

    checks = [
        ("Product resolved    (DETMTRNR_XM populated)", "product_resolved"),
        ("Partner2 cleansed   (PTRNR2CLEAN_XM = X)",    "partner2_cleansed"),
        ("Partner2 resolved   (PTRNR2FINAL_XM set)",    "partner2_resolved"),
    ]
    # Agreement determination
    agr_det = (items["DETAGRMT_XM"].notna() & (items["DETAGRMT_XM"].str.strip() != "")).sum()
    uom_det = (items["DETUOM_XM"].notna()   & (items["DETUOM_XM"].str.strip()   != "")).sum()

    print(f"\n  {'Check':<45} {'Yes':>7}  {'%':>7}")
    print(f"  {'-'*44} {'-'*7}  {'-'*7}")
    print(f"  {'Agreement determined (DETAGRMT_XM populated)':<45} {agr_det:>7,}  {pct(agr_det, total_items):>7}")
    print(f"  {'UOM determined       (DETUOM_XM populated)':<45} {uom_det:>7,}  {pct(uom_det, total_items):>7}")
    for label, col in checks:
        n = items[col].sum()
        print(f"  {label:<45} {n:>7,}  {pct(n, total_items):>7}")

    subsection("Product resolution rate by distributor (bottom 3)")
    prod_by_dist = (
        items.groupby("CHPTRNR_XM")["product_resolved"]
        .mean().round(4).sort_values().head(3)
    )
    for dist_id, rate in prod_by_dist.items():
        print(f"    {dist_id:<18}  {rate:.1%}")

    # ═══════════════════════════════════════════════════════════════════════════
    section("ANALYSIS 4 -- PROVIDED vs. DETERMINED MISMATCHES")
    # ═══════════════════════════════════════════════════════════════════════════

    agr_mismatch = (~items["agreement_match"] & items["DETAGRMT_XM"].notna()
                    & (items["DETAGRMT_XM"].str.strip() != "")).sum()
    uom_mismatch = (
        items["PRVUOM_XM"].notna()
        & items["DETUOM_XM"].notna()
        & (items["PRVUOM_XM"].str.strip() != items["DETUOM_XM"].str.strip())
    ).sum()

    print(f"\n  {'Mismatch':<50} {'Count':>7}  {'%':>7}")
    print(f"  {'-'*49} {'-'*7}  {'-'*7}")
    print(f"  {'Agreement: PRVAGRMT_XM ≠ DETAGRMT_XM':<50} {agr_mismatch:>7,}  {pct(agr_mismatch, total_items):>7}")
    print(f"  {'UOM:       PRVUOM_XM   ≠ DETUOM_XM':<50} {uom_mismatch:>7,}  {pct(uom_mismatch, total_items):>7}")

    subsection("Agreement mismatch rate by distributor (top 3 worst)")
    agr_mis_by_dist = items.groupby("CHPTRNR_XM").apply(
        lambda g: (~g["agreement_match"] & g["DETAGRMT_XM"].notna()
                   & (g["DETAGRMT_XM"].str.strip() != "")).mean()
    ).sort_values(ascending=False).round(4).head(3)
    for dist_id, rate in agr_mis_by_dist.items():
        print(f"    {dist_id:<18}  {rate:.1%} mismatch rate")

    # ═══════════════════════════════════════════════════════════════════════════
    section("ANALYSIS 5 -- VARIANCE & PRICING DISTRIBUTION")
    # ═══════════════════════════════════════════════════════════════════════════

    var_items = items[items["CLAMT"] > 0]["CALCVAR_XM"].dropna()
    within_tol = items["within_tolerance"].sum()
    wac_issue  = (
        items["DISTYPRC_XM"].notna() & items["FINCTRPR_XM"].notna()
        & (items["DISTYPRC_XM"] >= items["FINCTRPR_XM"])
        & (items["FINCTRPR_XM"] > 0)
    ).sum()

    print(f"\n  Variance (CALCVAR_XM) stats:")
    print(f"    Mean   : {var_items.mean():>10.2f}")
    print(f"    Median : {var_items.median():>10.2f}")
    print(f"    Max    : {var_items.max():>10.2f}")
    print(f"    Min    : {var_items.min():>10.2f}")
    print(f"\n  Within tolerance (CALCVAR_XM <= ITMTL) : {within_tol:>6,}  {pct(within_tol, total_items):>7}")
    print(f"  WAC >= contract price (-> AC06 risk)    : {wac_issue:>6,}  {pct(wac_issue, total_items):>7}")

    subsection("Average variance % by distributor (top 3 highest)")
    var_by_dist = items.groupby("CHPTRNR_XM")["variance_pct"].mean().dropna().sort_values(ascending=False).round(4).head(3)
    for dist_id, v in var_by_dist.items():
        print(f"    {dist_id:<18}  avg variance {v:.1%}")

    # ═══════════════════════════════════════════════════════════════════════════
    section("ANALYSIS 6 -- DISPUTE CODE ANALYSIS")
    # ═══════════════════════════════════════════════════════════════════════════

    if "DISPUTE_CODE" in disputes.columns:
        d_items = disputes.merge(
            items[["DONUM", "ITMNR", "ACTUAL_ACTION_CODE", "CHPTRNR_XM"]],
            on=["DONUM", "ITMNR"], how="left"
        )
        code_freq = d_items["DISPUTE_CODE"].value_counts().head(15)
        print(f"\n  Top 15 most frequent dispute codes:")
        print(f"  {'Code':<6} {'Count':>7}  {'%':>6}")
        print(f"  {'-'*5} {'-'*7}  {'-'*6}")
        for code, cnt in code_freq.items():
            print(f"  {code:<6} {cnt:>7,}  {pct(cnt, len(d_items)):>6}")

        subsection("Dispute codes by distributor (item-level occurrence %)")
        dist_disp = (
            d_items.groupby(["CHPTRNR_XM", "DISPUTE_CODE"]).size()
            .reset_index(name="count")
        )
        dist_totals = d_items.groupby("CHPTRNR_XM").size().reset_index(name="total")
        dist_disp = dist_disp.merge(dist_totals, on="CHPTRNR_XM")
        dist_disp["pct"] = (dist_disp["count"] / dist_disp["total"] * 100).round(1)
        top_dist_disp = dist_disp.sort_values("pct", ascending=False).head(10)
        print(f"\n  {'Distributor':<16} {'Code':<6} {'Count':>6}  {'%':>6}")
        print(f"  {'-'*15} {'-'*5} {'-'*6}  {'-'*6}")
        for _, row in top_dist_disp.iterrows():
            print(f"  {row['CHPTRNR_XM']:<16} {row['DISPUTE_CODE']:<6} {int(row['count']):>6,}  {row['pct']:>5.1f}%")

    # ═══════════════════════════════════════════════════════════════════════════
    section("ANALYSIS 7 -- CLAIM AGE & TIMELINESS")
    # ═══════════════════════════════════════════════════════════════════════════

    age = items["days_to_claim"].dropna()
    within_30  = (age <=  30).sum()
    within_60  = (age <=  60).sum()
    within_90  = (age <=  90).sum()
    beyond_90  = (age >   90).sum()

    print(f"\n  Days from invoice to claim -- summary:")
    print(f"    Mean   : {age.mean():>7.1f} days")
    print(f"    Median : {age.median():>7.1f} days")
    print(f"    Max    : {age.max():>7.1f} days")
    print(f"\n  Filing window breakdown:")
    print(f"    Within  30 days : {within_30:>6,}  {pct(within_30, len(age))}")
    print(f"    Within  60 days : {within_60:>6,}  {pct(within_60, len(age))}")
    print(f"    Within  90 days : {within_90:>6,}  {pct(within_90, len(age))}")
    print(f"    Beyond  90 days : {beyond_90:>6,}  {pct(beyond_90, len(age))}  ← AC07 risk")

    subsection("Late claim rate by distributor (top 3)")
    late_by_dist = (
        items[items["days_to_claim"].notna()]
        .groupby("CHPTRNR_XM")
        .apply(lambda g: (g["days_to_claim"] > LATE_CLAIM_DAYS).mean())
        .sort_values(ascending=False).round(4).head(3)
    )
    for dist_id, rate in late_by_dist.items():
        print(f"    {dist_id:<18}  {rate:.1%} late")

    # ═══════════════════════════════════════════════════════════════════════════
    section("ANALYSIS 8 -- RE-SUBMISSION PATTERNS")
    # ═══════════════════════════════════════════════════════════════════════════

    n_resub = items["is_resubmission"].sum()
    resub_items = items[items["is_resubmission"]]
    resub_success = (resub_items["ACTUAL_ACTION_CODE"] == "AC01").sum()

    print(f"\n  Re-submissions (ORIGN = R) : {n_resub:>6,}  {pct(n_resub, total_items)}")
    if n_resub > 0:
        print(f"  Re-submission success rate : {pct(resub_success, n_resub):>7}  (got AC01 on re-submit)")

    subsection("Re-submission rate by distributor (top 3)")
    resub_by_dist = (
        items.groupby("CHPTRNR_XM")["is_resubmission"]
        .mean().sort_values(ascending=False).round(4).head(3)
    )
    for dist_id, rate in resub_by_dist.items():
        print(f"    {dist_id:<18}  {rate:.1%} of items are re-submissions")

    # ═══════════════════════════════════════════════════════════════════════════
    section("ANALYSIS 9 -- PARTNER CLEANSING QUALITY")
    # ═══════════════════════════════════════════════════════════════════════════

    p2_cleansed  = items["partner2_cleansed"].sum()
    p2_resolved  = items["partner2_resolved"].sum()
    p2_fail_deny = (
        (~items["partner2_cleansed"]) & (items["ACTUAL_ACTION_CODE"] == "AC05")
    ).sum()

    print(f"\n  Partner2 cleansing complete (PTRNR2CLEAN_XM = X) : {p2_cleansed:>6,}  {pct(p2_cleansed, total_items)}")
    print(f"  Partner2 resolved to master (PTRNR2FINAL_XM set) : {p2_resolved:>6,}  {pct(p2_resolved, total_items)}")
    print(f"  Cleansing failure + AC05 denial                  : {p2_fail_deny:>6,}  {pct(p2_fail_deny, total_items)}")

    subsection("Partner cleansing rate by distributor (bottom 3)")
    clns_by_dist = (
        items.groupby("CHPTRNR_XM")["partner2_cleansed"]
        .mean().sort_values().round(4).head(3)
    )
    for dist_id, rate in clns_by_dist.items():
        print(f"    {dist_id:<18}  {rate:.1%} cleansing success rate")

    # ═══════════════════════════════════════════════════════════════════════════
    section("ANALYSIS 10 -- CLASS IMBALANCE CHECK")
    # ═══════════════════════════════════════════════════════════════════════════

    print(f"\n  Action code distribution (with imbalance flags):")
    dist2 = items["ACTUAL_ACTION_CODE"].value_counts().sort_index()
    print(f"\n  {'Code':<6} {'Count':>7}  {'%':>6}  Recommendation")
    print(f"  {'-'*5} {'-'*7}  {'-'*6}  {'-'*40}")
    for code, cnt in dist2.items():
        p = cnt / total_items * 100
        if p < 2:
            rec = "! SMOTE or class_weight - severely underrepresented"
        elif p < 5:
            rec = "~ Consider class_weight='balanced'"
        else:
            rec = "OK Adequate representation"
        print(f"  {code:<6} {cnt:>7,}  {p:>5.1f}%  {rec}")

    subsection("Distributor representation in training data")
    dist_rep = items.groupby("CHPTRNR_XM").size().sort_values()
    for dist_id, cnt in dist_rep.items():
        flag = "! Under-represented" if cnt < 100 else ""
        print(f"    {dist_id:<18}  {cnt:>5,} items  {flag}")

    # ═══════════════════════════════════════════════════════════════════════════
    section("SUMMARY -- CREDIBILITY SCORES FOR ML FEATURE USE")
    # ═══════════════════════════════════════════════════════════════════════════

    print(f"\n  These distributor and branch credibility scores become")
    print(f"  input features in Phase 2 Feature Engineering:\n")
    print(f"  Distributor features:")
    print(f"    dist_credibility_score, dist_approval_rate,")
    print(f"    dist_agreement_match_rate, dist_partner_cleansing_rate,")
    print(f"    dist_late_claim_rate, dist_duplicate_rate")
    print(f"\n  Branch features:")
    print(f"    branch_credibility_score, branch_approval_rate,")
    print(f"    branch_deviation_from_dist_avg")
    print(f"\n  Compute these on the training window only (no leakage).")
    print(f"  Update incrementally in production as claims are resolved.\n")
    print(f"{'=' * SECTION_WIDTH}\n")


# -- Entry point ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run EDA Step 1.3 on claim data.")
    parser.add_argument("--items",    default="sample_data/claim_items_synthetic.csv")
    parser.add_argument("--headers",  default="sample_data/claim_headers_synthetic.csv")
    parser.add_argument("--disputes", default="sample_data/item_dispute_codes_synthetic.csv")
    args = parser.parse_args()

    run_eda(args.items, args.headers, args.disputes)


if __name__ == "__main__":
    main()
