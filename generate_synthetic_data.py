"""
Synthetic Chargeback Claim Data Generator
Medical Device Industry — Distributor-to-Manufacturer Chargeback Claims

Generates three CSV files in sample_data/:
  claim_headers_synthetic.csv
  claim_items_synthetic.csv
  item_dispute_codes_synthetic.csv

Usage:
  python generate_synthetic_data.py              # default: 3000 claims
  python generate_synthetic_data.py --claims 500 --seed 99

Requirements:
  pip install faker pandas numpy
"""

import argparse
import os
import random
from datetime import date, timedelta

import numpy as np
import pandas as pd
from faker import Faker

fake = Faker("en_US")

# ── Reference Data ────────────────────────────────────────────────────────────

DISTRIBUTORS = [
    ("MEDLINE-US",    ["MEDS-CHI", "MEDS-LA",  "MEDS-NYC"]),
    ("CARDHLTH-US",   ["CARD-ATL", "CARD-DAL", "CARD-SEA"]),
    ("OWMINNR-US",    ["OWM-DAL",  "OWM-PHX",  "OWM-BOS"]),
    ("HENRYSCHN-US",  ["HSCH-NYC", "HSCH-MIA", "HSCH-DEN"]),
    ("MCKSSN-US",     ["MCKN-SF",  "MCKN-HOU", "MCKN-CHI"]),
    ("CONCORD-US",    ["CONC-COL", "CONC-STL", "CONC-IND"]),
]

PRODUCTS = {
    "SURG": [
        ("MDTK-SST-10MM",   "BX",  85.00,  120.00),
        ("JNJ-ETHCN-SUTUR", "BX",  60.00,   90.00),
        ("STRY-DRILL-5MM",  "EA", 110.00,  155.00),
        ("BD-SYRNG-10ML",   "BX",  15.00,   22.00),
        ("MDTK-CLIP-APP",   "EA",  45.00,   65.00),
    ],
    "ORTH": [
        ("STRY-HIP-IMPL",   "EA", 900.00, 1200.00),
        ("STRY-KNEE-SYS",   "EA", 800.00, 1100.00),
        ("MDTK-ORT-SCWSET", "ST", 420.00,  580.00),
        ("JNJ-DPUY-ACET",   "EA", 750.00,  950.00),
        ("STRY-SPIN-ROD",   "EA", 350.00,  480.00),
    ],
    "CARD": [
        ("BSCI-STN-CRN",    "EA", 290.00,  380.00),
        ("BSCI-DEF-ICD",    "EA", 350.00,  450.00),
        ("BSCI-PM-DNTL",    "EA", 270.00,  370.00),
        ("MDTK-CATH-ABL",   "EA", 180.00,  250.00),
        ("ABT-STNT-XNCE",   "EA", 310.00,  400.00),
    ],
    "CATH": [
        ("MDTK-CTH-16FR",   "CS",  75.00,  105.00),
        ("BD-PICCC-4FR",    "EA",  95.00,  130.00),
        ("BAXT-IV-SET",     "CS",  40.00,   58.00),
        ("MDTK-CTH-CENT",   "EA", 120.00,  165.00),
    ],
    "NEUR": [
        ("JNJ-CDRM-SPNL",   "EA", 185.00,  260.00),
        ("MDTK-DBS-LEAD",   "EA", 420.00,  560.00),
        ("BSCI-NURO-GEN",   "EA", 380.00,  500.00),
    ],
    "DIAG": [
        ("MDTK-CGM-SENSR",  "EA",  75.00,  110.00),
        ("ABT-LIBRE-3",     "EA",  65.00,   95.00),
        ("BD-GLUCO-MNT",    "EA",  45.00,   68.00),
    ],
    "INFP": [
        ("MDTK-INS-PUMP",   "EA", 850.00, 1100.00),
        ("BAXT-INF-CTRL",   "EA", 620.00,  820.00),
        ("BDMS-ALARS-IV",   "EA", 480.00,  650.00),
    ],
    "ROBT": [
        ("MDTK-RBTC-ARM",   "EA", 780.00, 1050.00),
        ("STRY-MAKO-HIP",   "EA", 920.00, 1200.00),
        ("JNJ-VERB-KNEE",   "EA", 860.00, 1100.00),
    ],
}

END_CUSTOMERS = [
    ("MAYO-US-001",    "Mayo Clinic Rochester",            "200 First St SW",       "Rochester",  "MN", "55905"),
    ("HCA-US-MEM001",  "HCA Medical Center West Memphis",  "1265 Union Ave",        "Memphis",    "TN", "38104"),
    ("ASC-US-CHI001",  "Ascension Saint Mary Chicago",     "2233 W Division St",    "Chicago",    "IL", "60622"),
    ("CSH-US-PHX001",  "CommonSpirit Holy Cross Phoenix",  "1551 E Thomas Rd",      "Phoenix",    "AZ", "85014"),
    ("TNET-US-DAL01",  "Tenet Health Dallas",              "2727 E Lemmon Ave",     "Dallas",     "TX", "75204"),
    ("UHS-US-LVG001",  "Universal Health Las Vegas",       "3186 S Maryland Pkwy",  "Las Vegas",  "NV", "89109"),
    ("PROS-US-BOS001", "ProHealth Boston",                 "55 Fruit St",           "Boston",     "MA", "02114"),
    ("RUSH-US-CHI001", "Rush University Medical",          "1620 W Harrison St",    "Chicago",    "IL", "60612"),
    ("EMRY-US-ATL001", "Emory University Hospital",        "1364 Clifton Rd NE",    "Atlanta",    "GA", "30322"),
    ("OHSU-US-PDX001", "OHSU Medical Center",              "3181 SW Sam Jackson",   "Portland",   "OR", "97239"),
    ("VANDY-US-NSH01", "Vanderbilt University Medical",    "1211 Medical Ctr Dr",   "Nashville",  "TN", "37232"),
    ("UCLA-US-LAX001", "UCLA Medical Center",              "757 Westwood Plaza",    "Los Angeles","CA", "90095"),
]

VALID_AGREEMENTS = [
    "AGR-HCA-23001", "AGR-BSCI-23001", "AGR-STRY-23001", "AGR-JNJ-24001",
    "AGR-MDTK-24001", "AGR-BD-23001",  "AGR-BAXT-23001", "AGR-ABT-24001",
    "AGR-HCA-24001",  "AGR-ASC-23001", "AGR-CSH-24001",  "AGR-TNET-23001",
    "AGR-UCLA-24001", "AGR-VANDY-23001",
]

INVALID_AGREEMENTS = [
    "GPO-OLD-2021-EXP", "GPO-INV-REF-999", "AGR-NOTFOUND-01",
    "GPO-FUTURE-2027",  "AGR-EXPIRED-2020",
]

PROGRAMS = [
    "HCA-GPO-PROG", "BSCI-PROG-01", "STRY-GPO-PROG", "JNJ-GPO-PROG",
    "MDTK-GPO-PROG", "BD-GPO-PROG",  "BAXT-GPO-PROG", "ABT-GPO-PROG",
]

BUSINESS_UNITS = ["MDEV", "MDEV", "MDEV", "SURG", "CARD"]  # weighted toward MDEV

# Action code target distribution
ACTION_CODE_WEIGHTS = {
    "AC01": 0.54,
    "AC02": 0.12,
    "AC03": 0.10,
    "AC04": 0.08,
    "AC05": 0.07,
    "AC06": 0.04,
    "AC07": 0.03,
    "AC08": 0.02,
}

# Dispute codes that accompany each action code (code, description)
DISPUTE_MAP = {
    "AC01": [],
    "AC02": [("SS", "Contract Price Missing Or Incorrect"), ("TA", "Tolerance Adjustment")],
    "AC03": [
        ("CC", "Contract Referenced Has Expired"),
        ("BB", "Contract Number Referenced Incorrect / Unable To Identify"),
        ("AA", "Contract Number Not Provided By Rebator"),
        ("DD", "Contract Not Yet In Force At Time Of Sale"),
    ],
    "AC04": [
        ("KK", "Product Not Covered On Contract"),
        ("NN", "Product Number Missing Or Invalid"),
        ("LL", "Product Expired From Contract Referenced"),
        ("MM", "Product Not Yet Eligible"),
    ],
    "AC05": [
        ("FF", "Customer Not Covered On Contract / ID Does Not Exist in GPO Roster"),
        ("JJ", "Customer Number Referenced ID Or Address Invalid"),
        ("GG", "Customer GPO/IDN Membership Expired"),
        ("HH", "Customer Not Yet Eligible For Contract Referenced"),
        ("II", "Customer Number Referenced ID Or Address Missing"),
    ],
    "AC06": [
        ("UU", "Unit Cost Missing Or Incorrect / Acquisition Price Reported Incorrect"),
        ("NR", "No Rebate / Zero Dollar Rebate"),
        ("SS", "Contract Price Missing Or Incorrect"),
        ("XP", "Incorrect Price For UOM Used"),
    ],
    "AC07": [("A2", "Line Item Too Old")],
    "AC08": [("YY", "Duplicate Chargeback Request/Transaction")],
}

CONFIDENCE_RANGES = {
    "AC01": (0.92, 0.9999),
    "AC02": (0.72, 0.9499),
    "AC03": (0.88, 0.9999),
    "AC04": (0.80, 0.9499),
    "AC05": (0.75, 0.9499),
    "AC06": (0.70, 0.9499),
    "AC07": (0.93, 0.9999),
    "AC08": (0.95, 0.9999),
}

ITEM_STATUS_BY_ACTION = {
    "AC01": "3",  # Processed / Approved
    "AC02": "5",  # Partially Processed
    "AC03": "6",  # Denied
    "AC04": "6",
    "AC05": "6",
    "AC06": "6",
    "AC07": "6",
    "AC08": "6",
}


# ── Helper functions ──────────────────────────────────────────────────────────

def rand_date(start: date, end: date) -> date:
    delta = (end - start).days
    return start + timedelta(days=random.randint(0, max(delta, 0)))


def fmt_date(d: date) -> str:
    return d.strftime("%Y%m%d")


def claim_id(n: int) -> str:
    return f"CL{n:07d}"


def item_number(n: int) -> str:
    return f"{n:06d}"


def round2(v: float) -> float:
    return round(v, 2)


def round3(v: float) -> float:
    return round(v, 3)


def pick_action_code() -> str:
    codes = list(ACTION_CODE_WEIGHTS.keys())
    weights = list(ACTION_CODE_WEIGHTS.values())
    return random.choices(codes, weights=weights, k=1)[0]


# ── Item builders — each scenario produces a consistent set of field values ──

def build_item_ac01(claim_id_val, item_num, claim_date, dist_id, busunit):
    """Full approval — all determinations succeed, zero variance."""
    grp = random.choice(list(PRODUCTS.keys()))
    prod_id, uom, contract_price, wac = random.choice(PRODUCTS[grp])
    qty = round(random.uniform(1, 20), 3)
    agreement = random.choice(VALID_AGREEMENTS)
    program = random.choice(PROGRAMS)
    cust = random.choice(END_CUSTOMERS)
    invoice_date = rand_date(claim_date - timedelta(days=60), claim_date - timedelta(days=5))
    ship_date = invoice_date - timedelta(days=random.randint(1, 5))
    po_date = ship_date - timedelta(days=random.randint(1, 10))
    submitted_amount = round2(qty * contract_price)
    calc_variance = 0.00
    confidence = round(random.uniform(*CONFIDENCE_RANGES["AC01"]), 4)

    return dict(
        DONUM=claim_id_val, ITMNR=item_number(item_num),
        CNTRB="A", ITSTS=ITEM_STATUS_BY_ACTION["AC01"],
        NETVL=submitted_amount, CURCY="USD", NETPR=contract_price,
        ORIGN="O", REFDC="", REFIT="",
        DETMTRNR_XM=prod_id, OVRMTRNR_XM="",
        PRDGRP1H_XM=grp, PRDGRP4HE_XM=grp,
        QUANTITY_XM=qty, PRVUOM_XM=uom, DETUOM_XM=uom, OVRUOM_XM="", ITMUN=uom,
        REPORTDAT_XM=fmt_date(invoice_date),
        PTRNR2PRVID_XM=cust[0], PTRNR2NAME_XM=cust[1], PTRNR2CLNAME_XM=cust[1],
        PTRNR2ADRL1_XM=cust[2], PTRNR2CLADRL1_XM=cust[2],
        PTRNR2CITY_XM=cust[3], PTRNR2CLCITY_XM=cust[3],
        PTRNR2COUNTRY_XM="United States", PTRNR2CLCOUNTRY_XM="USA",
        PTRNR2REGION_XM=cust[4], PTRNR2CLREGION_XM=cust[4],
        PTRNR2POSTAL_XM=cust[5], PTRNR2CLPOSTAL_XM=cust[5],
        PTRNR2CLEAN_XM="X", PTRNR2FINAL_XM=cust[0],
        PTRNR3PRVID_XM="", PTRNR3NAME_XM="", PTRNR3CLNAME_XM="",
        PTRNR3CITY_XM="", PTRNR3CLCITY_XM="",
        PTRNR3COUNTRY_XM="", PTRNR3CLCOUNTRY_XM="",
        PTRNR3REGION_XM="", PTRNR3CLREGION_XM="",
        PTRNR3POSTAL_XM="", PTRNR3CLPOSTAL_XM="",
        PTRNR3CLEAN_XM="X", PTRNR3FINAL_XM="",
        PRVINVOICEDATE_XM=fmt_date(invoice_date), OVRINVOICEDATE_XM="",
        INVOICEDATE_XM=fmt_date(invoice_date),
        INVOICITM_XM=f"{item_num:05d}", INVOICNUM_XM=f"INV-{fake.numerify('########')}",
        SHIPDATE_XM=fmt_date(ship_date),
        PONUM_XM=f"PO-{fake.numerify('########')}", PODATE_XM=fmt_date(po_date),
        BSDAT=fmt_date(invoice_date),
        CNTRB_XM="A", DBMENUM_XM=f"DM-{fake.numerify('########')}", EXTIT_XM=f"{item_num:05d}",
        TRANFIELD1_XM=grp[:4], TRANFIELD2_XM="", BUSUNIT_XM=busunit,
        PRVPRGRM_XM=program, DETPRGRM_XM=program[:10],
        PRVAGRMT_XM=agreement, DETAGRMT_XM=agreement, OVRAGRMT_XM="", AGRMT=agreement,
        SATRANTYPE_XM="CHBK",
        SUBCONPRC_XM=contract_price, DISTYPRC_XM=wac,
        SBAMT=submitted_amount, CLAMT=submitted_amount, AASTS="A", OVAMT=0,
        FINCHBAMT_XM=round3(submitted_amount), FINCTRPR_XM=round3(contract_price),
        FINWAC_XM=round3(wac), DTDCAG_XM="WACLIST-01",
        ITMTL=0.000, AAAMT=0.000, CALCVAR_XM=calc_variance,
        ACTUAL_ACTION_CODE="AC01",
        PREDICTION_CONFIDENCE_SCORE=confidence,
        PREDICTION_EXPLANATION=(
            f"Agreement determined ({agreement}); product resolved ({prod_id}); "
            f"partner cleansed and matched ({cust[0]}); zero variance; within claim window."
        ),
        PREDICTION_STATUS="Auto Applied" if confidence >= 0.95 else "Escalated for Manual Review",
    )


def build_item_ac02(claim_id_val, item_num, claim_date, dist_id, busunit):
    """Partial approval — submitted price exceeds contract; tolerance adjustment applied."""
    grp = random.choice(list(PRODUCTS.keys()))
    prod_id, uom, contract_price, wac = random.choice(PRODUCTS[grp])
    qty = round(random.uniform(1, 15), 3)
    agreement = random.choice(VALID_AGREEMENTS)
    program = random.choice(PROGRAMS)
    cust = random.choice(END_CUSTOMERS)
    invoice_date = rand_date(claim_date - timedelta(days=55), claim_date - timedelta(days=5))
    ship_date = invoice_date - timedelta(days=random.randint(1, 5))
    po_date = ship_date - timedelta(days=random.randint(1, 10))
    # Submitted price is higher than contract price by a small %
    overcharge_pct = random.uniform(0.02, 0.12)
    submitted_price = round2(contract_price * (1 + overcharge_pct))
    submitted_amount = round2(qty * submitted_price)
    calc_amount = round2(qty * contract_price)
    calc_variance = round2(submitted_amount - calc_amount)
    tolerance = round3(calc_amount * 0.05)
    aa_amt = round3(min(calc_variance, tolerance))
    final_amt = round3(calc_amount + aa_amt)
    confidence = round(random.uniform(*CONFIDENCE_RANGES["AC02"]), 4)

    return dict(
        DONUM=claim_id_val, ITMNR=item_number(item_num),
        CNTRB="A", ITSTS=ITEM_STATUS_BY_ACTION["AC02"],
        NETVL=submitted_amount, CURCY="USD", NETPR=submitted_price,
        ORIGN="O", REFDC="", REFIT="",
        DETMTRNR_XM=prod_id, OVRMTRNR_XM="",
        PRDGRP1H_XM=grp, PRDGRP4HE_XM=grp,
        QUANTITY_XM=qty, PRVUOM_XM=uom, DETUOM_XM=uom, OVRUOM_XM="", ITMUN=uom,
        REPORTDAT_XM=fmt_date(invoice_date),
        PTRNR2PRVID_XM=cust[0], PTRNR2NAME_XM=cust[1], PTRNR2CLNAME_XM=cust[1],
        PTRNR2ADRL1_XM=cust[2], PTRNR2CLADRL1_XM=cust[2],
        PTRNR2CITY_XM=cust[3], PTRNR2CLCITY_XM=cust[3],
        PTRNR2COUNTRY_XM="United States", PTRNR2CLCOUNTRY_XM="USA",
        PTRNR2REGION_XM=cust[4], PTRNR2CLREGION_XM=cust[4],
        PTRNR2POSTAL_XM=cust[5], PTRNR2CLPOSTAL_XM=cust[5],
        PTRNR2CLEAN_XM="X", PTRNR2FINAL_XM=cust[0],
        PTRNR3PRVID_XM="", PTRNR3NAME_XM="", PTRNR3CLNAME_XM="",
        PTRNR3CITY_XM="", PTRNR3CLCITY_XM="",
        PTRNR3COUNTRY_XM="", PTRNR3CLCOUNTRY_XM="",
        PTRNR3REGION_XM="", PTRNR3CLREGION_XM="",
        PTRNR3POSTAL_XM="", PTRNR3CLPOSTAL_XM="",
        PTRNR3CLEAN_XM="X", PTRNR3FINAL_XM="",
        PRVINVOICEDATE_XM=fmt_date(invoice_date), OVRINVOICEDATE_XM="",
        INVOICEDATE_XM=fmt_date(invoice_date),
        INVOICITM_XM=f"{item_num:05d}", INVOICNUM_XM=f"INV-{fake.numerify('########')}",
        SHIPDATE_XM=fmt_date(ship_date),
        PONUM_XM=f"PO-{fake.numerify('########')}", PODATE_XM=fmt_date(po_date),
        BSDAT=fmt_date(invoice_date),
        CNTRB_XM="A", DBMENUM_XM=f"DM-{fake.numerify('########')}", EXTIT_XM=f"{item_num:05d}",
        TRANFIELD1_XM=grp[:4], TRANFIELD2_XM="", BUSUNIT_XM=busunit,
        PRVPRGRM_XM=program, DETPRGRM_XM=program[:10],
        PRVAGRMT_XM=agreement, DETAGRMT_XM=agreement, OVRAGRMT_XM="", AGRMT=agreement,
        SATRANTYPE_XM="CHBK",
        SUBCONPRC_XM=submitted_price, DISTYPRC_XM=wac,
        SBAMT=submitted_amount, CLAMT=calc_amount, AASTS="A", OVAMT=0,
        FINCHBAMT_XM=final_amt, FINCTRPR_XM=round3(contract_price),
        FINWAC_XM=round3(wac), DTDCAG_XM="WACLIST-01",
        ITMTL=tolerance, AAAMT=aa_amt, CALCVAR_XM=calc_variance,
        ACTUAL_ACTION_CODE="AC02",
        PREDICTION_CONFIDENCE_SCORE=confidence,
        PREDICTION_EXPLANATION=(
            f"Dispute SS: submitted contract price {submitted_price} exceeds determined price "
            f"{contract_price}; variance {calc_variance:.2f} adjusted within tolerance (TA). "
            f"Partial payment {final_amt:.3f} applicable."
        ),
        PREDICTION_STATUS="Auto Applied" if confidence >= 0.95 else "Escalated for Manual Review",
    )


def build_item_ac03(claim_id_val, item_num, claim_date, dist_id, busunit):
    """Denied — contract/agreement issue."""
    grp = random.choice(list(PRODUCTS.keys()))
    prod_id, uom, contract_price, wac = random.choice(PRODUCTS[grp])
    qty = round(random.uniform(1, 10), 3)
    invalid_agr = random.choice(INVALID_AGREEMENTS)
    program = random.choice(PROGRAMS)
    cust = random.choice(END_CUSTOMERS)
    invoice_date = rand_date(claim_date - timedelta(days=50), claim_date - timedelta(days=5))
    ship_date = invoice_date - timedelta(days=random.randint(1, 5))
    po_date = ship_date - timedelta(days=random.randint(1, 10))
    submitted_amount = round2(qty * contract_price)
    dispute = random.choice(DISPUTE_MAP["AC03"])
    confidence = round(random.uniform(*CONFIDENCE_RANGES["AC03"]), 4)

    return dict(
        DONUM=claim_id_val, ITMNR=item_number(item_num),
        CNTRB="A", ITSTS=ITEM_STATUS_BY_ACTION["AC03"],
        NETVL=submitted_amount, CURCY="USD", NETPR=contract_price,
        ORIGN="O", REFDC="", REFIT="",
        DETMTRNR_XM=prod_id, OVRMTRNR_XM="",
        PRDGRP1H_XM=grp, PRDGRP4HE_XM=grp,
        QUANTITY_XM=qty, PRVUOM_XM=uom, DETUOM_XM=uom, OVRUOM_XM="", ITMUN=uom,
        REPORTDAT_XM=fmt_date(invoice_date),
        PTRNR2PRVID_XM=cust[0], PTRNR2NAME_XM=cust[1], PTRNR2CLNAME_XM=cust[1],
        PTRNR2ADRL1_XM=cust[2], PTRNR2CLADRL1_XM=cust[2],
        PTRNR2CITY_XM=cust[3], PTRNR2CLCITY_XM=cust[3],
        PTRNR2COUNTRY_XM="United States", PTRNR2CLCOUNTRY_XM="USA",
        PTRNR2REGION_XM=cust[4], PTRNR2CLREGION_XM=cust[4],
        PTRNR2POSTAL_XM=cust[5], PTRNR2CLPOSTAL_XM=cust[5],
        PTRNR2CLEAN_XM="X", PTRNR2FINAL_XM=cust[0],
        PTRNR3PRVID_XM="", PTRNR3NAME_XM="", PTRNR3CLNAME_XM="",
        PTRNR3CITY_XM="", PTRNR3CLCITY_XM="",
        PTRNR3COUNTRY_XM="", PTRNR3CLCOUNTRY_XM="",
        PTRNR3REGION_XM="", PTRNR3CLREGION_XM="",
        PTRNR3POSTAL_XM="", PTRNR3CLPOSTAL_XM="",
        PTRNR3CLEAN_XM="X", PTRNR3FINAL_XM="",
        PRVINVOICEDATE_XM=fmt_date(invoice_date), OVRINVOICEDATE_XM="",
        INVOICEDATE_XM=fmt_date(invoice_date),
        INVOICITM_XM=f"{item_num:05d}", INVOICNUM_XM=f"INV-{fake.numerify('########')}",
        SHIPDATE_XM=fmt_date(ship_date),
        PONUM_XM=f"PO-{fake.numerify('########')}", PODATE_XM=fmt_date(po_date),
        BSDAT=fmt_date(invoice_date),
        CNTRB_XM="A", DBMENUM_XM=f"DM-{fake.numerify('########')}", EXTIT_XM=f"{item_num:05d}",
        TRANFIELD1_XM=grp[:4], TRANFIELD2_XM="", BUSUNIT_XM=busunit,
        PRVPRGRM_XM=program, DETPRGRM_XM="",
        PRVAGRMT_XM=invalid_agr, DETAGRMT_XM="", OVRAGRMT_XM="", AGRMT="",
        SATRANTYPE_XM="CHBK",
        SUBCONPRC_XM=contract_price, DISTYPRC_XM=wac,
        SBAMT=submitted_amount, CLAMT=0.00, AASTS="R", OVAMT=0,
        FINCHBAMT_XM=0.000, FINCTRPR_XM=0.000,
        FINWAC_XM=0.000, DTDCAG_XM="",
        ITMTL=0.000, AAAMT=0.000, CALCVAR_XM=submitted_amount,
        ACTUAL_ACTION_CODE="AC03",
        PREDICTION_CONFIDENCE_SCORE=confidence,
        PREDICTION_EXPLANATION=(
            f"Dispute {dispute[0]}: {dispute[1]}. "
            f"Provided agreement {invalid_agr} could not be validated in manufacturer contract file."
        ),
        PREDICTION_STATUS="Auto Applied" if confidence >= 0.95 else "Escalated for Manual Review",
    )


def build_item_ac04(claim_id_val, item_num, claim_date, dist_id, busunit):
    """Denied — product not identified or not on contract."""
    grp = random.choice(list(PRODUCTS.keys()))
    prod_id, uom, contract_price, wac = random.choice(PRODUCTS[grp])
    qty = round(random.uniform(1, 10), 3)
    agreement = random.choice(VALID_AGREEMENTS)
    program = random.choice(PROGRAMS)
    cust = random.choice(END_CUSTOMERS)
    invoice_date = rand_date(claim_date - timedelta(days=50), claim_date - timedelta(days=5))
    ship_date = invoice_date - timedelta(days=random.randint(1, 5))
    po_date = ship_date - timedelta(days=random.randint(1, 10))
    submitted_amount = round2(qty * contract_price)
    dispute = random.choice(DISPUTE_MAP["AC04"])
    # Product not determined — blank DETMTRNR_XM
    confidence = round(random.uniform(*CONFIDENCE_RANGES["AC04"]), 4)

    return dict(
        DONUM=claim_id_val, ITMNR=item_number(item_num),
        CNTRB="A", ITSTS=ITEM_STATUS_BY_ACTION["AC04"],
        NETVL=submitted_amount, CURCY="USD", NETPR=contract_price,
        ORIGN="O", REFDC="", REFIT="",
        DETMTRNR_XM="", OVRMTRNR_XM="",          # Product unresolved
        PRDGRP1H_XM=grp, PRDGRP4HE_XM=grp,
        QUANTITY_XM=qty, PRVUOM_XM=uom, DETUOM_XM=uom, OVRUOM_XM="", ITMUN=uom,
        REPORTDAT_XM=fmt_date(invoice_date),
        PTRNR2PRVID_XM=cust[0], PTRNR2NAME_XM=cust[1], PTRNR2CLNAME_XM=cust[1],
        PTRNR2ADRL1_XM=cust[2], PTRNR2CLADRL1_XM=cust[2],
        PTRNR2CITY_XM=cust[3], PTRNR2CLCITY_XM=cust[3],
        PTRNR2COUNTRY_XM="United States", PTRNR2CLCOUNTRY_XM="USA",
        PTRNR2REGION_XM=cust[4], PTRNR2CLREGION_XM=cust[4],
        PTRNR2POSTAL_XM=cust[5], PTRNR2CLPOSTAL_XM=cust[5],
        PTRNR2CLEAN_XM="X", PTRNR2FINAL_XM=cust[0],
        PTRNR3PRVID_XM="", PTRNR3NAME_XM="", PTRNR3CLNAME_XM="",
        PTRNR3CITY_XM="", PTRNR3CLCITY_XM="",
        PTRNR3COUNTRY_XM="", PTRNR3CLCOUNTRY_XM="",
        PTRNR3REGION_XM="", PTRNR3CLREGION_XM="",
        PTRNR3POSTAL_XM="", PTRNR3CLPOSTAL_XM="",
        PTRNR3CLEAN_XM="X", PTRNR3FINAL_XM="",
        PRVINVOICEDATE_XM=fmt_date(invoice_date), OVRINVOICEDATE_XM="",
        INVOICEDATE_XM=fmt_date(invoice_date),
        INVOICITM_XM=f"{item_num:05d}", INVOICNUM_XM=f"INV-{fake.numerify('########')}",
        SHIPDATE_XM=fmt_date(ship_date),
        PONUM_XM=f"PO-{fake.numerify('########')}", PODATE_XM=fmt_date(po_date),
        BSDAT=fmt_date(invoice_date),
        CNTRB_XM="A", DBMENUM_XM=f"DM-{fake.numerify('########')}", EXTIT_XM=f"{item_num:05d}",
        TRANFIELD1_XM=grp[:4], TRANFIELD2_XM="", BUSUNIT_XM=busunit,
        PRVPRGRM_XM=program, DETPRGRM_XM=program[:10],
        PRVAGRMT_XM=agreement, DETAGRMT_XM=agreement, OVRAGRMT_XM="", AGRMT=agreement,
        SATRANTYPE_XM="CHBK",
        SUBCONPRC_XM=contract_price, DISTYPRC_XM=wac,
        SBAMT=submitted_amount, CLAMT=0.00, AASTS="R", OVAMT=0,
        FINCHBAMT_XM=0.000, FINCTRPR_XM=0.000,
        FINWAC_XM=0.000, DTDCAG_XM="",
        ITMTL=0.000, AAAMT=0.000, CALCVAR_XM=submitted_amount,
        ACTUAL_ACTION_CODE="AC04",
        PREDICTION_CONFIDENCE_SCORE=confidence,
        PREDICTION_EXPLANATION=(
            f"Dispute {dispute[0]}: {dispute[1]}. "
            f"DETMTRNR_XM could not be resolved; product cannot be validated on agreement {agreement}."
        ),
        PREDICTION_STATUS="Auto Applied" if confidence >= 0.95 else "Escalated for Manual Review",
    )


def build_item_ac05(claim_id_val, item_num, claim_date, dist_id, busunit):
    """Denied — end customer not eligible or cleansing failed."""
    grp = random.choice(list(PRODUCTS.keys()))
    prod_id, uom, contract_price, wac = random.choice(PRODUCTS[grp])
    qty = round(random.uniform(1, 10), 3)
    agreement = random.choice(VALID_AGREEMENTS)
    program = random.choice(PROGRAMS)
    cust = random.choice(END_CUSTOMERS)
    invoice_date = rand_date(claim_date - timedelta(days=50), claim_date - timedelta(days=5))
    ship_date = invoice_date - timedelta(days=random.randint(1, 5))
    po_date = ship_date - timedelta(days=random.randint(1, 10))
    submitted_amount = round2(qty * contract_price)
    dispute = random.choice(DISPUTE_MAP["AC05"])
    confidence = round(random.uniform(*CONFIDENCE_RANGES["AC05"]), 4)

    return dict(
        DONUM=claim_id_val, ITMNR=item_number(item_num),
        CNTRB="A", ITSTS=ITEM_STATUS_BY_ACTION["AC05"],
        NETVL=submitted_amount, CURCY="USD", NETPR=contract_price,
        ORIGN="O", REFDC="", REFIT="",
        DETMTRNR_XM=prod_id, OVRMTRNR_XM="",
        PRDGRP1H_XM=grp, PRDGRP4HE_XM=grp,
        QUANTITY_XM=qty, PRVUOM_XM=uom, DETUOM_XM=uom, OVRUOM_XM="", ITMUN=uom,
        REPORTDAT_XM=fmt_date(invoice_date),
        # Cleansing incomplete — provided name only, cleansed fields empty
        PTRNR2PRVID_XM=cust[0], PTRNR2NAME_XM=cust[1], PTRNR2CLNAME_XM="",
        PTRNR2ADRL1_XM=cust[2], PTRNR2CLADRL1_XM="",
        PTRNR2CITY_XM=cust[3], PTRNR2CLCITY_XM="",
        PTRNR2COUNTRY_XM="United States", PTRNR2CLCOUNTRY_XM="USA",
        PTRNR2REGION_XM=cust[4], PTRNR2CLREGION_XM="",
        PTRNR2POSTAL_XM=cust[5], PTRNR2CLPOSTAL_XM="",
        PTRNR2CLEAN_XM="F", PTRNR2FINAL_XM="",       # Cleansing failed
        PTRNR3PRVID_XM="", PTRNR3NAME_XM="", PTRNR3CLNAME_XM="",
        PTRNR3CITY_XM="", PTRNR3CLCITY_XM="",
        PTRNR3COUNTRY_XM="", PTRNR3CLCOUNTRY_XM="",
        PTRNR3REGION_XM="", PTRNR3CLREGION_XM="",
        PTRNR3POSTAL_XM="", PTRNR3CLPOSTAL_XM="",
        PTRNR3CLEAN_XM="F", PTRNR3FINAL_XM="",
        PRVINVOICEDATE_XM=fmt_date(invoice_date), OVRINVOICEDATE_XM="",
        INVOICEDATE_XM=fmt_date(invoice_date),
        INVOICITM_XM=f"{item_num:05d}", INVOICNUM_XM=f"INV-{fake.numerify('########')}",
        SHIPDATE_XM=fmt_date(ship_date),
        PONUM_XM=f"PO-{fake.numerify('########')}", PODATE_XM=fmt_date(po_date),
        BSDAT=fmt_date(invoice_date),
        CNTRB_XM="A", DBMENUM_XM=f"DM-{fake.numerify('########')}", EXTIT_XM=f"{item_num:05d}",
        TRANFIELD1_XM=grp[:4], TRANFIELD2_XM="", BUSUNIT_XM=busunit,
        PRVPRGRM_XM=program, DETPRGRM_XM=program[:10],
        PRVAGRMT_XM=agreement, DETAGRMT_XM=agreement, OVRAGRMT_XM="", AGRMT=agreement,
        SATRANTYPE_XM="CHBK",
        SUBCONPRC_XM=contract_price, DISTYPRC_XM=wac,
        SBAMT=submitted_amount, CLAMT=0.00, AASTS="R", OVAMT=0,
        FINCHBAMT_XM=0.000, FINCTRPR_XM=0.000,
        FINWAC_XM=0.000, DTDCAG_XM="",
        ITMTL=0.000, AAAMT=0.000, CALCVAR_XM=submitted_amount,
        ACTUAL_ACTION_CODE="AC05",
        PREDICTION_CONFIDENCE_SCORE=confidence,
        PREDICTION_EXPLANATION=(
            f"Dispute {dispute[0]}: {dispute[1]}. "
            f"Partner2 cleansing incomplete (PTRNR2CLEAN_XM=F); PTRNR2FINAL_XM not resolved."
        ),
        PREDICTION_STATUS="Auto Applied" if confidence >= 0.95 else "Escalated for Manual Review",
    )


def build_item_ac06(claim_id_val, item_num, claim_date, dist_id, busunit):
    """Denied — WAC equals or exceeds contract price; no rebate payable."""
    grp = random.choice(list(PRODUCTS.keys()))
    prod_id, uom, contract_price, wac = random.choice(PRODUCTS[grp])
    # Make WAC >= contract price to trigger NR
    inflated_wac = round2(contract_price * random.uniform(1.0, 1.15))
    qty = round(random.uniform(1, 10), 3)
    agreement = random.choice(VALID_AGREEMENTS)
    program = random.choice(PROGRAMS)
    cust = random.choice(END_CUSTOMERS)
    invoice_date = rand_date(claim_date - timedelta(days=50), claim_date - timedelta(days=5))
    ship_date = invoice_date - timedelta(days=random.randint(1, 5))
    po_date = ship_date - timedelta(days=random.randint(1, 10))
    submitted_amount = round2(qty * contract_price)
    dispute = random.choice(DISPUTE_MAP["AC06"])
    confidence = round(random.uniform(*CONFIDENCE_RANGES["AC06"]), 4)

    return dict(
        DONUM=claim_id_val, ITMNR=item_number(item_num),
        CNTRB="A", ITSTS=ITEM_STATUS_BY_ACTION["AC06"],
        NETVL=submitted_amount, CURCY="USD", NETPR=contract_price,
        ORIGN="O", REFDC="", REFIT="",
        DETMTRNR_XM=prod_id, OVRMTRNR_XM="",
        PRDGRP1H_XM=grp, PRDGRP4HE_XM=grp,
        QUANTITY_XM=qty, PRVUOM_XM=uom, DETUOM_XM=uom, OVRUOM_XM="", ITMUN=uom,
        REPORTDAT_XM=fmt_date(invoice_date),
        PTRNR2PRVID_XM=cust[0], PTRNR2NAME_XM=cust[1], PTRNR2CLNAME_XM=cust[1],
        PTRNR2ADRL1_XM=cust[2], PTRNR2CLADRL1_XM=cust[2],
        PTRNR2CITY_XM=cust[3], PTRNR2CLCITY_XM=cust[3],
        PTRNR2COUNTRY_XM="United States", PTRNR2CLCOUNTRY_XM="USA",
        PTRNR2REGION_XM=cust[4], PTRNR2CLREGION_XM=cust[4],
        PTRNR2POSTAL_XM=cust[5], PTRNR2CLPOSTAL_XM=cust[5],
        PTRNR2CLEAN_XM="X", PTRNR2FINAL_XM=cust[0],
        PTRNR3PRVID_XM="", PTRNR3NAME_XM="", PTRNR3CLNAME_XM="",
        PTRNR3CITY_XM="", PTRNR3CLCITY_XM="",
        PTRNR3COUNTRY_XM="", PTRNR3CLCOUNTRY_XM="",
        PTRNR3REGION_XM="", PTRNR3CLREGION_XM="",
        PTRNR3POSTAL_XM="", PTRNR3CLPOSTAL_XM="",
        PTRNR3CLEAN_XM="X", PTRNR3FINAL_XM="",
        PRVINVOICEDATE_XM=fmt_date(invoice_date), OVRINVOICEDATE_XM="",
        INVOICEDATE_XM=fmt_date(invoice_date),
        INVOICITM_XM=f"{item_num:05d}", INVOICNUM_XM=f"INV-{fake.numerify('########')}",
        SHIPDATE_XM=fmt_date(ship_date),
        PONUM_XM=f"PO-{fake.numerify('########')}", PODATE_XM=fmt_date(po_date),
        BSDAT=fmt_date(invoice_date),
        CNTRB_XM="A", DBMENUM_XM=f"DM-{fake.numerify('########')}", EXTIT_XM=f"{item_num:05d}",
        TRANFIELD1_XM=grp[:4], TRANFIELD2_XM="", BUSUNIT_XM=busunit,
        PRVPRGRM_XM=program, DETPRGRM_XM=program[:10],
        PRVAGRMT_XM=agreement, DETAGRMT_XM=agreement, OVRAGRMT_XM="", AGRMT=agreement,
        SATRANTYPE_XM="CHBK",
        SUBCONPRC_XM=contract_price, DISTYPRC_XM=inflated_wac,
        SBAMT=submitted_amount, CLAMT=0.00, AASTS="R", OVAMT=0,
        FINCHBAMT_XM=0.000, FINCTRPR_XM=round3(contract_price),
        FINWAC_XM=round3(inflated_wac), DTDCAG_XM="WACLIST-01",
        ITMTL=0.000, AAAMT=0.000, CALCVAR_XM=submitted_amount,
        ACTUAL_ACTION_CODE="AC06",
        PREDICTION_CONFIDENCE_SCORE=confidence,
        PREDICTION_EXPLANATION=(
            f"Dispute {dispute[0]}: {dispute[1]}. "
            f"Submitted distributor WAC {inflated_wac} equals or exceeds contract price {contract_price}; "
            f"no chargeback payable."
        ),
        PREDICTION_STATUS="Auto Applied" if confidence >= 0.95 else "Escalated for Manual Review",
    )


def build_item_ac07(claim_id_val, item_num, claim_date, dist_id, busunit):
    """Denied — invoice date outside the claim filing window (> 90 days old)."""
    grp = random.choice(list(PRODUCTS.keys()))
    prod_id, uom, contract_price, wac = random.choice(PRODUCTS[grp])
    qty = round(random.uniform(1, 10), 3)
    agreement = random.choice(VALID_AGREEMENTS)
    program = random.choice(PROGRAMS)
    cust = random.choice(END_CUSTOMERS)
    # Invoice date is > 90 days before claim date
    days_old = random.randint(91, 365)
    invoice_date = claim_date - timedelta(days=days_old)
    ship_date = invoice_date - timedelta(days=random.randint(1, 5))
    po_date = ship_date - timedelta(days=random.randint(1, 10))
    submitted_amount = round2(qty * contract_price)
    confidence = round(random.uniform(*CONFIDENCE_RANGES["AC07"]), 4)

    return dict(
        DONUM=claim_id_val, ITMNR=item_number(item_num),
        CNTRB="A", ITSTS=ITEM_STATUS_BY_ACTION["AC07"],
        NETVL=submitted_amount, CURCY="USD", NETPR=contract_price,
        ORIGN="O", REFDC="", REFIT="",
        DETMTRNR_XM=prod_id, OVRMTRNR_XM="",
        PRDGRP1H_XM=grp, PRDGRP4HE_XM=grp,
        QUANTITY_XM=qty, PRVUOM_XM=uom, DETUOM_XM=uom, OVRUOM_XM="", ITMUN=uom,
        REPORTDAT_XM=fmt_date(invoice_date),
        PTRNR2PRVID_XM=cust[0], PTRNR2NAME_XM=cust[1], PTRNR2CLNAME_XM=cust[1],
        PTRNR2ADRL1_XM=cust[2], PTRNR2CLADRL1_XM=cust[2],
        PTRNR2CITY_XM=cust[3], PTRNR2CLCITY_XM=cust[3],
        PTRNR2COUNTRY_XM="United States", PTRNR2CLCOUNTRY_XM="USA",
        PTRNR2REGION_XM=cust[4], PTRNR2CLREGION_XM=cust[4],
        PTRNR2POSTAL_XM=cust[5], PTRNR2CLPOSTAL_XM=cust[5],
        PTRNR2CLEAN_XM="X", PTRNR2FINAL_XM=cust[0],
        PTRNR3PRVID_XM="", PTRNR3NAME_XM="", PTRNR3CLNAME_XM="",
        PTRNR3CITY_XM="", PTRNR3CLCITY_XM="",
        PTRNR3COUNTRY_XM="", PTRNR3CLCOUNTRY_XM="",
        PTRNR3REGION_XM="", PTRNR3CLREGION_XM="",
        PTRNR3POSTAL_XM="", PTRNR3CLPOSTAL_XM="",
        PTRNR3CLEAN_XM="X", PTRNR3FINAL_XM="",
        PRVINVOICEDATE_XM=fmt_date(invoice_date), OVRINVOICEDATE_XM="",
        INVOICEDATE_XM=fmt_date(invoice_date),
        INVOICITM_XM=f"{item_num:05d}", INVOICNUM_XM=f"INV-{fake.numerify('########')}",
        SHIPDATE_XM=fmt_date(ship_date),
        PONUM_XM=f"PO-{fake.numerify('########')}", PODATE_XM=fmt_date(po_date),
        BSDAT=fmt_date(invoice_date),
        CNTRB_XM="A", DBMENUM_XM=f"DM-{fake.numerify('########')}", EXTIT_XM=f"{item_num:05d}",
        TRANFIELD1_XM=grp[:4], TRANFIELD2_XM="", BUSUNIT_XM=busunit,
        PRVPRGRM_XM=program, DETPRGRM_XM=program[:10],
        PRVAGRMT_XM=agreement, DETAGRMT_XM=agreement, OVRAGRMT_XM="", AGRMT=agreement,
        SATRANTYPE_XM="CHBK",
        SUBCONPRC_XM=contract_price, DISTYPRC_XM=wac,
        SBAMT=submitted_amount, CLAMT=0.00, AASTS="R", OVAMT=0,
        FINCHBAMT_XM=0.000, FINCTRPR_XM=0.000,
        FINWAC_XM=0.000, DTDCAG_XM="",
        ITMTL=0.000, AAAMT=0.000, CALCVAR_XM=submitted_amount,
        ACTUAL_ACTION_CODE="AC07",
        PREDICTION_CONFIDENCE_SCORE=confidence,
        PREDICTION_EXPLANATION=(
            f"Dispute A2: invoice date {fmt_date(invoice_date)} is {days_old} days before "
            f"claim date {fmt_date(claim_date)}; exceeds 90-day filing window."
        ),
        PREDICTION_STATUS="Auto Applied" if confidence >= 0.95 else "Escalated for Manual Review",
    )


def build_item_ac08(claim_id_val, item_num, claim_date, dist_id, busunit, ref_claim=None):
    """Denied — duplicate claim."""
    grp = random.choice(list(PRODUCTS.keys()))
    prod_id, uom, contract_price, wac = random.choice(PRODUCTS[grp])
    qty = round(random.uniform(1, 10), 3)
    agreement = random.choice(VALID_AGREEMENTS)
    program = random.choice(PROGRAMS)
    cust = random.choice(END_CUSTOMERS)
    invoice_date = rand_date(claim_date - timedelta(days=50), claim_date - timedelta(days=5))
    ship_date = invoice_date - timedelta(days=random.randint(1, 5))
    po_date = ship_date - timedelta(days=random.randint(1, 10))
    submitted_amount = round2(qty * contract_price)
    confidence = round(random.uniform(*CONFIDENCE_RANGES["AC08"]), 4)
    orig_claim = ref_claim or claim_id_val

    return dict(
        DONUM=claim_id_val, ITMNR=item_number(item_num),
        CNTRB="A", ITSTS=ITEM_STATUS_BY_ACTION["AC08"],
        NETVL=submitted_amount, CURCY="USD", NETPR=contract_price,
        ORIGN="R", REFDC=orig_claim, REFIT=item_number(item_num),   # Re-submission
        DETMTRNR_XM=prod_id, OVRMTRNR_XM="",
        PRDGRP1H_XM=grp, PRDGRP4HE_XM=grp,
        QUANTITY_XM=qty, PRVUOM_XM=uom, DETUOM_XM=uom, OVRUOM_XM="", ITMUN=uom,
        REPORTDAT_XM=fmt_date(invoice_date),
        PTRNR2PRVID_XM=cust[0], PTRNR2NAME_XM=cust[1], PTRNR2CLNAME_XM=cust[1],
        PTRNR2ADRL1_XM=cust[2], PTRNR2CLADRL1_XM=cust[2],
        PTRNR2CITY_XM=cust[3], PTRNR2CLCITY_XM=cust[3],
        PTRNR2COUNTRY_XM="United States", PTRNR2CLCOUNTRY_XM="USA",
        PTRNR2REGION_XM=cust[4], PTRNR2CLREGION_XM=cust[4],
        PTRNR2POSTAL_XM=cust[5], PTRNR2CLPOSTAL_XM=cust[5],
        PTRNR2CLEAN_XM="X", PTRNR2FINAL_XM=cust[0],
        PTRNR3PRVID_XM="", PTRNR3NAME_XM="", PTRNR3CLNAME_XM="",
        PTRNR3CITY_XM="", PTRNR3CLCITY_XM="",
        PTRNR3COUNTRY_XM="", PTRNR3CLCOUNTRY_XM="",
        PTRNR3REGION_XM="", PTRNR3CLREGION_XM="",
        PTRNR3POSTAL_XM="", PTRNR3CLPOSTAL_XM="",
        PTRNR3CLEAN_XM="X", PTRNR3FINAL_XM="",
        PRVINVOICEDATE_XM=fmt_date(invoice_date), OVRINVOICEDATE_XM="",
        INVOICEDATE_XM=fmt_date(invoice_date),
        INVOICITM_XM=f"{item_num:05d}", INVOICNUM_XM=f"INV-{fake.numerify('########')}",
        SHIPDATE_XM=fmt_date(ship_date),
        PONUM_XM=f"PO-{fake.numerify('########')}", PODATE_XM=fmt_date(po_date),
        BSDAT=fmt_date(invoice_date),
        CNTRB_XM="A", DBMENUM_XM=f"DM-{fake.numerify('########')}", EXTIT_XM=f"{item_num:05d}",
        TRANFIELD1_XM=grp[:4], TRANFIELD2_XM="", BUSUNIT_XM=busunit,
        PRVPRGRM_XM=program, DETPRGRM_XM=program[:10],
        PRVAGRMT_XM=agreement, DETAGRMT_XM=agreement, OVRAGRMT_XM="", AGRMT=agreement,
        SATRANTYPE_XM="CHBK",
        SUBCONPRC_XM=contract_price, DISTYPRC_XM=wac,
        SBAMT=submitted_amount, CLAMT=0.00, AASTS="R", OVAMT=0,
        FINCHBAMT_XM=0.000, FINCTRPR_XM=0.000,
        FINWAC_XM=0.000, DTDCAG_XM="",
        ITMTL=0.000, AAAMT=0.000, CALCVAR_XM=submitted_amount,
        ACTUAL_ACTION_CODE="AC08",
        PREDICTION_CONFIDENCE_SCORE=confidence,
        PREDICTION_EXPLANATION=(
            f"Dispute YY: duplicate chargeback detected. "
            f"Invoice/item/quantity combination already processed in claim {orig_claim}."
        ),
        PREDICTION_STATUS="Auto Applied" if confidence >= 0.95 else "Escalated for Manual Review",
    )


ITEM_BUILDERS = {
    "AC01": build_item_ac01,
    "AC02": build_item_ac02,
    "AC03": build_item_ac03,
    "AC04": build_item_ac04,
    "AC05": build_item_ac05,
    "AC06": build_item_ac06,
    "AC07": build_item_ac07,
    "AC08": build_item_ac08,
}


# ── Main generation ───────────────────────────────────────────────────────────

def generate(n_claims: int, seed: int):
    random.seed(seed)
    np.random.seed(seed)
    Faker.seed(seed)

    headers, items, dispute_codes = [], [], []

    start_date = date(2021, 1, 1)
    end_date   = date(2025, 12, 31)

    claim_num = 1
    previous_claims = []  # pool for AC08 duplicate references

    print(f"Generating {n_claims} claims...")

    for _ in range(n_claims):
        cid = claim_id(claim_num)
        claim_num += 1

        dist_id, branches = random.choice(DISTRIBUTORS)
        branch = random.choice(branches)
        busunit = random.choice(BUSINESS_UNITS)
        claim_date = rand_date(start_date, end_date)
        period_start = claim_date - timedelta(days=random.randint(28, 35))
        period_end   = claim_date - timedelta(days=1)
        n_items = random.randint(1, 8)

        claim_items = []
        total_submitted = 0.0

        for i in range(1, n_items + 1):
            ac = pick_action_code()
            if ac == "AC08" and previous_claims:
                item = build_item_ac08(cid, i, claim_date, dist_id, busunit,
                                       ref_claim=random.choice(previous_claims))
            else:
                item = ITEM_BUILDERS[ac](cid, i, claim_date, dist_id, busunit)
            claim_items.append(item)
            total_submitted += item["SBAMT"]

            # Build dispute code rows
            for code, desc in DISPUTE_MAP[ac]:
                dispute_codes.append({
                    "DONUM": cid,
                    "ITMNR": item_number(i),
                    "DISPUTE_CODE": code,
                    "CODE_DESCRIPTION": desc,
                    "APPLIED_BY": "SYSTEM",
                    "APPLIED_DATE": fmt_date(claim_date),
                })

        items.extend(claim_items)

        # Derive header status from items
        statuses = {it["ITSTS"] for it in claim_items}
        if statuses == {"3"}:
            hdr_status = "Processed"
        elif "3" in statuses or "5" in statuses:
            hdr_status = "PartiallyProcessed"
        else:
            hdr_status = "Processed"

        headers.append({
            "DONUM":         cid,
            "DDATE":         fmt_date(claim_date),
            "CHPTRNR_XM":    dist_id,
            "SUBBRANCH_XM":  branch,
            "SBAMT":         round2(total_submitted),
            "SBCUR":         "USD",
            "FRDAT":         fmt_date(period_start),
            "TODAT":         fmt_date(period_end),
            "CLMSTATUS_XM":  hdr_status,
            "SUBREF_XM":     f"{dist_id[:4]}-REF-{fake.numerify('######')}",
            "CURCY":         "USD",
            "BUSUNIT_XM":    busunit,
        })

        previous_claims.append(cid)
        if len(previous_claims) > 500:
            previous_claims.pop(0)

    return (
        pd.DataFrame(headers),
        pd.DataFrame(items),
        pd.DataFrame(dispute_codes),
    )


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic chargeback claim data.")
    parser.add_argument("--claims", type=int, default=3000,
                        help="Number of claim headers to generate (default: 3000)")
    parser.add_argument("--seed",   type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    args = parser.parse_args()

    os.makedirs("sample_data", exist_ok=True)

    df_headers, df_items, df_disputes = generate(args.claims, args.seed)

    hdr_path  = "sample_data/claim_headers_synthetic.csv"
    item_path = "sample_data/claim_items_synthetic.csv"
    disp_path = "sample_data/item_dispute_codes_synthetic.csv"

    df_headers.to_csv(hdr_path,  index=False)
    df_items.to_csv(item_path,   index=False)
    df_disputes.to_csv(disp_path, index=False)

    # ── Summary ──
    print(f"\n{'='*55}")
    print(f"  Synthetic Data Generation Complete")
    print(f"{'='*55}")
    print(f"  claim_headers_synthetic.csv   : {len(df_headers):>6,} rows")
    print(f"  claim_items_synthetic.csv     : {len(df_items):>6,} rows")
    print(f"  item_dispute_codes_synthetic  : {len(df_disputes):>6,} rows")
    print(f"\n  Action Code Distribution (items):")
    dist = df_items["ACTUAL_ACTION_CODE"].value_counts().sort_index()
    for code, cnt in dist.items():
        pct = cnt / len(df_items) * 100
        status_breakdown = df_items[df_items["ACTUAL_ACTION_CODE"] == code]["PREDICTION_STATUS"].value_counts()
        auto = status_breakdown.get("Auto Applied", 0)
        esc  = status_breakdown.get("Escalated for Manual Review", 0)
        print(f"    {code}  {cnt:>5,} ({pct:4.1f}%)  "
              f"Auto Applied: {auto:>4,}  Escalated: {esc:>4,}")
    auto_total = (df_items["PREDICTION_STATUS"] == "Auto Applied").sum()
    esc_total  = (df_items["PREDICTION_STATUS"] == "Escalated for Manual Review").sum()
    print(f"\n  Overall Auto Applied        : {auto_total:>6,} ({auto_total/len(df_items)*100:.1f}%)")
    print(f"  Overall Escalated           : {esc_total:>6,}  ({esc_total/len(df_items)*100:.1f}%)")
    print(f"\n  Output directory: sample_data/")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
