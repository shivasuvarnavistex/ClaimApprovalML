"""
API test client — Phase 6
Sends sample scoring requests and prints the response.

Usage:
  python test_api.py                    # test against running server
  python test_api.py --offline          # test the scoring logic directly (no server needed)
"""

import argparse
import json
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Sample requests
# ---------------------------------------------------------------------------

SAMPLE_CLAIMS = [
    {
        "label":  "Clean full-approval claim (expected AC01)",
        "request": {
            "DONUM": "CL-TEST-001",
            "header": {
                "CHPTRNR_XM":  "DIST-001",
                "SUBBRANCH_XM":"BR-EAST",
                "DDATE":       "20250115",
                "FRDAT":       "20241201",
                "TODAT":       "20241231",
                "SBAMT":       4875.60,
            },
            "items": [
                {
                    "ITMNR":             "000010",
                    "CNTRB_XM":          "A",
                    "ORIGN":             "O",
                    "DETMTRNR_XM":       "MDTK-SST-10MM",
                    "PRVAGRMT_XM":       "AGR-HCA-23001",
                    "DETAGRMT_XM":       "AGR-HCA-23001",
                    "AGRMT":             "AGR-HCA-23001",
                    "DETPRGRM_XM":       "PGM-GPO-2024",
                    "PTRNR2CLEAN_XM":    "X",
                    "PTRNR2FINAL_XM":    "MAYO-US-001",
                    "PTRNR2NAME_XM":     "Mayo Clinic",
                    "PTRNR2CLNAME_XM":   "Mayo Clinic",
                    "PTRNR3CLEAN_XM":    "X",
                    "PTRNR3FINAL_XM":    "MAYO-US-001",
                    "DETUOM_XM":         "EA",
                    "PRVUOM_XM":         "EA",
                    "QUANTITY_XM":       10.0,
                    "INVOICEDATE_XM":    "20241205",
                    "SBAMT":             4875.60,
                    "CLAMT":             4875.60,
                    "CALCVAR_XM":        0.00,
                    "ITMTL":             10.00,
                    "SUBCONPRC_XM":      487.56,
                    "FINCTRPR_XM":       487.56,
                    "DISTYPRC_XM":       512.10,
                    "FINWAC_XM":         512.10,
                    "FINCHBAMT_XM":      4875.60,
                    "AASTS":             "A",
                }
            ],
            "dispute_codes": [],
        }
    },
    {
        "label":  "Tolerance-adjusted partial approval (expected AC02)",
        "request": {
            "DONUM": "CL-TEST-002",
            "header": {
                "CHPTRNR_XM":  "DIST-001",
                "DDATE":       "20250120",
                "FRDAT":       "20241201",
                "TODAT":       "20241231",
            },
            "items": [
                {
                    "ITMNR":          "000010",
                    "CNTRB_XM":       "A",
                    "ORIGN":          "O",
                    "DETMTRNR_XM":    "CARD-STN-002",
                    "DETAGRMT_XM":    "AGR-IDN-88002",
                    "AGRMT":          "AGR-IDN-88002",
                    "DETPRGRM_XM":    "PGM-IDN-2024",
                    "PTRNR2CLEAN_XM": "X",
                    "PTRNR2FINAL_XM": "HOSP-001",
                    "PTRNR3CLEAN_XM": "X",
                    "DETUOM_XM":      "BX",
                    "PRVUOM_XM":      "BX",
                    "QUANTITY_XM":    5.0,
                    "INVOICEDATE_XM": "20241210",
                    "SBAMT":          2500.00,
                    "CLAMT":          2450.00,
                    "CALCVAR_XM":     50.00,
                    "ITMTL":          75.00,
                    "AAAMT":          50.00,
                    "FINCHBAMT_XM":   2450.00,
                    "AASTS":          "A",
                }
            ],
            "dispute_codes": [{"ITMNR": "000010", "DISPUTE_CODE": "TA"}],
        }
    },
    {
        "label":  "No agreement — hard rule HR04 (expected AC03, conf=1.0)",
        "request": {
            "DONUM": "CL-TEST-003",
            "header": {
                "CHPTRNR_XM": "DIST-002",
                "DDATE":      "20250115",
                "FRDAT":      "20241201",
                "TODAT":      "20241231",
            },
            "items": [
                {
                    "ITMNR":          "000010",
                    "CNTRB_XM":       "A",
                    "DETMTRNR_XM":    "ORTH-KNE-003",
                    "DETAGRMT_XM":    None,
                    "AGRMT":          None,
                    "PTRNR2CLEAN_XM": "X",
                    "PTRNR2FINAL_XM": "HOSP-002",
                    "DETUOM_XM":      "EA",
                    "QUANTITY_XM":    2.0,
                    "INVOICEDATE_XM": "20241205",
                    "SBAMT":          9800.00,
                    "CLAMT":          9200.00,
                    "CALCVAR_XM":     600.00,
                    "FINCHBAMT_XM":   0.00,
                }
            ],
            "dispute_codes": [{"ITMNR": "000010", "DISPUTE_CODE": "AA"}],
        }
    },
    {
        "label":  "Duplicate flag (YY) — hard rule HR03 (expected AC08, conf=1.0)",
        "request": {
            "DONUM": "CL-TEST-004",
            "header": {
                "CHPTRNR_XM": "DIST-001",
                "DDATE":      "20250201",
                "FRDAT":      "20241201",
                "TODAT":      "20241231",
            },
            "items": [
                {
                    "ITMNR":          "000010",
                    "CNTRB_XM":       "A",
                    "ORIGN":          "R",
                    "REFDC":          "CL-PREV-099",
                    "REFIT":          "000010",
                    "DETMTRNR_XM":    "MDTK-SST-10MM",
                    "DETAGRMT_XM":    "AGR-HCA-23001",
                    "AGRMT":          "AGR-HCA-23001",
                    "PTRNR2FINAL_XM": "MAYO-US-001",
                    "DETUOM_XM":      "EA",
                    "QUANTITY_XM":    10.0,
                    "INVOICEDATE_XM": "20241205",
                    "SBAMT":          4875.60,
                    "FINCHBAMT_XM":   0.00,
                }
            ],
            "dispute_codes": [{"ITMNR": "000010", "DISPUTE_CODE": "YY"}],
        }
    },
]


def print_response(label: str, response: dict):
    print(f"\n  {'=' * 60}")
    print(f"  {label}")
    print(f"  {'=' * 60}")
    print(f"  DONUM             : {response['DONUM']}")
    print(f"  Auto Applied      : {response['items_auto_applied']}")
    print(f"  Escalated         : {response['items_escalated']}")
    for pred in response["item_predictions"]:
        print(f"\n    Item {pred['ITMNR']}:")
        print(f"      Predicted code    : {pred['PREDICTED_ACTION_CODE']}")
        print(f"      Confidence        : {pred['PREDICTION_CONFIDENCE_SCORE']:.6f}")
        print(f"      Status            : {pred['PREDICTION_STATUS']}")
        print(f"      Decision source   : {pred['decision_source']}")
        if pred.get("hard_rule_applied"):
            print(f"      Hard rule         : {pred['hard_rule_applied']}")
        if pred.get("override_reason"):
            print(f"      Override          : {pred['override_reason']}")
        expl = pred["PREDICTION_EXPLANATION"]
        if len(expl) > 100:
            expl = expl[:100] + "..."
        print(f"      Explanation       : {expl}")
    print(f"\n  Scored at: {response['scored_at']}")


# ---------------------------------------------------------------------------
# HTTP mode (against running server)
# ---------------------------------------------------------------------------

def test_http(base_url: str):
    try:
        import requests
    except ImportError:
        print("  requests not installed — run:  pip install requests")
        return

    print(f"\n  Testing API at {base_url}")

    # Health check
    r = requests.get(f"{base_url}/api/v1/health")
    print(f"\n  /health  -> {r.status_code}  {r.json()}")

    # Score each sample
    for sample in SAMPLE_CLAIMS:
        r = requests.post(f"{base_url}/api/v1/claims/score",
                          json=sample["request"],
                          timeout=30)
        if r.status_code == 200:
            print_response(sample["label"], r.json())
        else:
            print(f"  ERROR {r.status_code}: {r.text}")


# ---------------------------------------------------------------------------
# Offline mode (direct function call, no server needed)
# ---------------------------------------------------------------------------

def test_offline():
    from api import load_artifacts, score_claim
    from api import ScoreRequest, ClaimHeader, ClaimItem, DisputeCodeEntry
    import asyncio

    print("\n  Offline mode — loading model artifacts directly...")
    load_artifacts()

    for sample in SAMPLE_CLAIMS:
        req_data  = sample["request"]
        header    = ClaimHeader(**req_data["header"])
        items     = [ClaimItem(**it) for it in req_data["items"]]
        disp      = [DisputeCodeEntry(**dc) for dc in req_data.get("dispute_codes", [])]
        request   = ScoreRequest(DONUM=req_data["DONUM"],
                                  header=header, items=items,
                                  dispute_codes=disp)
        response  = asyncio.run(score_claim(request))
        print_response(sample["label"], response.model_dump())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline",  action="store_true",
                        help="Test without a running server")
    parser.add_argument("--url",      default="http://127.0.0.1:8000",
                        help="API base URL")
    args = parser.parse_args()

    print("\n  Chargeback Claim API — Test Client")
    print("  ===================================")

    if args.offline:
        test_offline()
    else:
        test_http(args.url)

    print("\n  Done.\n")
