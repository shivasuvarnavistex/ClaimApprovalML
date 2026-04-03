# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

8-class XGBoost ML system that auto-approves or escalates distributor chargeback claims in the medical device industry. Each claim item is assigned an action code (AC01–AC08) with a confidence score; items at ≥ 95% confidence are "Auto Applied", others are "Escalated for Manual Review".

**Runtime**: Python 3.11+ (no package manager config — install dependencies manually with pip)

**Core dependencies**: `xgboost`, `scikit-learn`, `shap`, `pandas`, `numpy`, `fastapi`, `uvicorn`, `pydantic`, `optuna`, `imbalanced-learn`, `faker`

## Pipeline — Run Scripts in Order

Each script is self-contained and idempotent. Outputs from each step feed the next.

```bash
python generate_synthetic_data.py              # Generate 3,000 synthetic claims
python generate_synthetic_data.py --claims 15000 --seed 42  # Custom size/seed

python eda_step1_3.py                          # EDA (stdout only, no file output)
python data_cleaning.py                        # → sample_data/claim_items_cleaned.csv
python feature_engineering.py                  # → sample_data/claim_items_features.csv
python train_val_test_split.py                 # → sample_data/split_{train,val,test}.csv
python class_imbalance.py                      # → models/class_weights.json + optional SMOTE

python train_model.py                          # Train XGBoost + Platt calibration
python train_model.py --tune                   # With Optuna hyperparameter tuning
python train_model.py --no-calib               # Skip Platt scaling
python train_model.py --use-smote              # Train on SMOTE-resampled set

python evaluate.py                             # SHAP evaluation → evaluation_report.json
python business_rules.py                       # Full pipeline → pipeline_output.csv

python api.py                                  # Start FastAPI on localhost:8000
python api.py --host 0.0.0.0 --port 8000

python test_api.py                             # Test against running server
python test_api.py --offline                   # Test scoring logic without server
```

## API Endpoints

- `POST /api/v1/claims/score` — Score a batch of raw claim items (feature engineering done inline)
- `GET /api/v1/health` — Health check
- `GET /api/v1/model/info` — Model metadata and threshold

## Architecture

### Data Model
Three input tables (in `sample_data/`):
- **claim_headers_synthetic.csv** — one row per claim submission (ClaimID, DistributorID, dates, totals)
- **claim_items_synthetic.csv** — one row per line item within a claim (product, pricing, agreement, partner fields)
- **item_dispute_codes_synthetic.csv** — many-to-many dispute codes per item (35 standard HDMA codes)

### Model Artifacts (`models/`)
- `xgb_model.json` — trained XGBoost classifier
- `calibrator.pkl` — Platt scaling (LogisticRegression on softmax outputs)
- `feature_columns.json` — ordered feature schema (must match exactly at inference)
- `label_encoder.json` — AC01–AC08 integer mapping
- `cat_encoders.json` — categorical feature encoders
- `col_medians.json` — imputation values for missing features
- `dist_history.csv` — pre-computed distributor credibility features (loaded by `api.py` at runtime)

### Feature Engineering (8 Groups)
Defined in `feature_engineering.py`. Groups: agreement signals, product signals, partner/end-customer signals, UOM mismatch, pricing variance, date/timeliness, dispute code one-hot (35 codes + group flags), distributor/branch historical credibility.

**Leakage prevention**: Distributor credibility features (approval rate, agreement match rate, late-filing rate) are computed on the training window only, then recomputed for val/test in `train_val_test_split.py`.

### Business Rules Cascade (`business_rules.py`)
5-step cascade: Hard Rules → ML Scoring → Post-ML Overrides → Audit Log.

**Hard Rules** (set confidence=1.0, bypass ML):
- HR01–HR02: Missing invoice date / outside filing window → AC07
- HR03: Duplicate item (YY dispute code) → AC08
- HR04: No agreement resolved → AC03
- HR05: Product not identified → AC04
- HR06: WAC > contract price → AC06
- HR07: Zero/negative quantity → AC06

**Post-ML Overrides** (force escalation):
- OV01: Single item > $50,000 → always escalate regardless of confidence

### `model_utils.py`
Contains the `PlattScaler` class — thin wrapper around `LogisticRegression` used by `train_model.py` and `api.py` for probability calibration. Both scripts must import from here to stay consistent.

## Action Codes (Target Classes)
| Code | Meaning | Approx. Frequency |
|------|---------|-------------------|
| AC01 | Full Approval | 54% |
| AC02 | Partial Approval / Tolerance Adjusted | 12% |
| AC03 | Denied — Contract/Agreement Issue | 10% |
| AC04 | Denied — Product Not Identified | 8% |
| AC05 | Denied — End Customer Not Eligible | 7% |
| AC06 | Denied — Price/Acquisition Cost Issue | 4% |
| AC07 | Denied — Claim Outside Filing Window | 3% |
| AC08 | Denied — Duplicate Claim | 2% |
