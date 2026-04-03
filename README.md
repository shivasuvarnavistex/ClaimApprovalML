# Claim Auto-Approval ML Model
## Distributor-to-Manufacturer Chargeback Claims (Medical Device Industry)

---

## Table of Contents

1. [Problem Overview](#1-problem-overview)
2. [Data Schema](#2-data-schema)
3. [Sample Data](#3-sample-data)
4. [Phase 1 — Data Collection & Understanding](#phase-1--data-collection--understanding)
5. [Phase 2 — Data Preparation & Feature Engineering](#phase-2--data-preparation--feature-engineering)
6. [Phase 3 — Model Development](#phase-3--model-development)
7. [Phase 4 — Evaluation & Validation](#phase-4--evaluation--validation)
8. [Phase 5 — Business Rules Integration](#phase-5--business-rules-integration)
9. [Phase 6 — Deployment](#phase-6--deployment)
10. [Phase 7 — Monitoring & Retraining](#phase-7--monitoring--retraining)
11. [Technology Stack](#technology-stack)
12. [Risk & Compliance Considerations](#risk--compliance-considerations)

---

## 1. Problem Overview

### Business Context

A **distributor/reseller** sells products to an **end customer** at a special contract price agreed between the end customer and the **manufacturer**. The distributor then submits a chargeback claim to recover the difference between their purchase price (WAC) and the special contract price from the manufacturer.

**Parties involved:**
- **Manufacturer / Supplier / Vendor** — processes and pays the claims
- **Distributor / Reseller** — submits the claims
- **End Customer** — bought from the distributor under a manufacturer special-price agreement (GPO/IDN contract)

### Goal

Build an ML model that **predicts the appropriate action code** for each claim item with a confidence score. If confidence is **≥ 95%**, the action is applied automatically (`Auto Applied`). If confidence is **< 95%**, the prediction is recorded but the item is escalated for human review (`Escalated for Manual Review`).

### Decision Output

The model predicts a specific **action code** per item, stored directly on the claim item record:

| Field                        | Description                                                               |
|------------------------------|---------------------------------------------------------------------------|
| `PREDICTED_ACTION_CODE`      | The action code the model recommends (e.g. AC01, AC03, AC07)              |
| `PREDICTION_CONFIDENCE_SCORE`| Probability score for the predicted action (0.0000 – 1.0000)             |
| `PREDICTION_EXPLANATION`     | Human-readable SHAP-based explanation of the top drivers                 |
| `PREDICTION_STATUS`          | `Auto Applied` (score ≥ 0.95) or `Escalated for Manual Review` (< 0.95)  |

**Predicted Action Code Reference:**

| Code   | Meaning                                                        |
|--------|----------------------------------------------------------------|
| `AC01` | Full Approval — Pay as submitted                               |
| `AC02` | Partial Approval — Pay tolerance-adjusted amount               |
| `AC03` | Denied — Contract / Agreement issue (AA, BB, CC, DD)           |
| `AC04` | Denied — Product not identified or not on contract (KK, LL, MM, NN) |
| `AC05` | Denied — End customer not eligible or not resolved (FF, GG, HH, II, JJ) |
| `AC06` | Denied — Price / acquisition cost issue; no rebate payable (SS, UU, XP, NR) |
| `AC07` | Denied — Claim outside filing window (A2)                      |
| `AC08` | Denied — Duplicate claim (YY)                                  |

> The model operates at **item level** (DONUM + ITMNR). The header-level status is derived by aggregating item-level prediction statuses.

---

## 2. Data Schema

### 2.1 Claim Header

Top-level record representing a single claim submission by a distributor.

| FieldID         | Field Description    | Data Type | Notes                                      |
|-----------------|---------------------|-----------|--------------------------------------------|
| `DONUM`         | ClaimID             | CHAR(10)  | Primary key                                |
| `DDATE`         | ClaimDate           | DATE      | Date claim was submitted                   |
| `CHPTRNR_XM`    | SubmittedId         | STRING    | Distributor ID submitting the claim        |
| `SUBBRANCH_XM`  | SubmitterBranch     | CHAR(10)  | Branch of the submitting distributor       |
| `SBAMT`         | SubmittedAmount     | CURR(15,2)| Total dollar amount submitted by distributor|
| `SBCUR`         | SubmittedCurrency   | CHAR(5)   | Currency of submitted amount               |
| `FRDAT`         | FromDate            | DATE      | Start of claim period                      |
| `TODAT`         | ToDate              | DATE      | End of claim period                        |
| `CLMSTATUS_XM`  | ClaimStatus         | CHAR(2)   | New / PartiallyProcessed / Processed / Paid|
| `SUBREF_XM`     | Reference           | STRING    | Distributor's internal reference number    |
| `CURCY`         | Currency            | CHAR(5)   | Processing currency                        |
| `BUSUNIT_XM`    | BusinessUnit        | CHAR(4)   | Business unit (e.g. MDEV for Medical Device)|

---

### 2.2 Claim Items

One row per line item within a claim. Most fields follow a **Provided → Determined → Override** pattern where the system attempts auto-determination and overrides are applied manually.

#### Identity & Status

| FieldID         | Field Description        | Data Type  | Notes                                          |
|-----------------|--------------------------|------------|------------------------------------------------|
| `DONUM`         | ClaimID                  | CHAR(10)   | FK to Claim Header                             |
| `ITMNR`         | ItemNumber               | NUMC(6)    | Line item number within claim                  |
| `CNTRB`         | Positive/Return          | CHAR(1)    | A = Sale, B = Return                           |
| `ITSTS`         | ItemStatus               | CHAR(1)    | **Target label** — final item processing status|
| `ORIGN`         | Original/Re-submission   | CHAR(1)    | O = Original, R = Re-submission                |
| `REFDC`         | ReferenceClaim           | CHAR(10)   | For re-submissions: original claim number      |
| `REFIT`         | ReferenceItem            | NUMC(6)    | For re-submissions: original item number       |
| `BUSUNIT_XM`    | BusinessUnit             | CHAR(4)    |                                                |

#### Product Fields

| FieldID           | Field Description        | Data Type  | Notes                                        |
|-------------------|--------------------------|------------|----------------------------------------------|
| `DETMTRNR_XM`     | DeterminedProductID      | CHAR(10)   | System-resolved product; blank = unresolved  |
| `OVRMTRNR_XM`     | OverrideProductID        | CHAR(10)   | Manual override of determined product        |
| `PRDGRP1H_XM`     | ProductGroup1            | CHAR(4)    | Product hierarchy group 1                    |
| `PRDGRP4HE_XM`    | ProductGroup2            | CHAR(4)    | Product hierarchy group 2                    |

#### Quantity & UOM Fields

| FieldID         | Field Description            | Data Type  | Notes                                          |
|-----------------|------------------------------|------------|------------------------------------------------|
| `QUANTITY_XM`   | Quantity                     | QUAN(15,3) | Claimed quantity                               |
| `PRVUOM_XM`     | ProvidedUnitofMeasure        | STRING     | UOM as submitted by distributor                |
| `DETUOM_XM`     | DeterminedUnitofMeasure      | UNIT(3)    | System-resolved UOM; blank = unresolved        |
| `OVRUOM_XM`     | OverrideUnitofMeasure        | UNIT(3)    | Manual override of determined UOM              |
| `ITMUN`         | ItemUnit                     | UNIT(3)    | Final item unit used for calculation           |

#### Invoice / Transaction Fields

| FieldID              | Field Description        | Data Type  | Notes                                      |
|----------------------|--------------------------|------------|--------------------------------------------|
| `PRVINVOICEDATE_XM`  | ProvidedInvoiceDate      | STRING     | Invoice date as submitted by distributor   |
| `OVRINVOICEDATE_XM`  | OverrideInvoiceDate      | DATE       | Manual override of invoice date            |
| `INVOICEDATE_XM`     | InvoiceDate              | DATE       | Final resolved invoice date                |
| `INVOICITM_XM`       | InvoiceLineItemNumber    | STRING     | Line item on distributor's invoice         |
| `INVOICNUM_XM`       | InvoiceNumber            | STRING     | Distributor's invoice number               |
| `SHIPDATE_XM`        | InvoiceShipDate          | DATE       | Ship date on invoice                       |
| `PONUM_XM`           | InvoicePONumber          | STRING     | Purchase order number                      |
| `PODATE_XM`          | InvoicePODate            | DATE       | Purchase order date                        |
| `BSDAT`              | ItemBasisDate            | DATE       | Basis date used for contract lookup        |
| `REPORTDAT_XM`       | ReportingDate            | DATE       | Date item was reported                     |
| `CNTRB_XM`           | Contribution             | CHAR(1)    | A = Sale, B = Return                       |
| `DBMENUM_XM`         | PartnerDebitMemo         | STRING     | Distributor debit memo number              |
| `EXTIT_XM`           | PartnerDebitMemoItem     | STRING     | Item on distributor debit memo             |
| `TRANFIELD1_XM`      | TransactionGroup1        | CHAR(4)    |                                            |
| `TRANFIELD2_XM`      | TransactionGroup2        | CHAR(4)    |                                            |
| `SATRANTYPE_XM`      | TransactionType          | CHAR(4)    | e.g. CHBK = Chargeback                     |

#### Agreement / Program Fields

| FieldID         | Field Description        | Data Type  | Notes                                              |
|-----------------|--------------------------|------------|----------------------------------------------------|
| `PRVPRGRM_XM`   | ProvidedProgram          | STRING     | Program as submitted by distributor                |
| `DETPRGRM_XM`   | DeterminedProgram        | CHAR(10)   | System-resolved program; blank = unresolved        |
| `PRVAGRMT_XM`   | ProvidedAgreement        | STRING     | Agreement/contract ID submitted by distributor     |
| `DETAGRMT_XM`   | DeterminedAgreement      | CHAR(10)   | System-resolved agreement; blank = unresolved      |
| `OVRAGRMT_XM`   | OverrideAgreement        | CHAR(10)   | Manual override of determined agreement            |
| `AGRMT`         | Agreement                | CHAR(10)   | Final agreement used for calculation               |

#### Partner 2 (End Customer — Sold-To) Fields

| FieldID                | Field Description              | Data Type | Notes                                    |
|------------------------|-------------------------------|-----------|------------------------------------------|
| `PTRNR2PRVID_XM`       | Partner2ProvidedCustomerID    | STRING    | End customer ID as submitted             |
| `PTRNR2NAME_XM`        | Partner2ProvidedName          | STRING    | End customer name as submitted           |
| `PTRNR2CLNAME_XM`      | Partner2CleansedName          | STRING    | System-cleansed name                     |
| `PTRNR2ADRL1_XM`       | Partner2ProvidedAddressLine1  | STRING    |                                          |
| `PTRNR2CLADRL1_XM`     | Partner2CleansedAddressLine1  | STRING    |                                          |
| `PTRNR2ADRL2_XM`       | Partner2ProvidedAddressLine2  | STRING    |                                          |
| `PTRNR2CLADRL2_XM`     | Partner2CleansedAddressLine2  | STRING    |                                          |
| `PTRNR2CITY_XM`        | Partner2ProvidedCity          | STRING    |                                          |
| `PTRNR2CLCITY_XM`      | Partner2CleansedCity          | STRING    |                                          |
| `PTRNR2COUNTRY_XM`     | Partner2ProvidedCountry       | STRING    |                                          |
| `PTRNR2CLCOUNTRY_XM`   | Partner2CleansedCountry       | CHAR(3)   | ISO country code                         |
| `PTRNR2REGION_XM`      | Partner2ProvidedRegion        | STRING    |                                          |
| `PTRNR2CLREGION_XM`    | Partner2CleansedRegion        | CHAR(3)   |                                          |
| `PTRNR2POSTAL_XM`      | Partner2ProvidedPostalCode    | STRING    |                                          |
| `PTRNR2CLPOSTAL_XM`    | Partner2CleansedPostalCode    | STRING    |                                          |
| `PTRNR2CLEAN_XM`       | Partner2CleansedCompleted     | CHAR(1)   | X = cleansing complete, F = incomplete   |
| `PTRNR2FINAL_XM`       | Partner2FinalCustomer         | CHAR(10)  | Resolved end customer ID (sold-to)       |

#### Partner 3 (End Customer — Ship-To) Fields

| FieldID                | Field Description              | Data Type | Notes                                    |
|------------------------|-------------------------------|-----------|------------------------------------------|
| `PTRNR3PRVID_XM`       | Partner3ProvidedCustomerID    | STRING    | Ship-to customer ID as submitted         |
| `PTRNR3NAME_XM`        | Partner3ProvidedName          | STRING    |                                          |
| `PTRNR3CLNAME_XM`      | Partner3CleansedName          | STRING    |                                          |
| `PTRNR3ADRL1_XM`       | Partner3ProvidedAddressLine1  | STRING    |                                          |
| `PTRNR3CLADRL1_XM`     | Partner3CleansedAddressLine1  | STRING    |                                          |
| `PTRNR3ADRL2_XM`       | Partner3ProvidedAddressLine2  | STRING    |                                          |
| `PTRNR3CLADRL2_XM`     | Partner3CleansedAddressLine2  | STRING    |                                          |
| `PTRNR3CITY_XM`        | Partner3ProvidedCity          | STRING    |                                          |
| `PTRNR3CLCITY_XM`      | Partner3CleansedCity          | STRING    |                                          |
| `PTRNR3COUNTRY_XM`     | Partner3ProvidedCountry       | STRING    |                                          |
| `PTRNR3CLCOUNTRY_XM`   | Partner3CleansedCountry       | CHAR(3)   |                                          |
| `PTRNR3REGION_XM`      | Partner3ProvidedRegion        | STRING    |                                          |
| `PTRNR3CLREGION_XM`    | Partner3CleansedRegion        | CHAR(3)   |                                          |
| `PTRNR3POSTAL_XM`      | Partner3ProvidedPostalCode    | STRING    |                                          |
| `PTRNR3CLPOSTAL_XM`    | Partner3CleansedPostalCode    | STRING    |                                          |
| `PTRNR3CLEAN_XM`       | Partner3CleansingCompleted    | CHAR(1)   | X = cleansing complete, F = incomplete   |
| `PTRNR3FINAL_XM`       | Partner3FinalCustomer         | CHAR(10)  | Resolved ship-to customer ID             |

#### Pricing & Amount Fields

| FieldID           | Field Description                          | Data Type   | Notes                                           |
|-------------------|--------------------------------------------|-------------|-------------------------------------------------|
| `SUBCONPRC_XM`    | SubmittedContractPrice                     | DEC(15,2)   | Contract unit price as submitted by distributor |
| `DISTYPRC_XM`     | DistributorPurchasePrice                   | DEC(15,2)   | Distributor's WAC (acquisition price) submitted |
| `SBAMT`           | SubmittedAmount                            | CURR(15,2)  | Total submitted claim value for the item        |
| `CLAMT`           | CalculatedAmount                           | DEC(24,9)   | System-calculated expected claim amount         |
| `AASTS`           | AcceptedAmountStatus                       | CHAR(1)     | A = Accepted, R = Rejected                      |
| `OVAMT`           | OverrideAmount                             | DEC(24,9)   | Manually overridden amount                      |
| `FINCHBAMT_XM`    | FinalClaimAmount                           | DEC(15,3)   | Final amount to be paid                         |
| `FINCTRPR_XM`     | CalculatedContractPrice                    | DEC(15,3)   | System-determined contract unit price           |
| `FINWAC_XM`       | CalculatedDistributorAcquisitionPrice      | DEC(15,3)   | System-determined WAC for distributor           |
| `DTDCAG_XM`       | DeterminedDistributorAcquisitionPrice      | CHAR(10)    | Reference to determined WAC source              |
| `NETVL`           | ClaimValue                                 | CURR(15,2)  | Net value of the claim item                     |
| `NETPR`           | NetPrice                                   | CURR(11,2)  | Net unit price                                  |
| `ITMTL`           | ItemToleranceAmount                        | DEC(24,9)   | Acceptable tolerance amount for this item       |
| `AAAMT`           | AutoAdjustmentAmount                       | DEC(24,9)   | Amount auto-adjusted within tolerance           |
| `CALCVAR_XM`      | CalculatedVariance                         | DEC(15,2)   | Variance = SBAMT − CLAMT                        |
| `CURCY`           | Currency                                   | CHAR(5)     |                                                 |

#### ML Prediction Fields

Populated by the ML scoring service after each item is processed. Stored directly on the claim item record.

| FieldID                        | Field Description            | Data Type   | Notes                                                              |
|--------------------------------|------------------------------|-------------|--------------------------------------------------------------------|
| `PREDICTED_ACTION_CODE`        | PredictedActionCode          | CHAR(4)     | Action code recommended by the model (AC01–AC08)                   |
| `PREDICTION_CONFIDENCE_SCORE`  | PredictionConfidenceScore    | DEC(5,4)    | Model confidence 0.0000–1.0000 for the predicted action            |
| `PREDICTION_EXPLANATION`       | PredictionExplanation        | STRING(500) | Top SHAP drivers translated to business language                   |
| `PREDICTION_STATUS`            | PredictionStatus             | CHAR(30)    | `Auto Applied` if score ≥ 0.95; `Escalated for Manual Review` if < 0.95 |

> **Auto Applied** means the predicted action code is immediately written to the item and acted upon (payment processed or denial issued) with no human intervention. **Escalated for Manual Review** means the prediction is recorded as a suggestion only — an analyst must confirm or override before any action is taken.

---

### 2.3 Item Dispute Codes

One or more dispute codes applied per item explaining why the item was denied or adjusted.

| FieldID           | Field Description    | Notes                                                    |
|-------------------|---------------------|----------------------------------------------------------|
| `DONUM`           | ClaimID             | FK to Claim Header                                       |
| `ITMNR`           | ItemNumber          | FK to Claim Item                                         |
| `DISPUTE_CODE`    | DisputeCode         | Standard HDMA code (see reference table below)           |
| `CODE_DESCRIPTION`| Description         | Human-readable detail of the specific dispute            |
| `APPLIED_BY`      | AppliedBy           | SYSTEM / ANALYST / MANAGER                               |
| `APPLIED_DATE`    | AppliedDate         | Date the code was applied                                |

**Standard Dispute Code Reference:**

| Code | Description                                                   |
|------|---------------------------------------------------------------|
| `AA` | Contract Number Not Provided By Rebator                       |
| `BB` | Contract Number Referenced Incorrect / Unable To Identify     |
| `CC` | Contract Referenced Has Expired                               |
| `DD` | Contract Not Yet In Force At Time Of Sale                     |
| `EE` | Invoice Date Missing Or Invalid                               |
| `FF` | Customer Not Covered On Contract / ID Does Not Exist in GPO   |
| `GG` | Customer GPO/IDN Membership Expired                           |
| `HH` | Customer Not Yet Eligible For Contract Referenced             |
| `II` | Customer Number, Referenced ID, Or Address Missing            |
| `JJ` | Customer Number, Referenced ID, Or Address Invalid            |
| `KK` | Product Not Covered On Contract                               |
| `LL` | Product Expired From Contract Referenced                      |
| `MM` | Product Not Yet Eligible                                      |
| `NN` | Product Number Missing Or Invalid                             |
| `NR` | No Rebate / Zero Dollar Rebate                                |
| `OO` | Distributor Not Covered / Authorized To Distribute By GPO/IDN |
| `PP` | Distributor Authorization Expired                             |
| `QQ` | Distributor Not Yet Eligible                                  |
| `QP` | Quantity And Price Reported Are Negative                      |
| `RI` | Invalid Resubmit Number                                       |
| `RR` | Reported Quantity/Selling UOM Invalid Or Not Supplied         |
| `SS` | Contract Price Missing Or Incorrect                           |
| `TA` | Tolerance Adjustment                                          |
| `TT` | Contract Price Inserted Or Corrected                          |
| `UU` | Unit Cost Missing Or Incorrect / Acquisition Price Incorrect  |
| `VV` | Unit Cost Inserted Or Corrected                               |
| `XD` | Distributor Invalid / ID Does Not Exist                       |
| `XP` | Incorrect Price For UOM Used                                  |
| `YY` | Duplicate Chargeback Request/Transaction                      |
| `A2` | Line Item Too Old                                             |
| `A3` | Quantity Invalid - Free Goods                                 |
| `A5` | Minimum Order Quantity Not Met                                |
| `CT` | Unauthorized Class of Trade / Invalid End Customer Class      |
| `ID` | Price List Date Invalid                                       |
| `PB` | Payback - Distributor (No Rebate Dollars Calculated)          |

---

### 2.4 Item Action Codes

Actions applied at item level by the system or analyst after processing.

| FieldID           | Field Description    | Notes                                                    |
|-------------------|---------------------|----------------------------------------------------------|
| `DONUM`           | ClaimID             | FK to Claim Header                                       |
| `ITMNR`           | ItemNumber          | FK to Claim Item                                         |
| `ACTION_CODE`     | ActionCode          | Standardized action code                                 |
| `ACTION_DESC`     | ActionDescription   | Human-readable description                               |
| `ACTIONED_BY`     | ActionedBy          | SYSTEM / ANALYST / MANAGER                               |
| `ACTION_DATE`     | ActionDate          | Date action was applied                                  |
| `NOTES`           | Notes               | Free-text analyst notes                                  |

---

## 3. Sample Data

Medical device industry sample data is in `sample_data/`:

| File                      | Contents                                                                          |
|---------------------------|-----------------------------------------------------------------------------------|
| `claim_headers.csv`       | 5 claim headers across 4 distributors                                             |
| `claim_items.csv`         | 14 items covering approved, partial, and denied scenarios — includes all 4 ML prediction fields |
| `item_dispute_codes.csv`  | 14 dispute codes applied to rejected/adjusted items                               |

**Prediction Status breakdown in sample data:**

| PREDICTION_STATUS              | Count | Examples                                                    |
|-------------------------------|-------|-------------------------------------------------------------|
| Auto Applied                  | 8     | CL2024001 all items; CL2024002/000030 (CC); CL2024003/000010 (A2); CL2024004 all items; CL2024005/000010 |
| Escalated for Manual Review   | 6     | CL2024002/000020 (SS+TA); CL2024002/000040 (NN); CL2024003/000020 (BB+KK); CL2024003/000030 (JJ+FF); CL2024005/000020 (SS+TA); CL2024005/000030 (UU+NR) |

**Distributors used:** Medline, Cardinal Health, Owens & Minor, Henry Schein
**Manufacturers:** Medtronic (MDTK), Boston Scientific (BSCI), Stryker (STRY), J&J (JNJ)
**End Customers:** Mayo Clinic, HCA Medical Center, Ascension Saint Mary, CommonSpirit Holy Cross
**Products:** Surgical staplers, Foley catheters, coronary stents, ICDs, pacemakers, orthopedic implants, robotic arms, infusion pumps, CGM sensors, sutures

---

## Phase 1 — Data Collection & Understanding

### Step 1.1 — Data Strategy: Synthetic vs. Historical

When historical claim data is not yet available (early project stage, new system, or access restrictions), **synthetic data is the recommended starting point**.

#### Option A — Synthetic Data Generation (use when historical data is unavailable)

A ready-to-run generator is included in the project:

```bash
# Default: 3000 claims (~13,000 items)
python generate_synthetic_data.py

# Scale up for larger training sets
python generate_synthetic_data.py --claims 15000 --seed 42

# Produces:
#   sample_data/claim_headers_synthetic.csv
#   sample_data/claim_items_synthetic.csv
#   sample_data/item_dispute_codes_synthetic.csv
```

The generator builds internally consistent data — for each action code scenario it sets the correct combination of determination flags, dispute codes, pricing, partner cleansing status, and date fields. This means the model learns real relationships, not noise.

**Generated from 3,000 claims (default run):**

| File                                 | Rows    |
|--------------------------------------|---------|
| `claim_headers_synthetic.csv`        | 3,000   |
| `claim_items_synthetic.csv`          | 13,608  |
| `item_dispute_codes_synthetic.csv`   | 20,799  |

Action code distribution matches expected real-world proportions:

| Action Code | % of Items | Meaning                      |
|-------------|-----------|------------------------------|
| AC01        | ~54%      | Full Approval                |
| AC02        | ~12%      | Partial / Tolerance Adjusted |
| AC03        | ~10%      | Contract Issue               |
| AC04        | ~8%       | Product Issue                |
| AC05        | ~7%       | Customer Issue               |
| AC06        | ~4%       | Price Issue                  |
| AC07        | ~3%       | Claim Too Old                |
| AC08        | ~2%       | Duplicate                    |

> **Recommended scale for initial ML training:** run with `--claims 15000` to produce ~65,000 items. This gives enough data for robust cross-validation. Scale further once real data starts flowing.

#### Option B — Historical Data Extract (use when system data is accessible)

- Extract **3–5 years** of processed claims where items are fully resolved (not pending)
- Minimum recommended: **50,000+ resolved claim items**
- Include all outcomes: fully approved, partially processed, denied
- Capture all four tables: Claim Header, Claim Items, Item Dispute Codes, Item Action Codes
- The training label is the **action code from the Item Action Codes table** — map it to AC01–AC08 (see Step 1.2)

#### Option C — Hybrid Approach (recommended once partial real data is available)

Use synthetic data to **pre-train** the model, then **fine-tune** on real historical data as it becomes available. This avoids waiting for a large enough real dataset before starting development.

---

### Recommended Data Preparation Tools

| Tool | Purpose | When to Use |
|------|---------|-------------|
| **Faker + NumPy** (built-in) | Rule-based synthetic generation | Already used in `generate_synthetic_data.py` |
| **SDV (Synthetic Data Vault)** | Statistical synthetic generation — learns distributions from a real sample | When you have a small real dataset and want to expand it while preserving statistical patterns |
| **CTGAN / TVAE** | GAN-based tabular synthesis | When real data has complex inter-column dependencies that rule-based generation can't capture |
| **Gretel.ai** | Cloud synthetic data with privacy guarantees | When real data contains PII and you need privacy-safe training sets |
| **ydata-profiling** | Automated EDA reports (HTML) | Run on every dataset to quickly understand distributions, nulls, correlations |
| **Sweetviz** | Side-by-side EDA comparison | Compare synthetic vs. real data to validate the generator's fidelity |
| **Featuretools** | Automated feature engineering from relational tables | Automatically derive features from Header + Items + Dispute Codes joins |
| **pandas / Polars** | Data manipulation and cleaning | Core data processing — Polars is significantly faster for large datasets |
| **Great Expectations** | Data quality validation | Assert schema contracts and value ranges before training |

**Install the key tools:**
```bash
pip install sdv ydata-profiling sweetviz featuretools polars great_expectations
```

---

### Step 1.2 — Define the Target Label

#### What is NOT the target label

It is important to distinguish between three fields that are easy to confuse:

| Field | Role | Set By |
|---|---|---|
| `ITSTS` | Item processing status — reflects the current state of the item in the system (Approved / Partial / Denied) | Source system after processing. **Input feature, not the target label.** |
| `ACTUAL_ACTION_CODE` | The specific action that was historically applied to the item (AC01–AC08) | Derived from the Item Action Codes table. **This is the training label.** |
| `PREDICTION_STATUS` | "Auto Applied" or "Escalated for Manual Review" | **Derived automatically** from `PREDICTION_CONFIDENCE_SCORE >= 0.95`. Not a label — it is a business rule output. |

#### The target label: `ACTUAL_ACTION_CODE`

The model is a **multi-class classifier**. It learns to predict which action code (AC01–AC08) applies to each item. The label is sourced from the Item Action Codes table — the action that a human analyst or the system actually applied historically.

```
ACTUAL_ACTION_CODE  ←  sourced from Item Action Codes history
                        (the action that was applied to the item after processing)

AC01  Full Approval         — item paid as submitted
AC02  Partial Approval      — item paid with tolerance adjustment
AC03  Denied: Contract      — agreement expired, invalid, or not found
AC04  Denied: Product       — product unresolved or not on contract
AC05  Denied: Customer      — end customer not eligible or not cleansed
AC06  Denied: Price         — WAC equals or exceeds contract price
AC07  Denied: Claim Too Old — invoice outside filing window
AC08  Denied: Duplicate     — same invoice/item already claimed
```

#### How the fields relate at inference time

```
[ML Model]
    Inputs : item features (determination flags, variance, dispute codes, etc.)
    Output : PREDICTED_ACTION_CODE  (AC01–AC08)
           + PREDICTION_CONFIDENCE_SCORE  (0.0000–1.0000)
           + PREDICTION_EXPLANATION  (SHAP-based text)

[Business Rule — applied after model scores]
    IF  PREDICTION_CONFIDENCE_SCORE >= 0.95
    THEN  PREDICTION_STATUS = "Auto Applied"
          → action is enacted immediately (payment or denial triggered)
    ELSE  PREDICTION_STATUS = "Escalated for Manual Review"
          → prediction stored as suggestion; analyst must confirm
```

> `ITSTS` will already reflect the final item state **after** the action is applied — it is available as a training feature for historical data, but it must **never be used as the target label**, as it summarises the outcome rather than the specific action taken.

### Step 1.3 — Exploratory Data Analysis (EDA)

Run EDA with:
```bash
python eda_step1_3.py
```

---

#### Analysis 1 — Target Label Distribution

- Count and % of each `ACTUAL_ACTION_CODE` (AC01–AC08)
- Visualise as bar chart to confirm expected proportions
- Check for class imbalance — if any code has < 2% of items, consider oversampling

---

#### Analysis 2 — Submitter Credibility

A distributor (`CHPTRNR_XM`) may submit claims through one or multiple branches (`SUBBRANCH_XM`). Credibility is analysed at **both levels** because a distributor may be overall reliable but have one poorly performing branch, or vice versa.

**2a — Distributor-level credibility**

| Metric | How to Compute | What It Tells You |
|---|---|---|
| `dist_approval_rate` | % of items with `ACTUAL_ACTION_CODE = AC01` per `CHPTRNR_XM` | Overall accuracy of the distributor's submissions |
| `dist_agreement_match_rate` | % where `PRVAGRMT_XM = DETAGRMT_XM` per distributor | How often they submit the correct agreement ID |
| `dist_product_resolution_rate` | % where `DETMTRNR_XM` is not blank per distributor | How often their product data is recognisable |
| `dist_partner_cleansing_rate` | % where `PTRNR2CLEAN_XM = X` per distributor | How clean their end-customer data is |
| `dist_late_claim_rate` | % of items where `DDATE − INVOICEDATE_XM > 90 days` (AC07) | How often they file outside the window |
| `dist_duplicate_rate` | % of items with `ACTUAL_ACTION_CODE = AC08` per distributor | How often they submit duplicate claims |
| `dist_resubmission_rate` | % of items with `ORIGN = R` per distributor | How often they resubmit previously denied items |
| `dist_avg_variance_pct` | Mean of `CALCVAR_XM / CLAMT` per distributor | Whether they systematically over-submit prices |
| `dist_dispute_diversity` | Count of distinct dispute codes triggered per distributor | Broad pattern issues vs. narrow specific issues |

**2b — Branch-level credibility**

Repeat all distributor-level metrics grouped by `CHPTRNR_XM + SUBBRANCH_XM`.

Key additional question: **does branch approval rate deviate significantly from its parent distributor's rate?**

```
branch_deviation = branch_approval_rate − dist_approval_rate

Large negative deviation (e.g. < −15%)  →  branch is an outlier; higher scrutiny warranted
Near zero                                →  branch is consistent with distributor average
Large positive deviation                 →  branch is outperforming — understand why
```

**2c — Credibility Score**

Combine the individual metrics into a single composite score per distributor and per branch. Use this as an ML feature in Phase 2.

```
credibility_score =
    0.30 × approval_rate
  + 0.20 × agreement_match_rate
  + 0.20 × partner_cleansing_rate
  + 0.15 × product_resolution_rate
  + 0.10 × (1 − late_claim_rate)
  + 0.05 × (1 − duplicate_rate)
```

Scores range 0.0–1.0. Bucket into tiers for the model:

| Tier | Score Range | Interpretation |
|---|---|---|
| High | 0.80 – 1.00 | Reliable submitter — model can act with higher confidence |
| Medium | 0.55 – 0.79 | Generally reliable — standard processing |
| Low | 0.30 – 0.54 | Frequently inaccurate — model should be more conservative |
| New | < 5 claims history | Insufficient history — default to Escalated for Manual Review |

> **Important:** credibility scores must be computed using **only data prior to each training window cutoff** to prevent leakage. At inference time, scores are updated incrementally as new claims are resolved.

---

#### Analysis 3 — Determination Success Rates

- % of items with `DETMTRNR_XM` populated (product resolved)
- % of items with `DETAGRMT_XM` populated (agreement resolved)
- % of items with `DETUOM_XM` populated (UOM resolved)
- % of items with `PTRNR2FINAL_XM` populated (end customer resolved)
- Cross-tab: determination success rate by distributor — are certain submitters consistently unresolvable?

---

#### Analysis 4 — Provided vs. Determined Mismatches

- % where `PRVAGRMT_XM ≠ DETAGRMT_XM` (distributor submitted wrong agreement)
- % where `PRVUOM_XM` does not normalise to `DETUOM_XM` (wrong UOM)
- Mismatch rate by distributor — are certain submitters systematically submitting incorrect reference data?

---

#### Analysis 5 — Variance & Pricing Distribution

- Distribution of `CALCVAR_XM` — how spread are variances?
- % of items where `CALCVAR_XM <= ITMTL` (within tolerance)
- % where `DISTYPRC_XM >= FINCTRPR_XM` (WAC ≥ contract price → AC06)
- Average `CALCVAR_XM / CLAMT` by distributor — which submitters consistently over-price?

---

#### Analysis 6 — Dispute Code Analysis

- Frequency of each of the 35 dispute codes across all items
- Approval rate by dispute code — which codes are near-certain denials vs. recoverable?
- Co-occurrence matrix — which dispute codes appear together on the same item?
- Dispute code rate by distributor — which submitters trigger which codes most?

---

#### Analysis 7 — Claim Age & Timeliness

- Distribution of `DDATE − INVOICEDATE_XM` (days from invoice to claim)
- % of items filed within 30 / 60 / 90 days
- Late claim rate (> 90 days) by distributor and branch
- Correlation between claim age and approval rate

---

#### Analysis 8 — Re-submission Patterns

- % of items with `ORIGN = R` (re-submissions)
- Re-submission success rate: of re-submitted items, what % received AC01?
- Most common reason for original denial in re-submitted items (via `REFDC` lookup)
- Re-submission rate by distributor — are certain submitters heavy re-submitters?

---

#### Analysis 9 — Partner Cleansing Quality

- % of items with `PTRNR2CLEAN_XM = X` (sold-to cleansed)
- % of items with `PTRNR2FINAL_XM` populated (sold-to resolved to master)
- Correlation between cleansing failure and AC05 denial
- Partner cleansing rate by distributor and branch

---

#### Analysis 10 — Class Imbalance Check

- Plot approval / partial / denied item counts
- If any action code < 3% of total — flag for SMOTE or class weighting in Phase 3
- Check distributor representation — ensure training data covers all submitters fairly

---

## Phase 2 — Data Preparation & Feature Engineering

### Step 2.1 — Data Cleaning

Run with:
```bash
python data_cleaning.py
```
Produces `sample_data/claim_items_cleaned.csv` and prints a cleaning report.

---

#### Clean A — Filter Unlabeled Items (Pending)

Remove items where `ACTUAL_ACTION_CODE` is not yet assigned — these have no ground truth label and cannot be used for training.

```
Keep only items where ACTUAL_ACTION_CODE IN (AC01, AC02, AC03, AC04, AC05, AC06, AC07, AC08)
```

> In production data this corresponds to items where the Item Action Codes table has no resolved entry yet. Do not drop these at inference time — they are the items the model needs to score.

---

#### Clean B — String Normalization

All `CHAR` and `STRING` fields read from CSV may have leading/trailing whitespace. Strip all string columns before any comparison or encoding. Also normalize blank strings (`""`) to `None` — both mean "not provided" but behave differently in pandas.

---

#### Clean C — Date Standardization and Reconciliation

Three date-related issues exist in the schema:

**C1 — `PRVINVOICEDATE_XM` is a free-text STRING**

Distributors submit invoice dates in inconsistent formats (`20231115`, `11/15/2023`, `2023-11-15`). Parse into a standard date. If unparseable, mark as `invoice_date_parse_failed = True`.

**C2 — Reconcile the invoice date hierarchy**

```
INVOICEDATE_XM  =  OVRINVOICEDATE_XM  (if override is set)
                   else  INVOICEDATE_XM  (system-determined date)
                   else  parsed PRVINVOICEDATE_XM
                   else  NaT  → flag as missing (EE dispute code territory)
```

**C3 — Derive `days_to_claim`**

```
days_to_claim = DDATE (from header) − INVOICEDATE_XM (reconciled)
```

Flag items where `days_to_claim < 0` — invoice date is after the claim date, which is logically impossible. These are data entry errors.

---

#### Clean D — Blank Encoding for Determined Fields

Blank values in determined fields are **informative** — they mean the system could not resolve the value. Do **not** impute them. Instead, encode each as a boolean flag that becomes a model feature.

| Source Field     | Cleaned Flag              | Meaning when False                        |
|------------------|---------------------------|-------------------------------------------|
| `DETMTRNR_XM`    | `product_determined`      | System could not identify the product     |
| `DETAGRMT_XM`    | `agreement_determined`    | System could not resolve the agreement    |
| `DETUOM_XM`      | `uom_determined`          | System could not resolve the UOM          |
| `PTRNR2FINAL_XM` | `partner2_resolved`       | Sold-to end customer not matched to master|
| `PTRNR3FINAL_XM` | `partner3_resolved`       | Ship-to end customer not matched to master|
| `DETPRGRM_XM`    | `program_determined`      | System could not resolve the program      |
| `AGRMT`          | `final_agreement_set`     | No final agreement available for pricing  |

---

#### Clean E — Consistency Checks and Flagging

Flag rows that fail internal consistency checks. These flags are kept as features — they carry signal. Do not drop these rows.

| Check | Flag | Reason |
|---|---|---|
| `FINCHBAMT_XM > 0` when `AASTS = R` | `amount_status_conflict` | Accepted amount > 0 but status says rejected |
| `CLAMT > 0` and `CALCVAR_XM != round(SBAMT - CLAMT, 2)` | `variance_calc_mismatch` | Variance field doesn't match computed difference |
| `QUANTITY_XM <= 0` when `CNTRB_XM = A` (sale) | `negative_sale_quantity` | Sale item with zero or negative quantity |
| `PODATE_XM > INVOICEDATE_XM` | `po_after_invoice` | PO date is after invoice date — data entry error |
| `SHIPDATE_XM > INVOICEDATE_XM` | `ship_after_invoice` | Ship date is after invoice date |
| `days_to_claim < 0` | `invoice_after_claim` | Invoice date is after claim submission date |
| `ORIGN = R` and (`REFDC` is blank or `REFIT` is blank) | `resubmission_missing_ref` | Re-submission without reference to original claim/item |
| `DISTYPRC_XM >= FINCTRPR_XM` and `FINCTRPR_XM > 0` | `wac_exceeds_contract_price` | WAC >= contract price; no rebate payable |
| `SBAMT <= 0` | `zero_submitted_amount` | Submitted amount is zero or negative |

---

#### Clean F — Outlier Detection on Amounts

Extreme outliers in financial fields can distort model training. Detect using IQR method and flag — do not drop.

Fields to check: `SBAMT`, `CALCVAR_XM`, `QUANTITY_XM`, `NETPR`

```
lower_bound = Q1 − 3.0 × IQR
upper_bound = Q3 + 3.0 × IQR
flag: amount_outlier = True if any field falls outside bounds
```

> Use a multiplier of 3.0 (not the standard 1.5) because large high-value medical device claims (robotics, implants) are legitimate and should not be incorrectly flagged.

---

#### Clean G — Currency Normalization

Normalize all currency amount fields to USD. In practice this requires a date-aware exchange rate lookup. For training on synthetic data (all USD) this step is a no-op — implement before production.

Fields to normalize: `SBAMT`, `NETVL`, `NETPR`, `CLAMT`, `FINCHBAMT_XM`, `CALCVAR_XM`

---

#### Cleaning Report

The script prints a full cleaning report:

```
Total items loaded
  A  Items excluded (no label / pending)
  B  String fields normalized
  C  Date parse failures  |  Reconciled invoice dates  |  Negative days_to_claim
  D  Determined field blanks encoded as boolean flags
  E  Consistency check flags (per check type)
  F  Amount outliers flagged
  G  Currency normalization applied

Total items in cleaned output
Cleaning flags added to output (usable as model features)
```

### Step 2.2 — Feature Engineering

**Agreement Signals** (strongest predictors of approval):

| Feature                            | Derived From                                        | Description                                              |
|------------------------------------|-----------------------------------------------------|----------------------------------------------------------|
| `agreement_determined`             | `DETAGRMT_XM` is not blank                          | Boolean — system could resolve the agreement             |
| `agreement_provided_matches_det`   | `PRVAGRMT_XM` matches `DETAGRMT_XM`                 | Boolean — distributor submitted the correct agreement ID |
| `agreement_was_overridden`         | `OVRAGRMT_XM` is not blank                          | Boolean — agreement needed manual correction             |
| `final_agreement_set`              | `AGRMT` is not blank                                | Boolean — a final agreement exists for calculation       |

**Product Signals:**

| Feature                            | Derived From                                        | Description                                              |
|------------------------------------|-----------------------------------------------------|----------------------------------------------------------|
| `product_determined`               | `DETMTRNR_XM` is not blank                          | Boolean — system could identify the product              |
| `product_was_overridden`           | `OVRMTRNR_XM` is not blank                          | Boolean — product needed manual correction               |
| `product_group1`                   | `PRDGRP1H_XM`                                      | Encoded product hierarchy group (e.g. SURG, ORTH, CARD) |

**Partner / End Customer Signals:**

| Feature                            | Derived From                                        | Description                                              |
|------------------------------------|-----------------------------------------------------|----------------------------------------------------------|
| `partner2_cleansing_complete`      | `PTRNR2CLEAN_XM = X`                                | Boolean — sold-to end customer was fully cleansed        |
| `partner2_final_resolved`          | `PTRNR2FINAL_XM` is not blank                       | Boolean — sold-to mapped to a known customer master      |
| `partner3_cleansing_complete`      | `PTRNR3CLEAN_XM = X`                                | Boolean — ship-to end customer was fully cleansed        |
| `partner3_final_resolved`          | `PTRNR3FINAL_XM` is not blank                       | Boolean — ship-to mapped to a known customer master      |
| `partner_provided_vs_cleansed_match`| Compare `PTRNR2NAME_XM` with `PTRNR2CLNAME_XM`     | String similarity score (e.g. Jaro-Winkler)              |

**UOM Signals:**

| Feature                            | Derived From                                        | Description                                              |
|------------------------------------|-----------------------------------------------------|----------------------------------------------------------|
| `uom_determined`                   | `DETUOM_XM` is not blank                            | Boolean — system resolved the unit of measure            |
| `uom_provided_matches_det`         | `PRVUOM_XM` normalizes to `DETUOM_XM`               | Boolean — distributor submitted compatible UOM           |
| `uom_was_overridden`               | `OVRUOM_XM` is not blank                            | Boolean — UOM needed manual correction                   |

**Pricing & Variance Signals** (key financial features):

| Feature                            | Derived From                                        | Description                                              |
|------------------------------------|-----------------------------------------------------|----------------------------------------------------------|
| `calc_variance`                    | `CALCVAR_XM`                                        | Absolute variance between submitted and calculated amount|
| `variance_within_tolerance`        | `CALCVAR_XM <= ITMTL`                               | Boolean — variance is within allowed tolerance           |
| `variance_pct`                     | `CALCVAR_XM / CLAMT`                                | Variance as % of calculated amount                       |
| `auto_adjustment_applied`          | `AAAMT > 0`                                         | Boolean — system applied an auto-adjustment              |
| `submitted_contract_price_matches` | `SUBCONPRC_XM ≈ FINCTRPR_XM`                        | Boolean — submitted price matches determined price       |
| `submitted_wac_matches`            | `DISTYPRC_XM ≈ FINWAC_XM`                           | Boolean — submitted WAC matches determined WAC           |
| `accepted_amount_status`           | `AASTS`                                             | A = accepted, R = rejected (encode as binary)            |
| `final_claim_amount`               | `FINCHBAMT_XM`                                      | Final payable amount (0 = denied)                        |

**Date / Timeliness Signals:**

| Feature                            | Derived From                                        | Description                                              |
|------------------------------------|-----------------------------------------------------|----------------------------------------------------------|
| `days_invoice_to_claim`            | `DDATE − INVOICEDATE_XM`                            | Days from invoice to claim submission                    |
| `within_claim_window`              | `days_invoice_to_claim <= policy_window`            | Boolean — claim filed within manufacturer's allowed window|
| `invoice_date_provided`            | `PRVINVOICEDATE_XM` is not blank                    | Boolean — distributor provided an invoice date           |
| `invoice_date_overridden`          | `OVRINVOICEDATE_XM` is not blank                    | Boolean — invoice date was manually corrected            |
| `is_resubmission`                  | `ORIGN = R`                                         | Boolean — this is a re-submitted item                    |
| `claim_period_days`                | `TODAT − FRDAT` from header                         | Length of claim period in days                           |

**Dispute Code Signals** (directly encode which of 35 codes are present):

| Feature                            | Description                                                              |
|------------------------------------|--------------------------------------------------------------------------|
| `dispute_code_count`               | Total number of dispute codes on the item                                |
| `has_contract_dispute`             | Any of: AA, BB, CC, DD present                                           |
| `has_product_dispute`              | Any of: KK, LL, MM, NN present                                           |
| `has_customer_dispute`             | Any of: FF, GG, HH, II, JJ present                                       |
| `has_distributor_dispute`          | Any of: OO, PP, QQ, XD present                                           |
| `has_price_dispute`                | Any of: SS, UU, XP, ID, NR present                                       |
| `has_uom_dispute`                  | Any of: RR, A3, A5 present                                               |
| `has_date_dispute`                 | Any of: EE, A2, DD present                                               |
| `has_duplicate_flag`               | YY present                                                               |
| `has_tolerance_adjustment`         | TA present                                                               |
| `dispute_code_one_hot`             | One-hot encode each of the 35 codes as a binary feature                  |
| `dispute_code_denial_rate`         | Historical denial rate per code from training data                       |

**Distributor-Level Historical Features:**

| Feature                            | Description                                                              |
|------------------------------------|--------------------------------------------------------------------------|
| `distributor_approval_rate`        | Historical item-level approval rate for `CHPTRNR_XM`                    |
| `distributor_avg_variance_pct`     | Distributor's average `CALCVAR_XM / CLAMT` historically                  |
| `distributor_dispute_diversity`    | Number of distinct dispute codes used by this distributor                |
| `distributor_resubmission_rate`    | % of items from this distributor that are re-submissions                 |
| `days_since_last_claim`            | Recency signal for this distributor                                      |

### Step 2.3 — Train / Validation / Test Split

```
Training set:    70%  (oldest records — time-ordered)
Validation set:  15%  (mid-period)
Test set:        15%  (most recent — held out)
```

> Use **time-based splitting** (not random). Distributor-level historical features must be computed using only data available before the split point to prevent leakage.

### Step 2.4 — Handle Class Imbalance

- Compute approval / partial / denial ratio
- If imbalanced (typical: ~60% approve, ~25% partial, ~15% deny):
  - Use `class_weight='balanced'` in tree models
  - Evaluate using macro F1-score and per-class AUC, not accuracy
  - Optionally apply SMOTE on the minority class (training set only)

---

## Phase 3 — Model Development

### Step 3.1 — Rule-Based Baseline

Mirror existing system logic as a pre-ML baseline to predict action codes:

```
Predict AC01  if:  agreement_determined=True
                   AND product_determined=True
                   AND partner2_final_resolved=True
                   AND variance_within_tolerance=True
                   AND within_claim_window=True
                   AND dispute_code_count=0

Predict AC02  if:  variance_within_tolerance=True AND AAAMT > 0

Predict AC03  if:  has_contract_dispute=True (AA, BB, CC, DD)

Predict AC04  if:  has_product_dispute=True (KK, LL, MM, NN)

Predict AC05  if:  has_customer_dispute=True (FF, GG, HH, II, JJ)

Predict AC06  if:  has_price_dispute=True (SS, UU, XP, NR)

Predict AC07  if:  within_claim_window=False (A2)

Predict AC08  if:  has_duplicate_flag=True (YY)
```

Measure per-action-code precision/recall to set the performance benchmark.

### Step 3.2 — ML Model Candidates

The model is a **multi-class classifier** — it predicts one of AC01–AC08 per item.

| Model                   | Why Consider It                                                          |
|-------------------------|--------------------------------------------------------------------------|
| Logistic Regression     | Fast, interpretable baseline for multi-class                             |
| Random Forest           | Handles mixed features well, good probability calibration                |
| **XGBoost / LightGBM**  | Best performance on tabular claims data — recommended                    |
| CatBoost                | Strong with high-cardinality categoricals (distributor IDs, agreement IDs)|

**Recommended: XGBoost or LightGBM** — native handling of missing values (important for blank determined fields), fast training, well-calibrated probabilities, and SHAP-compatible.

> **Note on probability calibration**: Since `PREDICTION_STATUS` is set at a hard 95% threshold, model probability calibration (Platt scaling or isotonic regression) is important — the model must emit reliable probabilities, not just rank predictions correctly.

### Step 3.3 — Training Pipeline

```python
# Step-by-step pipeline
1.  Merge: Claim Header + Claim Items + Item Dispute Codes + Item Action Codes
2.  Compute determination flags (agreement_determined, product_determined, etc.)
3.  Compute variance features (calc_variance, variance_pct, variance_within_tolerance)
4.  Compute partner cleansing features (partner2_cleansing_complete, etc.)
5.  Encode dispute codes (one-hot for 35 codes + grouped category flags)
6.  Join distributor historical features (computed on training window only)
7.  Encode categoricals (PRDGRP1H_XM, BUSUNIT_XM, SATRANTYPE_XM)
8.  Define target label: PREDICTED_ACTION_CODE (AC01–AC08) from historical action codes
9.  Train multi-class model with 5-fold stratified cross-validation
10. Tune hyperparameters with Optuna
11. Calibrate probabilities (Platt scaling) to ensure 0.95 threshold is reliable
12. Generate: predicted_action_code, prediction_confidence_score, SHAP explanation
13. Apply rule: score >= 0.95 → prediction_status = "Auto Applied"
                score <  0.95 → prediction_status = "Escalated for Manual Review"
```

### Step 3.4 — Confidence Threshold & Prediction Status

```
prediction_confidence_score >= 0.95
    → PREDICTION_STATUS = "Auto Applied"
    → Action code is immediately enacted (payment or denial triggered)

prediction_confidence_score < 0.95
    → PREDICTION_STATUS = "Escalated for Manual Review"
    → Prediction is stored as a suggestion; analyst must confirm before action
```

| Predicted Code | Auto Apply (≥ 0.95)              | Escalate (< 0.95)                  |
|----------------|----------------------------------|------------------------------------|
| AC01           | Payment initiated automatically  | Analyst reviews before paying      |
| AC02           | Adjusted payment auto-processed  | Analyst confirms adjustment amount |
| AC03–AC08      | Denial issued automatically      | Analyst confirms denial reason     |

> The 95% threshold is deliberately conservative to minimize erroneous auto-denials and auto-approvals. Expected outcome: ~50–65% of items Auto Applied, ~35–50% Escalated for Manual Review at launch, improving as the model matures.

---

## Phase 4 — Evaluation & Validation

### Step 4.1 — Metrics

| Metric                          | Why It Matters                                                              |
|---------------------------------|-----------------------------------------------------------------------------|
| **Precision (per action code)** | Of items auto-applied with AC01, how many were genuinely correct?           |
| **Recall (per action code)**    | Of items that should receive AC01, how many did we correctly predict?       |
| **Macro F1-Score**              | Balanced performance across all 8 action code classes                       |
| **AUC-ROC (per class)**         | Discriminative power for each action code prediction                        |
| **Auto-apply rate**             | % of items where `PREDICTION_STATUS = Auto Applied` (score ≥ 0.95)         |
| **Escalation rate**             | % of items routed to manual review (score < 0.95)                           |
| **Prediction accuracy at 0.95** | Of Auto Applied items, what % had the correct action code confirmed later?  |
| **Financial accuracy**          | $ value of correctly vs. incorrectly auto-applied payment decisions         |
| **Override rate**               | % of Escalated items where analyst chooses a different action code          |
| **Calibration error (ECE)**     | How well do predicted probabilities match actual correctness rates?         |

### Step 4.2 — Business Validation

- Back-test on 6 months of historical resolved items
- Present confusion matrix in both **item count** and **$ value** terms
- Calculate: **FINCHBAMT_XM dollars correctly auto-approved** vs. **incorrectly auto-approved**
- Key stakeholder question: "If we auto-approved everything the model recommended, how much would we over-pay?"

### Step 4.3 — Explainability (SHAP)

Use **SHAP values** for each prediction:
- Why was this item approved / denied?
- Top contributing features per item decision
- Required for analyst trust, distributor dispute resolution, and audit compliance
- Aggregate SHAP to identify which dispute codes and determination failures drive the most denials

---

## Phase 5 — Business Rules Integration

### Step 5.1 — Hard Rules (Pre-ML Filter)

Applied **before** the ML model — these are absolute:

| Condition                                              | Action                   | Dispute Code |
|--------------------------------------------------------|--------------------------|--------------|
| `INVOICEDATE_XM` is blank or invalid                   | AUTO_DENY                | EE           |
| `DDATE − INVOICEDATE_XM > policy_window` (e.g. 90 days)| AUTO_DENY               | A2           |
| `YY` dispute code already present (duplicate)          | AUTO_DENY                | YY           |
| `AGRMT` is blank (no agreement resolved at all)        | AUTO_DENY                | AA           |
| `DETMTRNR_XM` blank AND `OVRMTRNR_XM` blank           | AUTO_DENY                | NN           |
| `CALCVAR_XM < 0` (distributor WAC > contract price)    | AUTO_DENY                | NR           |
| `QUANTITY_XM <= 0` or negative with `CNTRB_XM = A`    | AUTO_DENY                | QP           |

### Step 5.2 — Post-ML Override Rules

Applied **after** the ML model for compliance:

| Condition                                       | Override Action          |
|-------------------------------------------------|--------------------------|
| `FINCHBAMT_XM > $50,000` (single item)          | Force MANUAL_REVIEW      |
| Distributor on fraud watch list                 | Escalate to manager      |
| `ORIGN = R` (re-submission) AND first attempt denied for contract reason | Force MANUAL_REVIEW |
| New distributor (< 6 months history)            | Force MANUAL_REVIEW      |
| ML decision conflicts with hard rule            | Hard rule always wins    |

### Step 5.3 — Decision Cascade

```
[Item Submitted]
      ↓
[Hard Rule Check]
      ├── Rule matched?
      │     → Set PREDICTED_ACTION_CODE (e.g. AC07 for A2, AC08 for YY)
      │     → Set PREDICTION_CONFIDENCE_SCORE = 1.0000 (deterministic rule)
      │     → Set PREDICTION_EXPLANATION = rule description
      │     → Set PREDICTION_STATUS = "Auto Applied"
      │     → Act on item → EXIT
      └── No match ↓
[ML Model Scoring]
      ├── Predict PREDICTED_ACTION_CODE (AC01–AC08)
      ├── Set PREDICTION_CONFIDENCE_SCORE
      ├── Generate PREDICTION_EXPLANATION (top SHAP drivers)
      └── Apply threshold:
            score >= 0.95 → PREDICTION_STATUS = "Auto Applied"
                            → Trigger payment or denial immediately
            score <  0.95 → PREDICTION_STATUS = "Escalated for Manual Review"
                            → Write prediction fields to item record
                            → Route to analyst queue
            ↓
[Post-ML Override Check] (for Auto Applied items only)
      ├── Override triggered? (high-value, fraud watch, new distributor)
      │     → Change PREDICTION_STATUS to "Escalated for Manual Review"
      │     → Override reason logged
      └── No override ↓
[Audit Log: DONUM, ITMNR, PREDICTED_ACTION_CODE, PREDICTION_CONFIDENCE_SCORE,
            PREDICTION_STATUS, model_version, top_features, timestamp]
```

---

## Phase 6 — Deployment

### Step 6.1 — API Design

```
POST /api/v1/claims/score

Request:
{
  "DONUM": "CL2024001",
  "header": { "CHPTRNR_XM": "MEDLINE-US", "SBAMT": 4875.60, ... },
  "items": [
    {
      "ITMNR": "000010",
      "DETMTRNR_XM": "MDTK-SST-10MM",
      "AGRMT": "AGR-HCA-23001",
      "CALCVAR_XM": 0.00,
      "PTRNR2CLEAN_XM": "X",
      "PTRNR2FINAL_XM": "MAYO-US-001",
      ...
    }
  ],
  "dispute_codes": [ { "ITMNR": "000010", "DISPUTE_CODE": "TA", ... } ]
}

Response:
{
  "DONUM": "CL2024001",
  "items_auto_applied": 2,
  "items_escalated": 1,
  "item_predictions": [
    {
      "ITMNR": "000010",
      "PREDICTED_ACTION_CODE": "AC01",
      "PREDICTION_CONFIDENCE_SCORE": 0.9732,
      "PREDICTION_EXPLANATION": "Agreement determined (AGR-HCA-23001), product resolved (MDTK-SST-10MM), partner cleansed and matched, zero variance within tolerance.",
      "PREDICTION_STATUS": "Auto Applied"
    },
    {
      "ITMNR": "000020",
      "PREDICTED_ACTION_CODE": "AC02",
      "PREDICTION_CONFIDENCE_SCORE": 0.8841,
      "PREDICTION_EXPLANATION": "Tolerance adjustment applied (TA). Submitted price exceeds contract price by $400; auto-adjusted amount within tolerance. Confidence below 0.95 — analyst confirmation required.",
      "PREDICTION_STATUS": "Escalated for Manual Review"
    }
  ],
  "model_version": "v1.0",
  "scored_at": "2026-03-29T10:00:00Z"
}
```

### Step 6.2 — Integration Points

- **Source System (SAP / Oracle CRM)**: Sends claims via API or message queue
- **Claims Portal**: Displays MANUAL_REVIEW queue to analysts with SHAP explanations
- **ERP Payment Queue**: Receives AUTO_APPROVE decisions to initiate payment
- **Distributor Portal**: Shows claim status and dispute code explanations
- **Audit Database**: Logs every prediction with model version and feature values

### Step 6.3 — Architecture

```
[Claim Source — ERP / Claims Portal]
              ↓
     [Message Queue (Kafka / SQS)]
              ↓
       [Claim Scoring Service]
          ├── Hard Rule Engine
          ├── Feature Engineering (determination flags, variance, partner cleansing)
          ├── ML Model (XGBoost)  ←  loaded from Model Registry
          ├── Post-ML Override Engine
          └── SHAP Explainer
              ↓
       [Decision Router]
          ├── AUTO_APPROVE  →  ERP Payment Queue
          ├── AUTO_DENY     →  Denial Notification + Dispute Codes
          └── MANUAL_REVIEW →  Analyst Queue with explanations
              ↓
       [Audit & Logging Service]
```

---

## Phase 7 — Monitoring & Retraining

### Step 7.1 — Production Monitoring

| Metric                          | Alert Threshold                          |
|---------------------------------|------------------------------------------|
| Auto-approval rate              | Drop > 10% week-over-week                |
| Average model confidence score  | Falls below 0.70                         |
| MANUAL_REVIEW queue growth      | Grows > 20% above 4-week baseline        |
| Feature drift (PSI)             | PSI > 0.2 on `CALCVAR_XM`, `dispute_code_count`, `agreement_determined` |
| Financial error rate            | > 0.5% of `FINCHBAMT_XM` auto-approved $ |

### Step 7.2 — Feedback Loop

- Analysts record decisions on MANUAL_REVIEW items → new labeled training data
- Monthly: compare model decisions vs. analyst overrides; compute override rate per dispute code
- Flag items where model was wrong → root-cause to specific feature failures

### Step 7.3 — Retraining Schedule

| Trigger                                    | Action                           |
|--------------------------------------------|----------------------------------|
| Monthly (scheduled)                        | Incremental retrain on new data  |
| Override rate > 15%                        | Full retrain                     |
| New dispute code introduced                | Add feature encoding, retrain    |
| Major contract policy change               | Full retrain + rule update       |
| Model AUC drops > 5% from baseline         | Immediate investigation          |
| New distributor added to program           | Re-evaluate distributor features |

### Step 7.4 — Model Versioning

- Store each version with: training date, data snapshot date, feature list, and test AUC
- A/B test new versions on 10% of traffic before full rollout
- Maintain rollback to previous version

---

## Technology Stack

| Layer               | Recommended Tools                                       |
|---------------------|--------------------------------------------------------|
| Data Storage        | PostgreSQL / Snowflake / Azure SQL                      |
| Data Processing     | Python (Pandas, Polars), Apache Spark for large scale  |
| ML Framework        | Scikit-learn, XGBoost, LightGBM                        |
| Explainability      | SHAP                                                   |
| Experiment Tracking | MLflow                                                 |
| Model Serving       | FastAPI + Docker / Azure ML / AWS SageMaker            |
| Orchestration       | Apache Airflow / Prefect                               |
| Monitoring          | Evidently AI, Grafana                                  |
| Feature Store       | Feast / Tecton (optional, for scale)                   |

---

## Risk & Compliance Considerations

| Risk                              | Mitigation                                                                 |
|-----------------------------------|----------------------------------------------------------------------------|
| Auto-approving fraudulent claims  | Hard pre-ML rules + post-ML fraud watchlist check                          |
| Denying valid distributor claims  | Conservative AUTO_DENY threshold; route edge cases to MANUAL_REVIEW        |
| Regulatory audit requirements     | Full audit trail: every item decision logged with DONUM, ITMNR, model version, score, SHAP features |
| Distributor disputes decision     | SHAP-based explanations map to dispute codes; distributor-facing portal shows reason |
| Training data bias by distributor | Ensure training data covers all `CHPTRNR_XM` values; monitor per-distributor approval rates |
| Model drift after policy changes  | PSI monitoring on key features + retraining trigger                        |
| Agreement / product master changes| Re-determine flags when master data changes; invalidate stale cache        |

---

## Getting Started — Next Steps

- [ ] Step 1: Export 3–5 years of resolved claim items (`ITSTS` labeled) from source system
- [ ] Step 2: Validate field population rates — especially `DETMTRNR_XM`, `DETAGRMT_XM`, `PTRNR2FINAL_XM`, `CALCVAR_XM`
- [ ] Step 3: Run EDA on determination success rates and dispute code frequency
- [ ] Step 4: Build feature engineering pipeline using determination flags and variance features
- [ ] Step 5: Train rule-based baseline and measure precision/recall
- [ ] Step 6: Train XGBoost/LightGBM model; compare against baseline
- [ ] Step 7: Back-test on 6-month holdout; validate financially ($ correct vs. $ incorrect)
- [ ] Step 8: Align hard rules with compliance and business teams
- [ ] Step 9: Build scoring API and integrate with claims portal MANUAL_REVIEW queue
- [ ] Step 10: Instrument PSI monitoring on determination flags and variance features

---

*Last updated: 2026-03-29*
