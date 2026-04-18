# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Zindi competition: predict `next_3m_txn_count` (total bank transactions per customer, Nov 2015–Jan 2016) for ~3,584 Nedbank customers. This is a regression problem scored with **RMSLE** (Root Mean Squared Logarithmic Error). Predictions must be non-negative. Top 25 on leaderboard are invited to the in-person finale at Nedbank Johannesburg on 9 May 2026.

## Key Commands

```bash
# Local evaluation (requires a reference CSV with ground truth)
python src/evaluate.py <submission.csv> <reference.csv>

# Example
python src/evaluate.py submission.csv data/PublicReference.csv
```

## Repository Structure

- `data/` — raw parquet/csv files (train, test, sample_submission, variable_definitions, three feature parquets)
- `src/evaluate.py` — local RMSLE scoring script
- `src/starter_notebook.ipynb` — baseline: load data, join, basic FE, train model
- `src/eda/customer_demographics.ipynb` — completed demographics EDA
- `info/` — reference docs: competition description (`INFO.md`), data dictionary (`DATA.md`), demographics EDA summary (`DEMOGRAPHICS_EDA.md`), TFT research & strategy (`RESEARCH.md`, `RESEARCH.pdf`)

## Data Architecture

Three feature sources in `data/` join to Train/Test via `UniqueID`:

- **data/transactions_features.parquet** (~18M rows): Individual transactions Dec 2012–Oct 2015. Primary feature source. `TransactionAmount` is signed (negative=debit, positive=credit). Join on `UniqueID` (or `AccountID` for account-level work — customers can have multiple accounts). **EDA not yet done.**
- **data/financials_features.parquet** (~372K rows): Monthly financial snapshots Dec 2013–Oct 2015 by product (Transactional/Investments/Mortgages). 567 customers have no records here — always use left joins. `AccountID` is 100% null for Mortgages rows. **EDA not yet done.**
- **data/demographics_clean.parquet** (~12K rows, one per customer): Static demographics. Full coverage of train+test. **EDA complete** — see `info/DEMOGRAPHICS_EDA.md` for field-by-field findings and cleaning code.

Train has 8,360 customers; Test has 3,584; total universe is 11,944.

## Demographics EDA Key Findings (completed)

- All 11,944 customers have a 1:1 demographic row; no gaps, no duplicates, no leakage
- Fields to **drop**: `CustomerStatus` (99.9% Active), `LowIncomeFlag` (redundant with IncomeCategory), `AnnualGrossIncome` (prefer IncomeCategory — extreme skew, 6.2% null)
- Fields needing **cleaning**: `BirthDate` (619 suspect ages >100; impute with median + `age_is_suspect` flag), `CustomerOnboardingChannel` (merge `F2F`→`FACE-TO-FACE`, `NON F2F`→`NON-FACE-TO-FACE`), `ClientType` (merge 2 `Estate` into `Individual – Adult`), `CustomerBankingType` (merge 22 `MAIN BANK` into `PRIMARY`)
- `ResidentialCityName` (550 unique, 226 test-only cities) — map to province-level + metro flag
- `CountryCodeNationality` (70 codes, 93.7% ZA) — collapse to ZA vs non-ZA
- `CertificationTypeDescription` is actually education level — rename to `EducationLevel`
- Sentinel values ("Not Disclosed / Unknown", "Other / Unclassified") are real subpopulations — treat as learned embeddings, not missing data
- Train/test demographic distributions are near-identical — no domain shift
- See `info/DEMOGRAPHICS_EDA.md` for the full recommended feature pipeline and cleaning code

## Data Pitfalls

- The prediction window (Nov–Jan) spans the South African holiday season — seasonality matters (Black Friday, early Dec payroll, 42–49 day gap to Jan payday)
- `BirthDate` needs cleaning: 619 suspect ages, but no common placeholder dates found
- Financials `AccountID` is 100% null for Mortgages — join via `UniqueID` instead
- Submission format must match `data/sample_submission.csv` exactly: columns `UniqueID`, `next_3m_txn_count`
- Watch for reversal pairs in transactions (same |amount|, opposite sign, minutes apart)
- Do NOT drop dormant customers — they appear in the test set

## Modeling Strategy (from info/RESEARCH.md)

- **Primary approach**: Temporal Fusion Transformer (TFT) via PyTorch Forecasting, ensembled with LightGBM-Tweedie
- **Problem formulation**: Formulation D (rolling 3-month aggregate as single-step target) as primary; Formulation A (monthly 3-step, then sum) as ensemble partner
- **Target transform**: `log1p` + RMSE loss = exact RMSLE surrogate. Do NOT apply Jensen's exp(σ²/2) correction
- **Validation**: Time-based rolling-origin CV with proxy holdout Nov 2014–Jan 2015
- **Post-processing**: clip at 0, leave as float, multiplicative calibration constant on OOF

## Submission Format

CSV with columns `UniqueID` and `next_3m_txn_count`. Must cover all 3,584 test customers. No NaN or negative values allowed.
