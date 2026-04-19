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
- `src/eda/financial_features.ipynb` — completed financials EDA
- `src/eda/transaction_features.ipynb` — completed transactions EDA
- `info/` — reference docs: competition description (`INFO.md`), data dictionary (`DATA.md`), demographics EDA summary (`DEMOGRAPHICS_EDA.md`), financials EDA summary (`FINANCIALS_EDA.md`), transactions EDA summary (`TRANSACTIONS_EDA.md`), target imputation strategy (`TARGET_IMPUTATION.md`), TFT research & strategy (`RESEARCH.md`, `RESEARCH.pdf`)

## Data Architecture

Three feature sources in `data/` join to Train/Test via `UniqueID`:

- **data/transactions_features.parquet** (~18M rows): Individual transactions Dec 2012–Oct 2015. Primary feature source. `TransactionAmount` is signed (negative=debit, positive=credit). Join on `UniqueID` (or `AccountID` for account-level work — customers can have multiple accounts). **EDA complete** — see `info/TRANSACTIONS_EDA.md` for findings and feature pipeline.
- **data/financials_features.parquet** (~372K rows): Monthly financial snapshots Dec 2013–Oct 2015 by product (Transactional/Investments/Mortgages). 567 customers have no records here — always use left joins. `AccountID` is 100% null for Mortgages rows. **EDA complete** — see `info/FINANCIALS_EDA.md` for findings and feature pipeline.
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

## Financials EDA Key Findings (completed)

- 567 customers (4.7%) have no financial data — proportional across train/test, no domain shift. Use `has_financials=0` flag
- Three products: Transactional (99% of fin customers), Investments (36.1%), Mortgages (28.6%). 47% have Transactional only
- **Dual-snapshot structure**: two snapshots per month (early + late), not one. Aggregate via mean per customer×product×month
- **93.2% of series have internal gaps** (missing months). Forward-fill gaps, zero-fill start-of-series, add `financial_data_available` binary
- **Critical Oct 2015 data anomaly**: Transactional NIR median collapses from ~459 to 0; Mortgages NII drops 7×. This is the last encoder step — forward-fill from Sep 2015 where values look anomalous
- NII and NIR are largely independent signals (correlation near zero overall) — retain both
- NII is heavily skewed (range −R244K to R418K). Transform with `sign(x) · log1p(|x|)` + `GroupNormalizer`
- Investments NIR is effectively zero — carries no signal
- Transactional NII shows a genuine improving trend (−149→−102 over 23 months); only real temporal signal in financials
- Feature pipeline produces 8 time-varying covariates (per-product + total NII/NIR), 3 static product flags, 1 `has_financials` flag
- Train/test financial distributions are near-identical — no domain shift
- See `info/FINANCIALS_EDA.md` for the full recommended feature pipeline and cleaning code

## Transactions EDA Key Findings (completed)

- **Perfect coverage**: all 11,944 customers have transaction data (unlike financials' 567 missing). No `has_transactions` flag needed
- 18M rows, 35 months (Dec 2012–Oct 2015), 1,041 distinct dates
- 14.4% of customers have multiple accounts (85.6% single account). Use `n_accounts` as static feature
- 366 exact duplicate rows — remove. 75,372 near-duplicates are legitimate same-day transactions — keep
- **`ReversalTypeDescription` is misnamed** — it is actually a processing method (Manual 67.1% / System 32.7% / Not Applicable 0.2%), NOT a reversal indicator. Rename to `ProcessingMethod`. Cannot use it to detect actual reversals
- `TransactionAmount` sign: negative=outflow (81.3%), positive=inflow (14.6%), zero=maintenance (4.2%). SA banking convention: Credit=outflow, Debit=inflow (opposite of US convention)
- Statement balance has **hard caps at ±R1,000,000** (2.8% censored). Replace with NaN + `balance_is_capped` binary
- **December 2012 is a partial month** — only 31,718 txns vs ~500K in Jan 2013. Exclude from rolling windows or flag with `is_partial_month`
- Day-of-week is **nearly uniform** — dominated by automated batch processing (89.6% "System Defined"). `n_weekdays`/`n_weekends` features carry minimal signal; replace with `n_business_days` + `n_public_holidays`
- Day-of-month shows strong **U-shape** (peaks on 1st and 25th–28th) reflecting SA payroll cycles — collapses away at monthly grain
- **October 2015 transaction type reclassification**: Debit Orders spiked 60% while Other/Unclassified dropped 50% — a data artifact, not behavioral. Total counts unaffected. Correct or smooth per-type features
- Customer history: median 34 months, 75% have ≥30 months. Only 30 customers (0.3%) are dormant. 213 (1.8%) have <3 active months. Set `min_encoder_length=2`
- **Zero-inflation rate**: 10.48% at monthly cell level (below 15% threshold), but **0% in the target** (min=1). `log1p + MSE` is clean
- **Seasonal uplift YoY correlation: 0.044** — individual seasonal patterns are pure noise, not learnable. Aggregate December dip (−26%) exists but customer-specific deviations don't repeat. This weakens formulation A's advantage over D
- **Recency dominates seasonality**: last-3m naive baseline (RMSLE 0.4826) beats year-ago same-window (0.5493). The TFT must beat 0.4826
- Target: mean 145, median 102, std 152, min 1, max 1,794. Correlation with Aug–Oct 2015 count is 0.94
- Transfers & Payments dominate (77.1% of all transactions). For per-type features: top-3 individual + `n_other_types` + type entropy, or keep all 13 and let VSN select
- Feature pipeline: ~20 time-varying covariates (volume, amount, type, processing, balance, activity, lags/rolling) + 6 static features per customer
- See `info/TRANSACTIONS_EDA.md` for the full recommended feature pipeline and cleaning code

## Target Imputation Strategy (from info/TARGET_IMPUTATION.md)

The rolling 3-month target (`A_t = M_{t+1} + M_{t+2} + M_{t+3}`) cannot be computed directly for the last 2 of ~30 timesteps per group, because the final window's monthly breakdown is unavailable.

- **Algebraic reduction**: Three unknown months (`M5`, `M6`, `M7`) collapse to **two independent estimates** (`M5_hat`, `M7_hat`). `M6` is fully absorbed by the known final aggregate `A4 = M5 + M6 + M7`
- **Formulas**: `A2 = M3 + M4 + M5_hat` and `A3 = M4 + A4 - M7_hat` — each imputed aggregate depends on only one estimated value
- **Method**: Historical proportion allocation — compute average share each month contributed to its 3-month total from 1–2 years of same-month history, anchored to current-period level
- **Fallback**: For groups with implausible imputations (inconsistent with recent trend), use equal split `A4 / 3`
- **Constraint**: `M5 + M6 + M7 = A4` is maintained exactly; sanity-clip for non-negativity
- **Impact on TFT**: Only 2 of ~30 targets per group are imputed; imputed values appear only as decoder targets (never encoder inputs); effectively small label noise on a minority of training samples
- **Risks to monitor**: Validation windows landing on imputed positions (evaluation contamination), systematic bias in historical shares across groups
- **Provenance**: Every imputed row must carry a `target_imputed` flag and record the method used (historical share vs. fallback)

## Data Pitfalls

- The prediction window (Nov–Jan) spans the South African holiday season — seasonality matters (Black Friday, early Dec payroll, 42–49 day gap to Jan payday)
- `BirthDate` needs cleaning: 619 suspect ages, but no common placeholder dates found
- **October 2015 financials are corrupted** — Transactional NIR and Mortgages NII collapse, likely a data processing artifact. Forward-fill from September where anomalous
- Financials `AccountID` is 100% null for Mortgages — join via `UniqueID` instead
- Financials have a dual-snapshot structure (two per month) and 93.2% of series have internal gaps — must aggregate and forward-fill carefully
- Submission format must match `data/sample_submission.csv` exactly: columns `UniqueID`, `next_3m_txn_count`
- `ReversalTypeDescription` is actually a processing method field, NOT a reversal indicator — do not use it for reversal detection
- **October 2015 transaction type reclassification** — Debit Orders spike 60%, Other/Unclassified drops 50%. A data artifact; total counts unaffected. Correct per-type features or use totals only
- **Statement balance ±R1,000,000 caps** — 2.8% of observations are censored. Replace with NaN + `balance_is_capped` flag
- **December 2012 is a partial month** — only 31K transactions vs ~500K in normal months. Exclude or flag
- Day-of-week features are useless for monthly aggregation — volume is uniform (dominated by automated batch processing)
- Year-ago seasonal features are noisy (YoY uplift correlation 0.044) — `txn_count_lag12` is a weak predictor
- Do NOT drop dormant customers — they appear in the test set

## Modeling Strategy (from info/RESEARCH.md)

- **Primary approach**: Temporal Fusion Transformer (TFT) via PyTorch Forecasting, ensembled with LightGBM-Tweedie
- **Problem formulation**: Formulation D (rolling 3-month aggregate as single-step target) as primary; Formulation A (monthly 3-step, then sum) as ensemble partner
- **Target transform**: `log1p` + RMSE loss = exact RMSLE surrogate. Do NOT apply Jensen's exp(σ²/2) correction
- **Validation**: Time-based rolling-origin CV with proxy holdout Nov 2014–Jan 2015
- **Post-processing**: clip at 0, leave as float, multiplicative calibration constant on OOF

## Submission Format

CSV with columns `UniqueID` and `next_3m_txn_count`. Must cover all 3,584 test customers. No NaN or negative values allowed.
