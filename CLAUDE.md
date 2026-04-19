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
- `info/` — reference docs: competition description (`INFO.md`), data dictionary (`DATA.md`), demographics EDA summary (`DEMOGRAPHICS_EDA.md`), financials EDA summary (`FINANCIALS_EDA.md`), transactions EDA summary (`TRANSACTIONS_EDA.md`), target imputation strategy (`TARGET_IMPUTATION.md`), post-EDA research & strategy pivot (`POST_EDA_RESEARCH.md`), LightGBM playbook (`ADDITIONAL_LGBM_METHODOLOGY.md`), `LGBM_METHODOLOGY.md` (duplicate of TARGET_IMPUTATION — needs replacement), original TFT research (`RESEARCH.md`, `RESEARCH.pdf`)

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

## Post-EDA Research Key Findings (from info/POST_EDA_RESEARCH.md)

**Core insight: recency dominates seasonality. LightGBM is the primary model, TFT is the diversity partner.**

- **Competition evidence**: TFT has never placed top 5 in M5, Favorita, or Rossmann — LightGBM dominated all three. At 35 months × 11,944 customers, Nedbank is firmly in the small-data regime where GBDT wins
- **Nedbank's diagnostic signature** (0.044 YoY correlation, 0.317 lag-1 AR, 0.94+ cross-sectional correlation) matches Rossmann/Favorita exactly — recency-weighted global tree models are the winning pattern
- **Panel construction**: Dense customer × month grid keyed on `(customer_id, time_idx)` where `time_idx` is global integer (Dec 2012=0, Oct 2015=34). ~418K rows × ~40 cols fits under 60 MB. Use unbalanced panel anchored to each customer's first transaction, not fully padded grid
- **Financials padding**: Do NOT drop pre-Dec 2013 months. Add `fin_observed` (per-row) and `fin_started` (cumulative) indicators; fill pre-start with 0. Forward-fill within customer with per-variable gap limits (balances: 6mo, flows: 2mo, ratios: 3mo). Always add `*_was_missing` indicators before filling
- **October 2015 NIR fix**: Forward-fill from September + `oct2015_anomaly_fix` flag column. Do not drop the month (breaks time_idx) or fill to NaN (risks target leakage)
- **Feature engineering**: Lags `{1,2,3,6,12}` (skip 24 — too few usable rows). Rolling mean/std over `{3,6,12}` with `min_periods=1` + single EWMA (α=0.9). Explicit 6-month ridge-regression slope as trend feature. Log-modulus transform `sign(x)·log1p(|x|)` for all monetary features in pandas, NOT via PyTorch Forecasting built-in (which is buggy for negatives)
- **Transaction type features**: Top-3 by volume as individual counts + `count_other` + `pct_transfers_payments` + Shannon entropy. Avoids 13 sparse columns
- **Known-future covariates**: month-of-year categorical + Fourier sin/cos (k=1,2, period=12) + `n_public_holidays_in_month` + `has_black_friday` + `n_business_days` + `days_in_month`
- **Preprocessing order**: Leakage-safe = statistics touching target must be fit inside per-fold loop using train-window rows only. Lag/rolling computations are safe (retrospective), but scaling, aggregation, and imputation of those features must use train-only stats
- **Rank-Gauss** (`QuantileTransformer(output_distribution="normal")`) on monetary features, fit on train months only — standard for heavy-tailed financial data with neural nets
- **Target encoding** for `ResidentialCityName` (550 categories): 5-fold GroupKFold on `customer_id`, `min_samples_leaf=20, smoothing=10`. 226 test-only cities map to global target mean
- **Rolling-origin validation**: 3–4 folds at cutoffs M23/M26/M29/M32 (3-month horizons). Average RMSLE across folds; refit on all 35 months for submission
- **Ensemble**: Blend TFT + LightGBM via harmonic mean on log-scale + Jacobusse's single-scalar empirical calibration on last fold
- **PyTorch Forecasting bugs to avoid**: (1) `GroupNormalizer` log1p inverse uses `exp()` not `expm1()` — pass explicit transform dict; (2) length-1 series produce NaN; (3) `NegBinomialLoss` requires `center=False`; (4) unseen categoricals crash — use `NaNLabelEncoder(add_nan=True)` for 226 test-only cities; (5) constructing inference dataset directly refits normalizer (leakage) — use `from_dataset(training, full_df, predict=True)`
- See `info/POST_EDA_RESEARCH.md` for full details on panel construction, PyTorch Forecasting pitfalls, and competition-winner evidence

## LightGBM Playbook (from info/ADDITIONAL_LGBM_METHODOLOGY.md)

**End-to-end LightGBM pipeline from 18M raw transactions to submission, targeting RMSLE 0.33–0.38.**

### Panel & Target
- **Formulation D**: Monthly panel, one row per `(customer_id, anchor_month)`, target = sum of txn counts in `anchor+1..+3`. ~330K training rows. Single-row formulation as ensemble partner (~5–10% blend weight)
- Drop Dec 2012 partial month from panel. Inactive months fill with 0 (observed zero, not NaN)
- Rolling target via look-ahead sum; **`.shift(1)` before `.rolling`** for leak-safe lags
- Age recomputed per anchor: `(anchor_ym − BirthDate).years`, never static "age today"

### Loss & Target Transform
- **`objective='regression'` on `log1p(y)`** — mathematically equivalent to RMSLE optimization. Invert with `expm1`. `metric='rmse'` in log space = RMSLE on raw scale
- Do NOT apply Jensen's `exp(σ²/2)` correction (converts to arithmetic mean, wrong for RMSLE)
- Poisson is wrong (Fano factor 159.7 = massive overdispersion). **Tweedie(p=1.2) as diversity partner** with post-hoc scalar calibration k* ∈ [0.85, 0.95]

### Feature Engineering (~80–100 columns after pruning from ~115)
- **Transaction block**: `sign(x)·log1p(|x|)` transform before aggregation. Aggregates: txn_count, debit/credit counts, `log((debit+1)/(credit+1))`, slog sum/abs_sum/mean/std
- **Type features**: Top-3 + "Other" (8 features), `manual_share` from ProcessingMethod. `reclass_applied` flag for Oct 2015
- **Lags**: `{1,2,3,6,12}` on txn_count, debit_count, slog_sum. Rolling mean/std windows `{3,6,12}`. `yoy_uplift` included but expected to be low-importance
- **Recency**: `days_since_last_txn`, `n_active_days_last_30/90/180` — consistently top-10 importance
- **Pooled seasonal index**: `pop_seasonal[month] = mean(txn_count|month) / global_mean` from training data only
- **Demographics**: LightGBM native categoricals for cardinality ≤50. IncomeCategory integer-encoded (ordered). "Not Disclosed/Unknown" kept as explicit category (non-disclosure is predictive). ResidentialCityName → province (~11 levels) + `IsMetro` + OOF target-encoded province
- **Financials**: Product-presence flags, per-product NII/NIR (mean of dual snapshots), forward-fill with availability flag, MoM and 3-month deltas, `sign·log1p` transform. Drop `NIR_investments` (no signal)
- **Calendar**: Integer `month_of_year` as categorical, `days_in_month`, `n_business_days`, `n_public_holidays`, `has_black_friday`, `days_to_next_SA_holiday`, `school_holiday_days`, `days_to_payday`

### Validation
- **Nov 2014–Jan 2015 calendar-aligned proxy holdout** + 3 rolling-origin folds (cutoffs T-3/T-2/T-1)
- All lag, rolling, target-encoding, and scaler stats recomputed per fold using pre-cutoff data only
- Purge overlapping target windows: training and validation must have disjoint `[t+1, t+3]` intervals (≥3-month gap)
- CV-vs-LB gap ≤ 0.02 RMSLE is healthy; ≥ 0.05 indicates leakage. Run adversarial validation as leak detection

### Hyperparameters
- **Panel (~300K rows)**: `lr=0.05`, `num_leaves=127`, `min_data_in_leaf=200`, `feature_fraction=0.8`, `bagging_fraction=0.85`, `bagging_freq=1`, `lambda_l2=1.0`, `cat_smooth=10`, `max_cat_to_onehot=4`, `n_estimators=20000` + `early_stopping(100)`
- **Single-row (~12K rows)**: `num_leaves=31`, `max_depth=6`, `min_data_in_leaf=100`, `feature_fraction=0.7`, `lambda_l1=0.1`, `cat_smooth=20`
- Optuna HPO: 60–100 trials. Key params in order: `learning_rate`, `num_leaves`, `min_data_in_leaf`, `feature_fraction`, `lambda_l2`, `cat_smooth`
- Use `gain` importance (not `split`); prune bottom 20–40% of features after first pass

### Ensembling (3 layers)
1. **Seed ensemble**: 5–10 seeds per objective, average in log space (geometric mean)
2. **Objective diversity**: L2-on-log1p (~60%), Tweedie(p=1.2) (~25%), MAE-on-log1p (~15%). MAE adds most orthogonal signal (OOF corr with L2: 0.90–0.94)
3. **Cross-family**: Add CatBoost + XGBoost, blend with SLSQP on OOF log-space RMSLE
- **Post-processing**: clip ≥ 0, log-shift calibration `β* = mean(log1p(y_oof) − log1p(ŷ_oof))`, do not round

### Score Expectations
- Sanity-check model (lag features + log1p + L2) must beat naive 0.4826
- Single tuned LightGBM: ~0.36–0.39. 3–5 model ensemble: ~0.33–0.36
- Typical improvement chain: defaults → −3–6% (log1p+categorical) → −2–5% (Optuna) → −2–4% (seed ensemble) → −1–3% (diversity) → −0.5–2% (CatBoost) → −0.1–0.5% (calibration)

### Anti-Pattern Checklist
- No post-cutoff features in any training row
- OOF target encoding only (5-fold GroupKFold, α≈20 smoothing, encode on historical txn_count not forecast target)
- Per-anchor age and features (no static "mean_txn_all_history")
- Missingness flags for all high-signal missingness
- Keep dormant customers, never use StatementBalance at forecast month, treat ±R1M caps as NaN + flag
- `ReversalTypeDescription` is processing method, not reversal indicator
- See `info/ADDITIONAL_LGBM_METHODOLOGY.md` for full details, code recipes, and competition evidence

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

## Modeling Strategy (pivoted — see info/POST_EDA_RESEARCH.md)

- **Primary approach**: LightGBM with rich engineered features — the small-data regime (35 months × 11,944 customers) and recency-dominated signal strongly favor GBDT over neural sequence models
- **Secondary/ensemble partner**: TFT via PyTorch Forecasting for diversity and interpretability (VSN weights). Blend via harmonic mean on log-scale
- **Problem formulation**: Formulation D (rolling 3-month aggregate as single-step target) as primary; Formulation A (monthly 3-step, then sum) as ensemble partner
- **Target transform**: `log1p` + MSE loss = exact RMSLE surrogate. For LightGBM: `objective='regression_l2'` on `log1p(target)`. Do NOT apply Jensen's exp(σ²/2) correction
- **Validation**: Rolling-origin CV with 3–4 folds at cutoffs M23/M26/M29/M32 (3-month horizons). Refit on all 35 months for final submission
- **Baseline to beat**: Last-3m naive RMSLE = 0.4826. Target range: 0.35–0.45 with ensemble
- **Post-processing**: clip at 0, leave as float, multiplicative Jacobusse-style calibration scalar tuned on last CV fold
- **Global model**: One model across all customers (cross-sectional correlation 0.94+ means pooled signal dominates). Consider segment-level models by IncomeCategory/ClientType for ensemble diversity

## Submission Format

CSV with columns `UniqueID` and `next_3m_txn_count`. Must cover all 3,584 test customers. No NaN or negative values allowed.
