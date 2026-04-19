# Transactions EDA Findings — Nedbank Transaction Volume Forecasting

**Date:** 2026-04-19
**Dataset:** `transactions_features.parquet` (18,017,073 rows × 9 columns)
**Purpose:** Foundation dataset for the TFT pipeline — the target is derived from this table, the monthly panel is built from it, and the formulation-deciding numbers come from it.
**Downstream consumer:** Monthly panel construction, feature engineering, loss function selection, and formulation choice.

---

## Coverage and Integrity

**Perfect coverage: every customer in both train and test has transaction data.**

| Metric | Value |
|---|---|
| Total rows | 18,017,073 |
| Unique customers | 11,944 (100% of train+test) |
| Train customers with transactions | 8,360 / 8,360 (100%) |
| Test customers with transactions | 3,584 / 3,584 (100%) |
| Orphan transaction IDs | 0 |
| Date range | Dec 25, 2012 – Oct 31, 2015 |
| Distinct dates | 1,041 |
| Distinct months | 35 |

Unlike the financial features (567 missing customers), every customer has at least one transaction. No `has_transactions` flag is needed.

### Multi-account customers

| Accounts | Customers | Share |
|---|---|---|
| 1 | 10,225 | 85.6% |
| 2 | 1,501 | 12.6% |
| 3 | 177 | 1.5% |
| 4 | 25 | 0.2% |
| 5 | 12 | 0.1% |
| 6 | 4 | 0.03% |

14.4% of customers have multiple accounts. Since TFT's `group_id` is customer, aggregate across accounts. As planned, `n_accounts` (or per-product account counts) becomes a static real feature.

### Duplicates

366 exact duplicate rows exist — remove them. 75,372 near-duplicates (same customer + date + amount + type, 0.4%) are likely legitimate: same-day same-amount transactions occur regularly in banking (e.g., two R16 card fees in one day). Do not deduplicate these.

---

## Critical Finding: ReversalTypeDescription Is Misnamed

**This field is NOT a reversal indicator. It is a transaction processing method. 100% of rows are non-null.**

| Value | Count | Share |
|---|---|---|
| Manual | 12,087,727 | 67.1% |
| Sytem | 5,897,329 | 32.7% |
| Not Applicable | 32,017 | 0.2% |

Every single transaction carries one of these three labels. "Sytem" is a typo for "System." The field name is misleading — it describes *how* the transaction was processed (manually initiated vs system/batch-processed), not whether it was reversed.

**Implications:**

- The field should be renamed to `ProcessingMethod` for clarity.
- It is a useful 3-level categorical feature: Manual transactions are human-initiated (transfers, payments, teller operations), System transactions are automated (debit orders, interest, fees, batch processes), "Not Applicable" is a small catch-all.
- The original plan to "compute `reversal_pair_count` and subtract from organic counts" is **not possible** using this field. To detect actual reversal pairs, you would need to match same-day opposite-sign transactions of equal absolute amount for the same customer — the 2.8% net-to-zero rate from the groupby analysis gives a rough upper bound on true reversals, but this is coincidental netting, not flagged reversals.
- **For the monthly count target:** since we cannot reliably identify reversals, the raw transaction count is the target. This is consistent with the competition's `next_3m_txn_count` being the raw count.

---

## Transaction Amount — Sign Convention and Distribution

### Sign convention (SA banking perspective)

| Sign | Meaning | Example types | Count | Share |
|---|---|---|---|---|
| Negative | Outflow from customer | Transfers & Payments, Charges & Fees, Withdrawals, Debit Orders | 14,641,874 | 81.3% |
| Positive | Inflow to customer | Deposits, Interest, Teller deposits, Unpaid returns | 2,623,813 | 14.6% |
| Zero | Status/maintenance entries | Account Maintenance, some Debit entries | 751,386 | 4.2% |

The `IsDebitCredit` labels follow SA banking convention: **Credit = outflow (negative amount), Debit = inflow (positive amount).** This is the opposite of the intuitive US/consumer convention. For feature engineering, use the sign of `TransactionAmount` directly — it is unambiguous.

The crosstab confirms near-perfect alignment between sign and label (only 74 mismatches out of 18M rows). The `IsDebitCredit` field is therefore redundant with the amount sign for directional features, but still useful as a categorical feature that may carry processing-channel information.

### Amount distribution

Heavily left-skewed (most transactions are outflows):

| Percentile | Amount (ZAR) |
|---|---|
| 1st | −80,851 |
| 5th | −14,063 |
| 25th | −1,345 |
| 50th (median) | −286 |
| 75th | −16 |
| 95th | +9,757 |
| 99th | +106,490 |

Mean −297, std 58,305. The ±R1,000,000 min/max are clearly caps applied during data export, not real transaction amounts.

### Amount by transaction type

| Type | Median | Mean | Interpretation |
|---|---|---|---|
| Debit Orders & Standing Orders | −4,403 | −14,262 | Large recurring outflows (rent, insurance, loan repayments) |
| Withdrawals | −1,355 | −1,715 | ATM/cash withdrawals |
| Card Transactions | −983 | −966 | POS card purchases |
| Other / Unclassified | −888 | −3,415 | Mixed |
| Transfers & Payments | −409 | −458 | Day-to-day transfers (dominant by volume) |
| Charges & Fees | −7 | −76 | Small bank charges |
| Teller & Branch Transactions | +2,304 | +3,116 | Cash/cheque deposits at branches |
| Unpaid / Returned Items | +1,425 | +10,029 | Bounced items returned to account |
| Deposits | +98 | +1,844 | Electronic deposits |
| Interest & Investments | +35 | +21,539 | Interest earned, investment returns |
| Reversals & Adjustments | +140 | +6,883 | Correction entries |
| Account Maintenance | +0.42 | +3,064 | Administrative adjustments |
| Foreign Exchange | −5 | −29,863 | Forex — extreme mean from large outliers |

**Transformation:** `sign(x) · log1p(|x|)` for all amount-derived features, followed by robust scaling. The ±1M caps should be winsorized to the 99.5th/0.5th percentile before transformation.

---

## Statement Balance

### Censoring at ±R1,000,000

| Value | Rows | Share |
|---|---|---|
| Exactly +1,000,000 | 495,945 | 2.75% |
| Exactly −1,000,000 | 7,575 | 0.04% |

These are **hard caps applied during data export.** Approximately 2.8% of all statement balance observations are censored. The true balance for these customers is unknown but exceeds R1M.

**Modeling decision:** Replace ±1,000,000 with NaN, add a `balance_is_capped` binary, and use the uncapped observations for scaling. When computing end-of-month balance features, the cap indicator becomes a useful feature in itself — customers who hit the balance cap are likely high-net-worth and will have distinct transaction profiles.

### Distribution (excluding caps)

Mean R103K, median R32K, 13.9% negative (overdraft), 67 nulls (negligible). Per-customer EoM balance volatility (std across months): median R50K, mean R91K. High volatility indicates active account usage.

---

## Temporal Structure

### 35 months: Dec 2012 – Oct 2015

December 2012 is a **partial month** — only 31,718 transactions vs ~500K in January 2013, and 7,639 customers vs ~10,000+ thereafter. This first month should be treated carefully: either exclude it from encoder windows or add a `is_partial_month` flag. The monthly count for Dec 2012 is artificially low and will mislead the model if treated as a normal month.

### Day-of-week: nearly uniform

| Day | Transactions |
|---|---|
| Mon | 2,454,504 |
| Tue | 2,557,197 |
| Wed | 2,635,955 |
| Thu | 2,607,509 |
| Fri | 2,599,092 |
| Sat | 2,606,378 |
| Sun | 2,556,438 |

No meaningful weekend effect. This is surprising — it suggests that most transactions in this dataset are automated batch processes (debit orders, fees, system charges) that run regardless of day. The dominance of "System Defined" batch type (89.6%) and "Transfers & Payments" transaction type (77.1%) confirms this. The per-month `n_weekdays` / `n_weekends` features we planned as known-future covariates will carry little signal. Consider replacing them with simpler calendar features (days in month, number of business days).

### Day-of-month: strong U-shape

Transaction counts are highest on days 1 (732K) and 25–28 (750K–763K), with a trough mid-month (days 10–17, ~430K–450K). This reflects SA payroll cycles (25th is a common salary date) and month-start debit order processing. The pattern matters for weekly-level features if we compute sub-monthly aggregates, but collapses away when we aggregate to monthly counts.

### Monthly volume trend

Transaction volume grows steadily: ~465K/month in early 2013 → ~565K/month in mid-2015, driven by the customer base expanding from ~10,000 to ~11,700. Per-customer volume is relatively stable, meaning the growth is from new customers, not existing customers transacting more. This is important for normalization — `GroupNormalizer` per customer handles it naturally.

---

## Customer History Length

### Most customers have nearly full history

| Metric | Value |
|---|---|
| Mean history | 30.8 months |
| Median history | 34.0 months |
| 75th percentile | 34.1 months |
| Customers with ≥30 months | ~75% |
| Customers with full 35 months | ~50% (median is 34–35) |

7,639 customers (64%) have their first transaction in December 2012 (the first month), meaning they were already active when data collection began. Another 2,436 (20.4%) appear in January 2013. By the end of 2013, 84.4% of all customers are present.

### Short-history and dormancy

| Segment | Count | Share |
|---|---|---|
| < 3 active months (cannot form 3m target) | 213 | 1.8% |
| < 6 active months | 494 | 4.1% |
| < 12 active months | 887 | 7.4% |
| Last active before Jul 2015 (dormant) | 30 | 0.3% |
| Last active before Apr 2015 | 25 | 0.2% |
| First active Jul 2015+ (recent onboard) | 379 | 3.2% |

**Dormancy is negligible** — 98.5% of customers have their last transaction in October 2015 (the final month). Only 30 customers stopped transacting more than 3 months before the prediction window. This is excellent: the model doesn't need a churn-gating mechanism.

**Short history is manageable** — 4.1% of customers have <6 active months. These are primarily recent onboarders (379 customers first appeared Jul 2015+). Set `min_encoder_length=2` to include them. The 213 customers with <3 active months deserve special attention — they can participate in training but have very limited history for the model to learn from. Add `n_active_months` as a static real feature.

### Inter-transaction gaps

From a 5,000-customer sample: median gap between consecutive transactions is 1.0 days (mean 2.7 days). 98.2% of customers have a maximum gap under 90 days. Only 0.4% have a mean gap exceeding 30 days. This confirms that most customers are **continuously active** — the monthly panel will have very few structural zeros from genuine inactivity.

---

## The Four Formulation-Deciding Numbers

### Number 1: Zero-inflation rate at the monthly cell level = 10.48%

Of 418,040 customer×month cells, 43,792 (10.48%) have zero transactions. This is **below the 15% threshold** where log1p+MSE becomes problematic. Tweedie/hurdle models are not needed on zero-inflation grounds alone.

However, the zero rate varies dramatically over time: 36.0% in Dec 2012 (partial month), ~15% in early 2013, declining steadily to 1.5% by Oct 2015. This is driven by the expanding customer base — new customers have zeros in months before they onboarded, not because they were dormant. When the panel is filtered to each customer's active window, the effective zero rate is much lower than 10.48%.

**The target itself has zero zeros** — min `next_3m_txn_count` = 1. Zero-inflation is not a concern for the loss function. `log1p + MSE` is clean.

### Number 2: Seasonal uplift heterogeneity — mostly flat, individually noisy

| Metric | Window 1 (Nov13–Jan14 vs Aug–Oct13) | Window 2 (Nov14–Jan15 vs Aug–Oct14) |
|---|---|---|
| Customers with data | 10,463 | 11,011 |
| Mean uplift | 1.198 | 1.207 |
| Median uplift | 1.008 | 1.006 |
| Std | 3.678 | 2.211 |
| Dips (<0.8) | 14.8% | 14.9% |
| Flat (0.8–1.2) | 63.6% | 62.2% |
| Spikes (>1.2) | 21.6% | 22.9% |

**The median customer sees essentially no seasonal change** (uplift ≈ 1.0). About 63% of customers are flat, 22% spike, and 15% dip during the holiday window. The mean uplift (~1.2) is dragged up by extreme outliers (max 289×).

**Year-over-year uplift correlation: 0.044.** This is the most consequential number in this section. It means that a customer who spiked in Nov 2013–Jan 2014 is **no more likely to spike in Nov 2014–Jan 2015** than a random customer. Individual seasonal patterns are pure noise — not stable, not learnable. The aggregate seasonal pattern exists (December is reliably down 26%), but which specific customers deviate from it is unpredictable year-to-year.

**Implication for formulation A:** The decoder's per-month known-future covariates (holiday flags, month-of-year) can learn the aggregate seasonal shape (December down, November flat, January slightly down), but they **cannot** learn customer-specific seasonal patterns because those patterns don't repeat. This substantially weakens the argument for A's multi-step decoder over D's direct approach.

### Number 3: Adjacent-month lag-1 autocorrelation = 0.317 (mean)

The mean within-customer lag-1 autocorrelation is 0.317, comfortably below the 0.4 threshold. The sum-vs-step misalignment for formulation A is **moderate but manageable.**

However, the cross-sectional correlations between specific month pairs tell a complementary story:

| Month pair | Cross-sectional correlation |
|---|---|
| Nov 2014 – Dec 2014 | 0.944 |
| Dec 2014 – Jan 2015 | 0.946 |
| Nov 2013 – Dec 2013 | 0.946 |
| Dec 2013 – Jan 2014 | 0.943 |

These 0.94+ correlations mean that customers who transact a lot in November also transact a lot in December and January. This is not temporal autocorrelation — it is cross-sectional persistence of activity level. A customer's general activity level is the dominant predictor, and it is highly stable across the three target months.

For formulation A: if the TFT systematically under- or over-predicts a customer's level (which is the primary source of error), that error will propagate across all three decoder steps with ~0.94 correlation. This inflates the sum-level RMSLE relative to per-step loss. The `c*` calibration scalar will absorb the bulk of this bias, but it is a structural disadvantage vs formulation D.

### Number 4: Short-history prevalence = 4.1% with <6 active months

Manageable. 95.9% of customers have ≥6 active months, providing adequate history for the encoder. The 213 customers with <3 active months (1.8%) are the only concern — they cannot provide even a single 3-month rolling label for formulation D training. They will rely entirely on static features and the few encoder steps they have. Set `min_encoder_length=2` and `add_encoder_length=True` so the model knows how much history it has for each customer.

### Summary of formulation implications

| Number | Value | Threshold | Implication |
|---|---|---|---|
| Zero-inflation | 10.48% (target: 0%) | <15% | log1p+MSE is clean; no Tweedie needed |
| Seasonal uplift YoY corr | 0.044 | — | Individual seasonality is noise → A's decoder can only learn aggregate seasonal shape |
| Lag-1 autocorrelation | 0.317 | <0.4 | Sum-vs-step gap is moderate |
| Short history | 4.1% <6mo | — | min_encoder_length=2 handles it |

The YoY correlation of 0.044 is the most consequential new information. It narrows the gap between A and D: A's theoretical advantage (per-month decoder covariates learning customer-specific seasonality) largely evaporates. A's remaining advantage is learning the aggregate seasonal shape — December being 26% lower — which D must capture through window-level static features.

---

## Seasonality Analysis — The December Dip

### The target window is a DOWNTURN, not an uplift

| Calendar month | Mean txn count | vs annual average |
|---|---|---|
| 11 (November) | 44.44 | +3.0% |
| **12 (December)** | **32.05** | **−25.7%** |
| 1 (January) | 42.41 | −1.7% |
| Annual average | 43.14 | — |
| **Nov–Jan average** | **39.63** | **−8.1%** |

December is dramatically lower than every other month — roughly one-quarter fewer transactions. This is driven by SA bank holidays (Christmas, Day of Goodwill, New Year) reducing processing days, and the 42–49 day gap between December payday (~13th) and January payday. November is slightly above average (Black Friday effect on count is marginal). January returns to near-normal.

**This reverses the modeling intuition.** The target window does not require predicting a holiday "spike" — it requires predicting a holiday "dip," concentrated almost entirely in December. A simple "multiply last 3 months by 0.92" gets most of the seasonal adjustment right.

### Oct vs Nov comparison (no count spike)

| Year | Oct txns | Nov txns | Oct customers | Nov customers |
|---|---|---|---|---|
| 2013 | 539,533 | 520,556 | 10,391 | 10,389 |
| 2014 | 544,532 | 540,931 | 10,915 | 11,023 |

November actually has fewer transactions than October despite slightly more customers. Black Friday does not show up as a transaction count increase — any additional retail POS transactions are offset by fewer automated/batch transactions. This is consistent with the "System Defined" batch type dominating 89.6% of all transactions: the automated processing calendar drives count, not consumer spending.

---

## Transaction Type Analysis

### Volume ranking

| Type | Share | Key signal |
|---|---|---|
| Transfers & Payments | 77.1% | Dominant — drives the monthly count |
| Charges & Fees | 13.0% | Automated; scales with account activity |
| Interest & Investments | 2.6% | Monthly/quarterly automated |
| Other / Unclassified | 2.5% | Catch-all |
| Debit Orders & Standing Orders | 2.0% | Recurring; count is predictable |
| Withdrawals | 1.7% | ATM/cash; discretionary |
| Foreign Exchange | 0.4% | Sparse; high-value |
| Teller & Branch Transactions | 0.2% | In-branch; declining trend |
| Card Transactions | 0.2% | POS; surprisingly small share |
| Unpaid / Returned Items | 0.2% | Bounced items; risk signal |
| Reversals & Adjustments | 0.1% | Corrections |
| Deposits | 0.06% | Electronic deposits |
| Account Maintenance | 0.01% | Administrative |

Transfers & Payments alone account for 77% of all transactions. This means the monthly count is overwhelmingly determined by transfer/payment activity. The per-type counts (13 columns) will be sparse for the minority types — for most customers in most months, 8–10 of the 13 types will be zero.

**Feature engineering decision:** Rather than 13 individual type columns (most near-zero), consider:
- Top-3 types as individual counts: `n_transfers`, `n_charges_fees`, `n_interest`
- Remaining 10 types summed into `n_other_types`
- Transaction type entropy (Shannon entropy across the 13 types per month)
- Alternatively: keep all 13 and let VSN select; they're cheap at monthly grain

### October 2015 anomaly: Debit Orders spike

October 2015 shows 17,544 Debit Orders vs ~11,000 in prior months (60% increase). Simultaneously, "Other / Unclassified" drops from ~13,000–14,000 to 7,035 (50% decrease). This looks like a **reclassification** — transactions previously categorized as "Other / Unclassified" were moved to "Debit Orders" in October 2015. The total volume is consistent (the sum is approximately stable). This is a data processing artifact, not a real behavioral change.

**Impact:** If per-type counts are used as features, the October 2015 reclassification will create a spurious signal in the last encoder step. The total monthly count is unaffected. This argues for using total count as the primary feature and per-type counts as secondary, or for detecting and correcting the reclassification before feature engineering.

---

## Batch Type Analysis

| Type | Share |
|---|---|
| System Defined | 89.6% |
| Other Charges | 3.6% |
| Not Disclosed / Unknown | 3.2% (sentinel) |
| Digital Banking Fees | 2.0% |
| Transaction Service Fees | 1.3% |
| Credit/Debit Service | 0.4% |
| Unallocated | 0.04% |
| Other / Unclassified | <0.001% |

"System Defined" at 89.6% dominates. The remaining 7 types collectively cover only 10.4% of transactions. "Not Disclosed / Unknown" (3.2%) is a sentinel value. No near-duplicate labels detected (unlike the demographics' F2F/FACE-TO-FACE issue).

**Feature engineering decision:** The 89.6% concentration in one level limits this field's discriminative power. Collapse to a binary `is_system_defined` or a 3-level feature (System Defined / fee-related / other). Alternatively, compute the monthly share of System Defined transactions per customer — a customer whose non-system share increases may be becoming more engaged.

---

## Target Variable

### Distribution

| Stat | Value |
|---|---|
| Count | 8,360 (train only) |
| Mean | 144.97 |
| Median | 102 |
| Std | 152.16 |
| Min | 1 |
| Max | 1,794 |
| Zeros | 0 (0.00%) |
| Fano factor | 159.70 |
| log1p mean | 4.386 |
| log1p std | 1.252 |

**No zeros in the target.** The minimum is 1, meaning every train customer transacted at least once in the Nov 2015–Jan 2016 window. This eliminates zero-inflation as a concern for the loss function. The Fano factor (159.7) indicates extreme overdispersion relative to Poisson, but after log1p transformation the distribution is well-behaved (mean 4.39, std 1.25 — a reasonable bell curve in log space).

### Proxy validation: recent history is an excellent predictor

| Window | Mean | Median | Correlation with target |
|---|---|---|---|
| Aug–Oct 2015 (last 3m) | 141.86 | 99 | **0.9436** |
| Nov 2015–Jan 2016 (target) | 144.97 | 102 | 1.0 |

The 0.94 correlation between last-3-months and target confirms that recent transaction count is the single strongest predictor. The slight increase from 142 → 145 contradicts the aggregate seasonal dip pattern — the growing customer base or behavioral trend may offset the December dip at the population level.

### Baseline RMSLE scores

| Baseline | RMSLE | Notes |
|---|---|---|
| Customer mean × 3 | 0.7497 | Weak — penalized by variance over time |
| **Last 3 months naive** | **0.4826** | **Strong — the score to beat** |
| Year-ago same window (Nov14–Jan15) | 0.5493 | Worse than last-3m despite matching seasonality |

**The year-ago baseline is worse than last-3-months.** This is the most actionable baseline finding. It means **recency dominates seasonality** for this task. A model that accurately predicts "what the customer did recently, with a slight seasonal adjustment" will outperform a model that tries to learn customer-specific seasonal patterns.

This is consistent with the 0.044 year-over-year uplift correlation: individual seasonal patterns don't repeat, so the year-ago window adds noise rather than signal. It also explains why formulation A's per-month decoder (which can theoretically learn seasonal patterns) has limited advantage over formulation D (which relies on recent levels).

The TFT must beat **RMSLE 0.4826** (last-3m naive) to justify its complexity. Based on analogous competitions, a good TFT should achieve 0.38–0.45, and an ensemble with LightGBM should reach 0.35–0.42.

---

## Recommended Feature Pipeline — Transaction Covariates for TFT

### Monthly aggregation (per customer × month)

**Target and volume features:**
- `txn_count` — total transactions (the primary signal)
- `txn_count_credit` — outflow transaction count
- `txn_count_debit` — inflow transaction count
- `log_debit_credit_ratio` — `log((debit_count + 1) / (credit_count + 1))`

**Amount features (all after `sign · log1p` transform):**
- `amount_sum` — net amount (signed sum)
- `amount_abs_sum` — total absolute transaction volume
- `amount_mean` — mean transaction size
- `amount_std` — transaction size variability

**Type features (primary):**
- `n_transfers` — Transfers & Payments count (77% of all)
- `n_charges_fees` — Charges & Fees count
- `n_debit_orders` — Debit Orders & Standing Orders count
- `n_other_types` — sum of remaining 10 types
- `txn_type_entropy` — Shannon entropy across 13 types

**Processing features:**
- `pct_system_defined` — share of System Defined batch type
- `n_manual` — count of Manual processing method
- `n_system` — count of System processing method

**Balance features:**
- `eom_balance` — last StatementBalance of the month (after `sign · log1p`)
- `balance_mom_delta` — month-over-month change in EoM balance
- `balance_is_capped` — binary: did any transaction in this month hit the ±1M cap?

**Activity features:**
- `n_active_days` — distinct transaction dates in the month
- `active_day_share` — `n_active_days / days_in_month`
- `days_since_last_txn` — gap from last transaction to month end

**Lag and rolling features:**
- `txn_count_lag1`, `lag2`, `lag3`, `lag6`, `lag12` — target lags
- `txn_count_roll_mean_3m`, `roll_mean_6m`, `roll_mean_12m` — rolling means
- `txn_count_roll_std_3m`, `roll_std_6m` — rolling standard deviations

### Static features (per customer)

- `n_accounts` — distinct AccountID count
- `n_active_months` — months with ≥1 transaction
- `history_months` — first-to-last transaction span in months
- `total_txn_count` — lifetime total transactions
- `mean_monthly_txn_count` — average monthly count
- `first_txn_month` — onboarding month (categorical or ordinal)

### Partial month handling

December 2012 should be flagged with `is_partial_month=1` or excluded from encoder windows. Its 36% zero rate and ~7× lower transaction volume will mislead the model if treated as a normal month.

---

## Warnings and Anti-Patterns

1. **Do not use `ReversalTypeDescription` as a reversal indicator.** It is a processing method field. All rows are non-null.

2. **October 2015 transaction type reclassification.** Debit Orders spiked 60% while Other/Unclassified dropped 50% — a reclassification, not behavioral change. If using per-type features, correct or smooth this. Total counts are unaffected.

3. **Statement balance ±1,000,000 caps.** 2.8% of observations are censored. Replace with NaN + `balance_is_capped` flag. Do not use capped values for mean/std computation.

4. **December 2012 partial month.** 7,639 customers but only 31,718 transactions (vs ~500K in Jan 2013). Exclude from rolling window computations or flag explicitly.

5. **Day-of-week features are useless for monthly aggregation.** Transaction volume is uniform across days of the week — the dataset is dominated by automated batch processing.

6. **The `n_weekdays` / `n_weekends` known-future covariates will carry minimal signal.** Consider replacing with `n_business_days` and `n_public_holidays` which capture the true source of monthly volume variation (SA bank holidays).

7. **Year-ago seasonal features are noisy.** The 0.044 YoY uplift correlation means `txn_count_lag12` is a weak predictor. Include it, but do not expect it to rank highly in the VSN.

---

## Open Questions for Joined EDA

1. **Do the 567 no-financials customers transact differently?** Compare their monthly count distribution to the full population.
2. **October 2015 financial anomaly cross-check:** Do transaction counts in October 2015 show any anomaly, or is the NIR collapse purely a financial-snapshot issue? → Transaction counts in Oct 2015 (578,504) are the highest of any month. The financial collapse is isolated.
3. **Proxy target vs actual decomposition:** The proxy (Aug–Oct 2015) has mean 142 vs actual 145 — a 2% increase despite the aggregate seasonal dip. Is this driven by new customers onboarding in Nov–Jan (who weren't in the Aug–Oct window) or by existing customers transacting more?
4. **Per-customer seasonal adjustment factor:** Given the 0.044 YoY correlation, is a *segment-level* seasonal adjustment (e.g., by IncomeCategory or OccupationCategory) more stable than individual-level? Test by computing YoY uplift correlation within segments.
5. **Reversal pair rate:** Use same-day opposite-sign matching to estimate true reversal rates. If >5%, consider a `net_txn_count` feature alongside raw count.
