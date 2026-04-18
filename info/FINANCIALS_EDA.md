# Financial Features EDA Findings — Nedbank Transaction Volume Forecasting

**Date:** 2026-04-19
**Dataset:** `financials_features.parquet` (372,245 rows × 6 columns)
**Purpose:** Determine how NII/NIR enter the TFT as time-varying observed covariates, and identify data quality issues before panel construction.
**Downstream consumer:** Feature engineering, monthly panel construction, and `TimeSeriesDataSet` configuration.

---

## Coverage and Integrity

**567 customers (4.7%) have no financial data at all. Split is proportional and clean.**

| Metric | Value |
|---|---|
| Total customers (train+test) | 11,944 |
| Customers with financial data | 11,377 (95.3%) |
| Customers without financial data | 567 (4.7%) |
| Train customers missing | 403 / 8,360 (4.8%) |
| Test customers missing | 164 / 3,584 (4.6%) |
| Financial-only IDs (orphans) | 0 |
| Duplicate rows | See §Panel Regularity below |

The 4.8% vs 4.6% missing rates are nearly identical, confirming no coverage-driven domain shift between train and test. These 567 customers will need all financial features set to zero with a `has_financials=0` flag. They are likely customers with transaction accounts at Nedbank but no investment, mortgage, or detailed product-level tracking — possibly basic/entry-level accounts.

---

## Product Structure

### Distribution

| Product | Rows | % of rows | Unique customers | % of fin customers |
|---|---|---|---|---|
| Transactional | 227,896 | 61.2% | 11,260 | 99.0% |
| Investments | 93,347 | 25.1% | 4,113 | 36.1% |
| Mortgages | 51,002 | 13.7% | 3,250 | 28.6% |

Nearly every customer with financial data (99.0%) has a Transactional product. Investments and Mortgages are held by minorities.

### Product combinations per customer

| Combination | Customers | Share |
|---|---|---|
| Transactional only | 5,345 | 47.0% |
| Transactional + Investments | 2,707 | 23.8% |
| Transactional + Mortgages | 1,888 | 16.6% |
| All three | 1,320 | 11.6% |
| Investments only | 75 | 0.7% |
| Mortgages only | 31 | 0.3% |
| Investments + Mortgages (no Transactional) | 11 | 0.1% |

**Critical implication for feature engineering:** 47% of customers have only Transactional data. If we create per-product columns (NII_investments, NII_mortgages, etc.), those columns will be structurally zero for roughly half the panel — not missing, but genuinely zero because the customer has no such product. This is a different signal from "data not recorded" and must be distinguished with binary `has_investments` and `has_mortgages` flags.

The 117 customers (1.1%) with Investments or Mortgages but no Transactional product are unusual — they may be investment-only or mortgage-only relationships. They will still have transaction data in the transactions table.

**Modeling decision:** Keep both per-product and aggregated features:

- **Per-product columns (6 cols):** `nii_transactional`, `nii_investments`, `nii_mortgages`, `nir_transactional`, `nir_investments`, `nir_mortgages` — zero-filled when the customer lacks that product.
- **Aggregated columns (2 cols):** `nii_total`, `nir_total` — sum across products per customer×month.
- **Product flags (3 cols):** `has_transactional`, `has_investments`, `has_mortgages` — time-invariant binary indicators.
- Let the TFT's Variable Selection Network determine which representation is more useful.

---

## AccountID — Multi-Account Customers

| Product | AccountID null rate | Customers with >1 account | Max accounts |
|---|---|---|---|
| Transactional | 0.04% | 875 (7.8%) | 6 |
| Investments | 2.77% | 1,317 (33.1%) | 40 |
| Mortgages | 100% | Unknown (no AccountID) | Unknown |

Mortgages has 100% null AccountID as documented. The multi-account situation is significant: a third of Investment customers hold up to 40 separate investment accounts, and 7.8% of Transactional customers have multiple accounts (up to 6). Since TFT's `group_id` is `customer_id`, we must aggregate across accounts by summing NII/NIR per customer×product×month. This is semantically correct — the total interest income/revenue across all accounts is the economically relevant quantity for predicting transaction behaviour.

---

## Temporal Structure

### Date range and monthly grain

23 distinct months from Dec 2013 to Oct 2015. This aligns with the spec's "up to 23 months of monthly financial snapshots."

### Day-of-month distribution: bimodal dual-snapshot pattern

This is the most unexpected structural finding. Snapshot dates cluster into two bands:

| Day range | Rows per day | Interpretation |
|---|---|---|
| Days 1–8 | ~24,000 each | Early-month snapshot |
| Days 9–21 | 0–77 each (negligible) | Near-empty |
| Days 22–31 | 2,300–25,500 each | Late-month snapshot |

This is **not a single monthly snapshot** — it is a dual-snapshot structure, with one observation in the first week and another in the last ~10 days of each month. This explains why 33% of (customer, product, month) cells contain more than one row: many customers receive two snapshots per month.

The example duplicates confirm this pattern. A single Mortgages customer in Jan 2014 has snapshots on both Jan 1 (NII=9,687) and Jan 31 (NII=7,594), with different values at each date. A Transactional customer in Mar 2014 has snapshots on Mar 5 and Mar 29 with the same AccountID but different NII/NIR values.

**Aggregation decision for the monthly panel:** Sum or mean? The two snapshots within a month represent point-in-time measures at different dates, not cumulative flows. Taking the **mean** per customer×product×month is more appropriate than summing — it gives a more stable estimate of the month's NII/NIR level. Alternatively, take the **last snapshot** (max RunDate within each month) to align with an end-of-month convention. The choice is empirical, but **mean is safer** because some months may have only one snapshot, and using last-observation would be inconsistent between single- and dual-snapshot months.

### Monthly row count irregularity

Row counts vary substantially across months:

| Month | Rows | Notable |
|---|---|---|
| 2013-12 | 7,441 | First month — partial |
| 2014-10 | 12,966 | Oct dip |
| 2014-11 | 12,271 | Nov dip |
| 2015-08 | 20,145 | Peak |
| 2015-09 | 10,830 | Sharp drop |
| 2015-10 | 9,478 | Sharp drop — last month |

The October/November dips are consistent across 2014 and 2015, suggesting a business-process pattern (e.g., fewer snapshot runs during quarter-end processing). The 2015-09 and 2015-10 drops are more severe and coincide with the data quality anomaly described below.

---

## Data Quality Anomaly: October 2015 Transactional NIR Collapse

**This is a critical finding that directly affects the last encoder step.**

Transactional NIR median values across the final months:

| Month | Median NIR | Mean NIR | Customers |
|---|---|---|---|
| 2015-07 | 462.86 | 529.49 | 8,477 |
| 2015-08 | 455.56 | 497.02 | 8,357 |
| 2015-09 | 459.02 | 512.45 | 6,099 |
| **2015-10** | **0.00** | **45.20** | **5,459** |

The median drops from ~459 to exactly 0, and the mean drops from ~500 to 45. Simultaneously, the customer count drops by 35% (8,357 → 5,459). This is almost certainly a **data truncation or processing artifact** — the October 2015 snapshot appears incomplete, with many customers receiving no NIR value or having their NIR recorded as zero.

Mortgages October 2015 shows a parallel anomaly: NII median drops from 629.82 (Sep) to 81.03 (Oct), a 7× collapse. Customer count also drops (1,508 → 1,189).

Investments is less affected — NII and customer count are within normal ranges in Oct 2015.

**This is the last month before the prediction window.** If these corrupted values flow into the TFT's last encoder step, they will poison the model's representation of each customer's financial state at the point of prediction.

**Modeling decision — three options:**

1. **(Recommended) Forward-fill October 2015 from September 2015** for customers whose Oct values look anomalous (e.g., NIR drops to 0 after months of ~450). This preserves the true financial state entering the prediction window.
2. **Drop October 2015 entirely** from the financial features and let the last encoder step use September. Simpler but wastes a month of data for customers whose Oct values are legitimate.
3. **Use as-is and let the model learn.** Risky — the model may learn that "NIR drops to zero before the target window," which would be a spurious pattern that doesn't generalize.

A conservative approach: if a customer's Oct 2015 Transactional NIR is 0 but their Sep 2015 NIR was >100, forward-fill from September. Otherwise keep the Oct value.

---

## Internal Gaps — 93.2% of Series Have Missing Months

This is the second most important structural finding. Of 18,626 customer×product series, 17,356 (93.2%) have at least one internal gap where a month is missing between the first and last observed month. Gap sizes peak at 4–6 months.

| Gap size (months) | Series count |
|---|---|
| 1 | 1,366 |
| 2 | 1,292 |
| 3 | 1,387 |
| 4 | 2,346 |
| 5 | 3,882 |
| 6 | 3,736 |
| 7 | 2,199 |
| 8 | 860 |
| 9 | 179 |
| 10+ | 109 |

The 4–6 month gap peak is consistent with the row-count dips in October/November: if a customer only receives one snapshot per month and that snapshot is systematically missing during October–November of each year, a 2-month gap repeats twice over the 23-month span and compounds with other irregular coverage to produce the observed gap distribution.

**Implication for the monthly panel:** Financial features will be sparse. When building the customer×month panel, months without financial data should be filled — not dropped — using forward-fill (carry last known NII/NIR forward) with a `financial_data_available` binary per month. This preserves the panel regularity that TFT requires while letting the model distinguish "no new snapshot" from "zero interest income."

---

## NII and NIR Characteristics by Product

### Net Interest Income (NII)

NII is the interest income the bank earns from the customer relationship, measured from the bank's perspective.

| Product | Median | Mean | Interpretation |
|---|---|---|---|
| Investments | −65.62 | −413.56 | Bank pays interest on deposits → cost (negative NII) |
| Mortgages | +670.08 | +2,108.16 | Bank earns interest on loans → revenue (positive NII) |
| Transactional | −137.28 | −649.32 | Bank pays more interest than it earns on current accounts → cost |

NII is heavily right-skewed for all products: the mean/median ratio is 6× for Investments, 3× for Mortgages, and 5× for Transactional, driven by extreme outliers (max R418,378, min −R244,024).

### Net Interest Revenue (NIR)

NIR appears to represent fee-based revenue rather than pure interest:

| Product | Median | Mean | Interpretation |
|---|---|---|---|
| Investments | 0.00 | 0.07 | Near-zero — investments generate no fee revenue |
| Mortgages | 57.50 | 131.39 | Moderate — origination, admin, insurance fees |
| Transactional | 444.06 | 496.57 | High — monthly fees, card fees, transaction fees |

Investments NIR is effectively zero for the entire dataset. This column carries no signal for Investment products and can be dropped for that product (or left at zero — same effect).

### Correlation between NII and NIR

| Product | Correlation | Interpretation |
|---|---|---|
| Investments | 0.001 | Zero — completely independent (NIR is constant at 0) |
| Mortgages | 0.234 | Weak positive — higher loan balance → more interest AND more fees |
| Transactional | −0.088 | Weak negative — marginally independent signals |
| Overall | −0.054 | Near-zero |

**Implication:** NII and NIR carry largely independent information. Both should be retained as separate features.

### Extreme outliers

NII ranges from −R244,024 to R418,378. NIR ranges from −R11,486 to R329,709. The 1st and 99th percentiles are −R8,240 and R7,240 for NII. These are not data errors — large mortgage balances and corporate-scale investment accounts legitimately produce five- and six-figure monthly interest figures.

**Transformation:** Apply `sign(x) · log1p(|x|)` to both NII and NIR before feeding into TFT. This handles the sign, compresses the heavy tails, and preserves zeros. Follow with robust scaling (median/IQR) at the group level via `GroupNormalizer`.

---

## Temporal Trends

### Investments
NII median is stable around −60 to −75 throughout the 23 months. No trend. NIR is effectively zero throughout. Customer count grows from 1,350 (Dec 2013) to ~2,500–2,950 (2015), suggesting organic portfolio growth. **No seasonality detected.**

### Mortgages
NII median fluctuates between 572 and 771 with no clear trend, but October 2015 shows an anomalous drop to 81.03 (see Data Quality Anomaly above). NIR median is remarkably stable around 56–62. Customer count is relatively stable (1,200–2,140), with the familiar Oct/Nov dips. **No seasonality detected, but Oct 2015 is corrupted.**

### Transactional
NII median shows a **clear improving trend**: from −149.61 (Dec 2013) to −101.83 (Oct 2015), a 32% reduction in the bank's cost. This likely reflects SARB rate changes or portfolio repricing. NIR median is stable around 440–467 until September 2015, then **collapses to 0 in October 2015** (see Data Quality Anomaly above). Customer count grows from 4,357 to 8,477, consistent with the overall dataset's customer base expansion.

**The Transactional NII trend is the only genuine temporal signal in this dataset.** It should be captured naturally by the TFT encoder if we include NII as a time-varying observed covariate. No explicit detrending is needed.

---

## Monthly History Length and Coverage per Product

| Product | Median months | Mean months | Min | Max |
|---|---|---|---|---|
| Transactional | 16 | 14.9 | 1 | 23 |
| Investments | 15 | 13.0 | 1 | 23 |
| Mortgages | 14 | 12.6 | 1 | 20 |

Most customers have 13–17 months of financial data, well short of the 23-month span. Combined with the 93.2% gap rate, this confirms that financial features will be a sparse overlay on the transaction-derived monthly panel — present for some months, missing for others, and entirely absent for 567 customers.

---

## Train vs Test Alignment

All financial metrics are closely aligned across train and test:

| Metric | Train | Test |
|---|---|---|
| Financial coverage | 95.2% | 95.4% |
| Product distribution | Trans 61.0%, Inv 25.4%, Mort 13.6% | Trans 61.8%, Inv 24.2%, Mort 13.9% |
| NII median | −72.41 | −70.89 |
| NIR median | 176.08 | 180.89 |

No domain shift. The financial features carry the same distributional properties in both splits.

---

## Recommended Feature Pipeline — Financial Covariates for TFT

### Step 1: Aggregate to customer × month

```python
# Assign each row to a calendar month
fin_df["year_month"] = fin_df["RunDate"].dt.to_period("M")

# Mean per customer × product × month (handles dual-snapshot structure)
product_monthly = fin_df.groupby(["UniqueID", "year_month", "Product"]).agg(
    nii=("NetInterestIncome", "mean"),
    nir=("NetInterestRevenue", "mean"),
).reset_index()

# Pivot products into columns
nii_pivot = product_monthly.pivot_table(
    index=["UniqueID", "year_month"], columns="Product",
    values="nii", fill_value=0
).rename(columns=lambda c: f"nii_{c.lower()}")

nir_pivot = product_monthly.pivot_table(
    index=["UniqueID", "year_month"], columns="Product",
    values="nir", fill_value=0
).rename(columns=lambda c: f"nir_{c.lower()}")

fin_monthly = nii_pivot.join(nir_pivot).reset_index()

# Add aggregated totals
fin_monthly["nii_total"] = fin_monthly[["nii_transactional", "nii_investments", "nii_mortgages"]].sum(axis=1)
fin_monthly["nir_total"] = fin_monthly[["nir_transactional", "nir_investments", "nir_mortgages"]].sum(axis=1)
```

### Step 2: Product presence flags (static per customer)

```python
product_flags = fin_df.groupby("UniqueID")["Product"].apply(
    lambda x: set(x.unique())
).reset_index()
product_flags["has_transactional"] = product_flags["Product"].apply(lambda s: int("Transactional" in s))
product_flags["has_investments"] = product_flags["Product"].apply(lambda s: int("Investments" in s))
product_flags["has_mortgages"] = product_flags["Product"].apply(lambda s: int("Mortgages" in s))
product_flags["has_financials"] = 1
# For the 567 missing customers, set has_financials = 0 when joining
```

### Step 3: Handle October 2015 anomaly

```python
# Forward-fill Oct 2015 from Sep 2015 where NIR collapsed
oct_mask = (fin_monthly["year_month"] == "2015-10")
sep = fin_monthly[fin_monthly["year_month"] == "2015-09"].set_index("UniqueID")

for col in ["nir_transactional", "nii_mortgages"]:
    anomalous = oct_mask & (fin_monthly[col].abs() < 1) & (fin_monthly["UniqueID"].isin(sep.index))
    # Only forward-fill if Sep value was substantial
    for idx in fin_monthly[anomalous].index:
        uid = fin_monthly.loc[idx, "UniqueID"]
        if uid in sep.index and abs(sep.loc[uid, col]) > 50:
            fin_monthly.loc[idx, col] = sep.loc[uid, col]
```

### Step 4: Transform and fill

```python
# sign(x) · log1p(|x|) transform for all NII/NIR columns
for col in ["nii_transactional", "nii_investments", "nii_mortgages",
            "nir_transactional", "nir_investments", "nir_mortgages",
            "nii_total", "nir_total"]:
    fin_monthly[col] = np.sign(fin_monthly[col]) * np.log1p(fin_monthly[col].abs())

# When joining to the master monthly panel:
# - Forward-fill gaps within each customer's series
# - Zero-fill remaining (start-of-series) gaps
# - Add financial_data_available binary per month
```

### Summary of features entering TFT

**Time-varying observed covariates (8 columns):**
- `nii_transactional`, `nii_investments`, `nii_mortgages`
- `nir_transactional`, `nir_investments`, `nir_mortgages`
- `nii_total`, `nir_total`

All after `sign · log1p` transform, then robust-scaled by `GroupNormalizer`.

**Static categoricals (3 flags):**
- `has_transactional`, `has_investments`, `has_mortgages`

**Static binary (1 flag):**
- `has_financials` (0 for 567 customers with no financial data at all)

**Columns to exclude:**
- `nir_investments` — effectively zero for the entire dataset. Retain only if the cost of one extra column is negligible (it is); otherwise drop for cleanliness.
- `AccountID` — consumed during aggregation, not needed downstream.

---

## Open Questions for Joined EDA

1. **Do the 567 no-financials customers differ in transaction volume?** If they transact significantly less, `has_financials` becomes a strong predictor and financial features are less critical for this subgroup. If they transact similarly, the gap is benign.
2. **October 2015 anomaly confirmation:** Cross-reference with the transaction data — do October 2015 transaction counts also show an anomalous drop, or is this purely a financial-snapshot processing issue? If transactions are normal in October, the financial anomaly is isolated and the forward-fill strategy is correct.
3. **NIR as a proxy for account activity:** High Transactional NIR (monthly fees, card fees) may correlate with transaction volume. Test the Spearman correlation between monthly `nir_transactional` and monthly transaction count during the joined EDA.
4. **MoM delta features:** Should we include month-over-month changes in NII/NIR? These may capture account upgrades, rate changes, or portfolio shifts that precede changes in transaction behaviour. Engineer `nii_transactional_mom_delta` and test.
