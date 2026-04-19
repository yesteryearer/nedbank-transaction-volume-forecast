# LightGBM Pipeline Research: Data Joining, Preprocessing, and Feature Engineering

## Nedbank Transaction Volume Forecasting Challenge

**Date:** 2026-04-19
**Scope:** Synthesize all EDA findings (demographics, transactions, financials) and the target imputation strategy into a concrete LightGBM pipeline.
**Objective:** Predict `next_3m_txn_count` (Nov 2015–Jan 2016) per customer, scored on RMSLE.

---

## 1. High-Level Strategy: Why LightGBM Changes Everything

Switching from TFT to LightGBM is not just a model swap — it fundamentally simplifies the pipeline. The original TFT research assumed a sequential model consuming a monthly panel with encoder/decoder mechanics. LightGBM consumes a flat feature vector per prediction row. This eliminates the need for `TimeSeriesDataSet`, `GroupNormalizer`, embedding layers, and the entire A-vs-D formulation debate.

### 1.1 The Natural LightGBM Formulation

**Formulation D is the only sensible choice for LightGBM.** Each customer becomes one row. The target is the scalar `next_3m_txn_count`. All temporal history is compressed into engineered features. This is the direct-prediction strategy that dominated M5, Favorita, Recruit Restaurant, and every analogous Kaggle competition where tree models won.

The TFT's advantage was exploiting sequential structure through attention. LightGBM's advantage is handling heterogeneous features, missing values natively, and requiring no data preprocessing gymnastics. The tradeoff: we must manually engineer every temporal signal the TFT would have learned implicitly.

### 1.2 Training Data Structure Decision

**Primary approach: Single-row per customer at the Oct 2015 cutoff.**

- 8,360 training rows (train customers with known target)
- 3,584 prediction rows (test customers)
- Features computed from all history up to Oct 2015

This is sufficient for LightGBM. The M5 1st place solution used LightGBM with ~30K items per store model and performed exceptionally. 8,360 rows with rich features (50–100 columns) is well within LightGBM's sweet spot. The key insight from the transactions EDA — that last-3-months count correlates 0.94 with the target — means the signal-to-noise ratio is high.

**Rolling-window augmentation (secondary, experimental):** At each historical anchor month t where 3 forward months exist, compute features as of t and target = sum(t+1, t+2, t+3). This yields ~8,360 × ~27 ≈ 225K training rows but introduces within-customer correlation. Use only if the primary approach underperforms the 0.4826 naive baseline by an unsatisfactory margin, or as a training set for a secondary ensemble member.

If using rolling windows, the target imputation strategy from document 5 applies to the second-to-last and third-to-last anchor months. For the primary single-cutoff approach, imputation is unnecessary — we use only the provided `next_3m_txn_count`.

### 1.3 Loss Function: Exact RMSLE Surrogate

Two approaches, both valid:

**Approach A (recommended primary):** Transform target to `log1p(next_3m_txn_count)`, train with `objective='regression'` (MSE). Predict, then `expm1` to recover counts. This is mathematically identical to minimizing RMSLE because:

```
RMSLE = sqrt(mean((log(1+ŷ) - log(1+y))²))
```

When ŷ is already in log1p space and the loss is MSE, you are literally minimizing the squared log error.

**Approach B (ensemble partner):** Train with `objective='tweedie'`, `tweedie_variance_power=1.2` on the raw target. Tweedie targets the conditional mean, not the RMSLE-optimal geometric mean, so it needs a post-hoc multiplicative calibration scalar. But it provides model diversity for ensembling.

**Approach C (custom RMSLE objective):** Implement the MSLE gradient and Hessian directly as a custom LightGBM objective, following the derivation from Nima Sarang's implementation:

```python
def lgbm_msle_objective(y_pred, dtrain):
    y_true = dtrain.get_label()
    y_pred = np.maximum(y_pred, -1 + 1e-6)
    grad = (np.log1p(y_pred) - np.log1p(y_true)) / (y_pred + 1)
    hess = (-np.log1p(y_pred) + np.log1p(y_true) + 1) / ((y_pred + 1) ** 2)
    return grad, hess
```

This trains on raw targets without manual transform but is equivalent. Use as a third ensemble partner if desired.

**Recommendation:** Approach A as primary (simplest, proven in Favorita/Santander/Recruit). Approach B as ensemble partner. Do not Jensen-correct — the log1p+MSE prediction IS the RMSLE optimum.

---

## 2. Data Joining Pipeline

### 2.1 Join Order and Keys

All three tables join on `UniqueID` (customer ID). The join is clean — the demographics EDA confirmed 11,944 unique customers with zero overlap between train/test, zero orphans, and zero duplicates.

```
transactions (18M rows) ──┐
                          ├── aggregate to customer × month ──┐
financials (372K rows) ───┘                                   ├── flatten to 1 row per customer ── join demographics ── train/predict
                                                              │
demographics (11,944 rows, static) ──────────────────────────┘
```

### 2.2 Step-by-Step Join

**Step 1:** Build the monthly transaction panel (customer × month grid).
**Step 2:** Aggregate financial features to customer × month, handling the dual-snapshot structure and Oct 2015 anomaly.
**Step 3:** Left-join financials onto the transaction panel (filling zeros for the 567 customers with no financial data).
**Step 4:** Compute all temporal features at the Oct 2015 cutoff, collapsing each customer to a single row.
**Step 5:** Left-join demographics (static features).
**Step 6:** Left-join the train target (`next_3m_txn_count`).

### 2.3 Reference Date Convention

All features are computed as of **the end of October 2015** (the last full month before the prediction window). Any feature that would use data from November 2015 or later is a leak.

For validation, recompute all features as of **the end of October 2014**, with the target being Nov 2014 + Dec 2014 + Jan 2015 transaction counts.

---

## 3. Monthly Panel Construction

### 3.1 Transaction Aggregation

Remove the 366 exact duplicate rows first. Do NOT remove the 75,372 near-duplicates (same customer + date + amount + type) — these are legitimate same-day transactions.

Aggregate the 18M transaction rows to a customer × calendar-month panel:

```python
txn["year_month"] = txn["TransactionDate"].dt.to_period("M")

monthly = txn.groupby(["UniqueID", "year_month"]).agg(
    txn_count=("TransactionAmount", "count"),
    txn_count_credit=("TransactionAmount", lambda x: (x < 0).sum()),
    txn_count_debit=("TransactionAmount", lambda x: (x > 0).sum()),
    txn_count_zero=("TransactionAmount", lambda x: (x == 0).sum()),
    
    amount_sum=("TransactionAmount", "sum"),
    amount_abs_sum=("TransactionAmount", lambda x: x.abs().sum()),
    amount_mean=("TransactionAmount", "mean"),
    amount_std=("TransactionAmount", "std"),
    
    n_active_days=("TransactionDate", "nunique"),
    
    # Per-type counts (top 3 + rest)
    n_transfers=(...),  # TransactionType == "Transfers & Payments"
    n_charges_fees=(...),  # TransactionType == "Charges & Fees"
    n_debit_orders=(...),  # TransactionType == "Debit Orders & Standing Orders"
    n_other_types=(...),  # everything else
    
    # Processing method
    n_manual=(...),  # ReversalTypeDescription == "Manual"
    n_system=(...),  # ReversalTypeDescription == "Sytem"
    
    # Balance (end-of-month: last observation within the month)
    eom_balance=("StatementBalance", "last"),  # sorted by date
    balance_is_capped=("StatementBalance", lambda x: (x.abs() == 1_000_000).any()),
).reset_index()
```

### 3.2 Complete Grid with Zero-Fill

Build a complete customer × month grid from each customer's first active month through Oct 2015. Fill missing months with zero for all count features and NaN for amount/balance features (which LightGBM handles natively):

```python
all_months = pd.period_range("2013-01", "2015-10", freq="M")
all_customers = txn["UniqueID"].unique()
full_grid = pd.MultiIndex.from_product([all_customers, all_months], 
                                        names=["UniqueID", "year_month"])
monthly = monthly.set_index(["UniqueID", "year_month"]).reindex(full_grid).reset_index()

# Zero-fill count columns (absence of transactions = 0 transactions)
count_cols = ["txn_count", "txn_count_credit", "txn_count_debit", "txn_count_zero",
              "n_transfers", "n_charges_fees", "n_debit_orders", "n_other_types",
              "n_manual", "n_system", "n_active_days"]
monthly[count_cols] = monthly[count_cols].fillna(0)
```

### 3.3 December 2012 Handling

December 2012 is a partial month (31K transactions vs ~500K in Jan 2013, only 7,639 customers). Two options:

- **Option A (recommended):** Exclude Dec 2012 entirely. Start the grid from Jan 2013. This gives 34 complete months (Jan 2013 – Oct 2015). The 34-month history is sufficient; the partial month would distort lag and rolling features.
- **Option B:** Include but add `is_partial_month` flag. Risky because rolling/lag computations will treat it as a normal month.

### 3.4 Financial Feature Aggregation

From the financials EDA, two critical preprocessing steps before aggregation:

**Handle the dual-snapshot structure:** Take the mean per customer × product × month (not sum, since the two snapshots per month are point-in-time observations, not cumulative flows).

**Handle the Oct 2015 anomaly:** Transactional NIR median collapses from ~459 to 0, and Mortgages NII drops 7×. Forward-fill from Sep 2015 for affected customers:

```python
# Identify anomalous Oct 2015 values
for col in ["nir_transactional", "nii_mortgages"]:
    oct_mask = (fin_monthly["year_month"] == "2015-10")
    sep_vals = fin_monthly[fin_monthly["year_month"] == "2015-09"].set_index("UniqueID")[col]
    
    for idx in fin_monthly[oct_mask].index:
        uid = fin_monthly.loc[idx, "UniqueID"]
        oct_val = fin_monthly.loc[idx, col]
        if uid in sep_vals.index:
            sep_val = sep_vals[uid]
            if abs(oct_val) < 1 and abs(sep_val) > 50:
                fin_monthly.loc[idx, col] = sep_val
```

**Pivot to customer × month with per-product columns:**

Produces 8 time-varying columns: `nii_transactional`, `nii_investments`, `nii_mortgages`, `nir_transactional`, `nir_investments`, `nir_mortgages`, `nii_total`, `nir_total`.

**Forward-fill gaps within each customer's financial series, then zero-fill remaining gaps.** The 93.2% gap rate means most customers have missing months. Forward-fill is appropriate because NII/NIR represent the customer's financial relationship state, which persists between observations.

**Left-join onto the transaction monthly panel.** The 567 customers with no financial data get zeros for all financial columns plus `has_financials=0`.

---

## 4. Feature Engineering at the Cutoff

This is the core of the LightGBM approach. Every temporal signal that the TFT would learn through its encoder must be explicitly captured as a feature. The features below are computed at the Oct 2015 cutoff (or Oct 2014 for the validation fold).

### 4.1 Target Lag Features (Expected: Highest Importance)

The 0.94 correlation between last-3-months and target makes these the most important features:

```python
# At the cutoff month (Oct 2015), compute:
"txn_count_last1m"       # Oct 2015 count
"txn_count_last2m"       # Sep 2015 count  
"txn_count_last3m"       # Aug 2015 count
"txn_count_sum_last3m"   # Sum of Aug+Sep+Oct 2015 (THE naive baseline = 0.4826 RMSLE)
"txn_count_sum_last6m"   # Sum of May–Oct 2015
"txn_count_last6m"       # Apr 2015 count
"txn_count_last12m"      # Oct 2014 count (weak but include; YoY corr only 0.044)
```

### 4.2 Rolling Statistics (Expected: High Importance)

```python
"txn_count_mean_3m"      # Mean of last 3 months
"txn_count_mean_6m"      # Mean of last 6 months
"txn_count_mean_12m"     # Mean of last 12 months
"txn_count_std_3m"       # Std of last 3 months (volatility)
"txn_count_std_6m"       # Std of last 6 months
"txn_count_std_12m"      # Std of last 12 months
"txn_count_min_3m"       # Min of last 3 months (floor)
"txn_count_max_3m"       # Max of last 3 months (ceiling)
"txn_count_median_6m"    # Median of last 6 months (robust center)
```

### 4.3 Trend Features (Expected: Medium-High Importance)

```python
"txn_count_trend_3m"     # Linear slope over last 3 months (np.polyfit degree 1)
"txn_count_trend_6m"     # Linear slope over last 6 months
"txn_count_ratio_3m_prev3m"  # (sum last 3m) / (sum prev 3m) — acceleration
"txn_count_mom_change"   # Oct count - Sep count — momentum
"txn_count_pct_change_1m"  # (Oct - Sep) / (Sep + 1) — relative momentum
```

### 4.4 Seasonal Features (Expected: Low-Medium Importance due to 0.044 YoY correlation)

```python
# Year-ago same window (only 1-2 observations available)
"txn_count_sum_novjan_prevyear"  # Sum of Nov14+Dec14+Jan15 if available
"seasonal_ratio_prevyear"        # (Nov14-Jan15 sum) / (Aug14-Oct14 sum) if available
"has_prevyear_window"            # Binary: whether year-ago data exists

# Month-specific historical averages
"txn_count_nov_mean"     # Average November count across all available Novembers
"txn_count_dec_mean"     # Average December count (captures the 26% dip)
"txn_count_jan_mean"     # Average January count
```

**Important nuance from the transactions EDA:** The year-ago baseline (RMSLE 0.5493) is WORSE than last-3-months (0.4826). Individual seasonal patterns don't repeat (YoY uplift correlation = 0.044). So these features will rank low in the VSN equivalent (LightGBM feature importance). Include them, but don't expect much lift. The aggregate December dip (~26%) is the only reliable seasonal signal, and it's better captured by known-future calendar features.

### 4.5 Activity and Recency Features (Expected: High Importance)

```python
"days_since_last_txn"         # Days from last transaction to Oct 31, 2015
"n_active_months"             # Total months with ≥1 transaction
"active_month_ratio_l3"       # Active months / 3 (last 3 months)
"active_month_ratio_l6"       # Active months / 6 (last 6 months)
"active_month_ratio_l12"      # Active months / 12 (last 12 months)
"history_months"              # Span from first to last transaction in months
"total_lifetime_txn_count"    # Total transactions ever
"mean_monthly_txn_count"      # Lifetime average monthly count
"longest_inactive_streak"     # Max consecutive months with 0 transactions
"active_day_share_last3m"     # Mean(n_active_days / days_in_month) over last 3 months
```

The EDA confirmed dormancy is negligible (only 30 customers stopped before Jul 2015, 0.3%). But `days_since_last_txn` and `active_month_ratio` are still useful for the 4.1% of customers with <6 active months.

### 4.6 Transaction Composition Features (Expected: Medium Importance)

```python
# Ratios and composition at the cutoff (last 3 months averaged)
"debit_credit_ratio_3m"    # log((debit_count+1) / (credit_count+1)) averaged over 3m
"pct_transfers_3m"         # Transfers & Payments share of total (77% on average)
"pct_charges_fees_3m"      # Charges & Fees share
"pct_system_defined_3m"    # System-processed share
"txn_type_entropy_3m"      # Shannon entropy across 13 transaction types, avg over 3m
"n_debit_orders_mean_3m"   # Average monthly debit orders (recurring indicator)
```

**October 2015 reclassification warning:** Debit Orders spiked 60% in Oct 2015 due to a reclassification from "Other / Unclassified." If using per-type features, average over the last 3 months to smooth this artifact. The total count is unaffected.

### 4.7 Amount Features (Expected: Medium Importance)

```python
# All after sign(x)·log1p(|x|) transform
"amount_mean_3m"           # Mean transaction amount (avg over last 3 months)
"amount_std_3m"            # Amount variability
"amount_abs_sum_3m"        # Total absolute volume
"amount_sum_3m"            # Net flow (signed sum)

# Balance features
"eom_balance_oct"          # End-of-month balance at cutoff (after sign·log1p)
"eom_balance_trend_3m"     # Linear slope of EoM balance over last 3 months
"balance_is_capped"        # Any month in last 3 hit the ±1M cap
```

Apply `sign(x) · log1p(|x|)` to all monetary features before computing statistics. The ±1M balance caps affect 2.8% of observations — replace exact ±1,000,000 with NaN before computing means/stds, and add the `balance_is_capped` binary.

### 4.8 Financial Features (Expected: Low-Medium Importance)

```python
# Latest available values (Oct 2015 after anomaly correction, or Sep 2015)
"nii_transactional_latest"    # After sign·log1p transform
"nir_transactional_latest"    # Primary fee-based revenue signal
"nii_mortgages_latest"        # For mortgage holders
"nir_mortgages_latest"        # Mortgage fees
"nii_investments_latest"      # For investment holders
"nii_total_latest"            # Aggregate
"nir_total_latest"            # Aggregate

# Trends
"nii_transactional_trend_3m"  # Slope over last 3 months (captures the improving trend)
"nir_transactional_trend_3m"  # Slope

# Product flags (static per customer)
"has_financials"              # 0 for 567 customers
"has_transactional"
"has_investments"
"has_mortgages"
"n_products"                  # Count of distinct products (1-3)
```

**Drop `nir_investments`** — effectively zero for the entire dataset per the financials EDA.

### 4.9 Known-Future Calendar Features (Expected: Medium Importance for the Aggregate Seasonal Signal)

These describe the Nov 2015–Jan 2016 prediction window. They are known at prediction time and capture the aggregate seasonal pattern (especially the December dip):

```python
# These are CONSTANT across all customers — they describe the target window
"n_public_holidays_in_window"  # Count of SA public holidays in Nov-Jan
"n_business_days_in_window"    # Business days in the 3-month window
"has_black_friday_in_window"   # 1 (it's always in Nov)
"n_dec_holidays"               # Number of December public holidays specifically
"window_id"                    # Identifier for the specific Nov-Jan window (useful for rolling-window training)
```

**Note:** For the single-cutoff approach (one row per customer), these calendar features are constant and won't help LightGBM split. They become useful only if using rolling-window training (different 3-month windows have different holiday patterns). For the single-cutoff approach, the December dip is implicitly captured by the model when it learns the relationship between recent counts and the target.

### 4.10 Demographic Features (Static, from EDA Recommendations)

Apply all the cleaning from the demographics EDA:

```python
# Static categoricals (use LightGBM's native categorical handling)
"Gender"                     # M/F/NaN (3 levels)
"IncomeCategory"             # 8 levels (keep "Not Disclosed / Unknown")
"ClientType"                 # 3 levels (Estate merged into Adult)
"MaritalStatus"              # 4 levels
"OccupationCategory"         # 17 levels (Not Disclosed merged into Other)
"IndustryCategory"           # 17 levels (Not Disclosed + Utilities merged into Other)
"CustomerBankingType"        # 2 levels + NaN (MAIN BANK merged into PRIMARY)
"CustomerOnboardingChannel"  # 2 levels (F2F canonicalized to FACE-TO-FACE)
"ResidentialProvince"        # ~11 levels (from city→province mapping)
"CountryCodeNationality_grp" # 2 levels (ZA vs non-ZA)
"EducationLevel"             # 5 levels (renamed from CertificationTypeDescription)

# Static reals
"age_at_ref"                 # (2015-10-31 - BirthDate) / 365.25; suspect ages median-imputed
"age_is_suspect"             # Binary for ages > 100
```

**Drop:** `CustomerStatus` (99.9% constant), `LowIncomeFlag` (redundant), `AnnualGrossIncome` (prefer IncomeCategory), `ContactPreference` (weak).

### 4.11 Cross-Features and Interactions (Expected: Low-Medium Lift)

LightGBM learns interactions natively through tree splits, but explicit cross-features can help:

```python
"txn_count_per_age_decade"          # txn_count_mean_12m / (age_at_ref // 10)
"is_secondary_bank"                 # CustomerBankingType == "SECONDARY"
"is_minor"                          # ClientType == "Individual – Minor"
"is_foreign"                        # ClientType == "Foreign Individual"
"income_x_txn_volume"               # IncomeCategory ordinal × log(total_lifetime_txn_count)
"n_accounts"                        # Distinct AccountID count from transactions
```

### 4.12 Feature Summary Count

| Category | Count | Expected Importance Rank |
|---|---|---|
| Target lags | 7 | 1st (dominant) |
| Rolling statistics | 9 | 2nd |
| Trend features | 5 | 3rd |
| Activity/recency | 10 | 4th |
| Transaction composition | 6 | 5th |
| Amount features | 7 | 6th |
| Financial features | 14 | 7th |
| Seasonal features | 6 | 8th |
| Demographics (categorical) | 11 | 9th |
| Demographics (real) | 2 | 10th |
| Cross-features | 5 | 11th |
| Calendar (window-level) | 5 | Only for rolling-window training |
| **Total** | **~87** | |

This is a manageable feature set for LightGBM. No feature selection is needed upfront — let the tree structure and gain-based importance do the selection implicitly.

---

## 5. Categorical Encoding for LightGBM

LightGBM handles categoricals natively — no one-hot encoding or target encoding needed. But there are specific requirements:

### 5.1 Native Categorical Handling

```python
# Label-encode all categoricals as integers
from sklearn.preprocessing import LabelEncoder

cat_features = ["Gender", "IncomeCategory", "ClientType", "MaritalStatus",
                "OccupationCategory", "IndustryCategory", "CustomerBankingType",
                "CustomerOnboardingChannel", "ResidentialProvince",
                "CountryCodeNationality_grp", "EducationLevel"]

encoders = {}
for col in cat_features:
    le = LabelEncoder()
    # Handle NaN: fill with a sentinel string before encoding
    df[col] = df[col].fillna("__NaN__")
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Tell LightGBM which columns are categorical
lgb_dataset = lgb.Dataset(X_train, label=y_train, 
                          categorical_feature=cat_features)
```

### 5.2 ResidentialCityName → Province Mapping

The demographics EDA flagged 550 unique cities with 226 test-only cities — a fatal unseen-category problem. The recommended solution is province mapping:

```python
# Source a city→province lookup (manual or from a geolocation API)
# SA provinces: Gauteng, Western Cape, KwaZulu-Natal, Eastern Cape,
#               Free State, Mpumalanga, Limpopo, North West, Northern Cape
# Plus: "International", "Unknown" (for "NOT APPLICABLE" and unmapped cities)

df["ResidentialProvince"] = df["ResidentialCityName"].map(city_to_province_dict)
df["ResidentialProvince"] = df["ResidentialProvince"].fillna("Unknown")

# Add metro flag
top_metros = ["Johannesburg", "Cape Town", "Pretoria", "Durban", "Port Elizabeth", "Bloemfontein"]
df["is_metro"] = df["ResidentialCityName"].isin(top_metros).astype(int)
```

### 5.3 Ordinal Encoding as Alternative Real Features

For ordered categoricals, add a parallel ordinal real feature:

```python
income_order = {
    "No Income": 0, "Low Income": 1, "Lower-Middle Income": 2,
    "Middle Income": 3, "Upper-Middle Income": 4, "High Income": 5,
    "Very High Income": 6, "Not Disclosed / Unknown": np.nan
}
df["income_ordinal"] = df["IncomeCategory_raw"].map(income_order)

education_order = {
    "Primary Education": 1, "Secondary Education": 2,
    "Tertiary Education": 3, "Postgraduate Education": 4,
    "Not Disclosed / Unknown": np.nan
}
df["education_ordinal"] = df["EducationLevel_raw"].map(education_order)
```

This gives LightGBM both categorical splits (grouping non-adjacent levels) and ordinal splits (thresholding) for the same underlying information.

---

## 6. LightGBM Configuration

### 6.1 Primary Model Configuration

```python
import lightgbm as lgb
import numpy as np

# Transform target
y_train_log = np.log1p(y_train)

params = {
    "objective": "regression",       # MSE on log1p target = RMSLE
    "metric": "rmse",                # Monitor RMSE on log1p = RMSLE
    "boosting_type": "gbdt",
    "num_leaves": 63,                # ~2^6; moderate complexity for 8K rows
    "max_depth": -1,                 # Unconstrained (controlled by num_leaves)
    "learning_rate": 0.05,           # Conservative; combined with early stopping
    "n_estimators": 5000,            # High ceiling; early stopping will truncate
    "min_child_samples": 20,         # Default; prevents overfitting on small leaves
    "subsample": 0.8,               # Row sampling
    "subsample_freq": 1,            # Apply every iteration
    "colsample_bytree": 0.8,       # Feature sampling per tree
    "reg_alpha": 0.1,              # L1 regularization
    "reg_lambda": 1.0,             # L2 regularization
    "random_state": 42,
    "verbose": -1,
}

model = lgb.LGBMRegressor(**params)
model.fit(
    X_train, y_train_log,
    eval_set=[(X_val, y_val_log)],
    eval_metric="rmse",
    callbacks=[
        lgb.early_stopping(stopping_rounds=100),
        lgb.log_evaluation(50),
    ],
    categorical_feature=cat_features,
)

# Predict and inverse-transform
y_pred_log = model.predict(X_test)
y_pred = np.expm1(y_pred_log)
y_pred = np.maximum(y_pred, 0)  # Clip negatives
```

### 6.2 Custom RMSLE Evaluation Metric

```python
def rmsle_eval(y_pred, dtrain):
    """Custom RMSLE metric for monitoring (when training on raw target)."""
    y_true = dtrain.get_label()
    y_pred = np.maximum(y_pred, 0)
    sle = (np.log1p(y_pred) - np.log1p(y_true)) ** 2
    rmsle = np.sqrt(np.mean(sle))
    return "rmsle", rmsle, False
```

### 6.3 Tweedie Ensemble Partner

```python
params_tweedie = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.2,    # Sweep [1.1, 1.2, 1.3, 1.5] on validation
    "metric": "tweedie",
    "boosting_type": "gbdt",
    "num_leaves": 63,
    "learning_rate": 0.05,
    "n_estimators": 5000,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbose": -1,
}

# Train on RAW target (not log1p) — Tweedie handles the link internally
model_tweedie = lgb.LGBMRegressor(**params_tweedie)
model_tweedie.fit(X_train, y_train, ...)  # raw target
```

### 6.4 Hyperparameter Tuning Strategy

For 8K rows, the highest-ROI parameters to tune (in order):

1. **`num_leaves`** (32, 63, 127, 255) — controls tree complexity
2. **`learning_rate`** (0.01, 0.03, 0.05, 0.1) — with corresponding n_estimators ceiling
3. **`min_child_samples`** (10, 20, 50, 100) — overfitting control
4. **`subsample`** (0.6, 0.7, 0.8, 0.9, 1.0) — row sampling
5. **`colsample_bytree`** (0.6, 0.7, 0.8, 0.9, 1.0) — feature sampling
6. **`reg_alpha`** and **`reg_lambda`** (0, 0.01, 0.1, 1.0, 10.0) — regularization

Use Optuna with TPE sampler and the validation fold RMSLE as the objective. 100–200 trials is sufficient for this parameter space. Fix `n_estimators=5000` with early stopping rather than tuning it directly.

---

## 7. Validation Strategy

### 7.1 Primary Validation: Temporal Proxy

The test set is the same customers at a future 3-month window. The dominant generalization gap is temporal, not cross-customer (confirmed by demographics EDA: no domain shift between train/test).

**Primary fold:** Features computed as of Oct 2014 → target = sum(Nov 2014, Dec 2014, Jan 2015) transaction counts.

This mimics the test setup exactly: same calendar months, same seasonal patterns, 1 year earlier. Compute the Nov-Jan counts directly from the monthly panel.

**Secondary fold (if needed):** Features as of Oct 2013 → target = sum(Nov 2013, Dec 2013, Jan 2014). Only ~10,000 customers are active by Nov 2013 (84.4% onboarded by end of 2013), so this fold has fewer rows but still provides a meaningful signal.

### 7.2 Computing Validation Targets

```python
# For the Oct 2014 → Nov14-Jan15 validation fold:
val_target = (
    monthly.query("year_month in ['2014-11', '2014-12', '2015-01']")
    .groupby("UniqueID")["txn_count"]
    .sum()
)
```

All customers active before Nov 2014 can participate. Customers who appear after Nov 2014 are excluded from this fold (they have no target).

### 7.3 Feature Recomputation at Validation Cutoff

**Critical:** All features must be recomputed with a cutoff of Oct 2014. No data from Nov 2014 onwards may enter any feature. This includes:

- Lag features use monthly counts up to Oct 2014 only
- Rolling statistics use windows ending at Oct 2014
- Financial features use snapshots up to Oct 2014
- Demographics are time-invariant (OK to use as-is, except `age_at_ref` should be computed as of Oct 2014)
- Static features like `n_active_months` and `history_months` must be recounted up to Oct 2014

This is expensive but essential. Cache each fold's feature set separately.

### 7.4 CV-vs-LB Tracking

After each submission, record:

| Fold | Val RMSLE | Public LB RMSLE | Gap |
|---|---|---|---|
| Oct 2014 → Nov-Jan 2015 | X.XXXX | Y.YYYY | Z.ZZZZ |

A gap > 0.05 signals data leakage or a feature that doesn't generalize across years. Audit feature cutoffs first.

---

## 8. Ensembling Strategy

### 8.1 Seed Ensembling

Train 5 models with different random seeds (42, 123, 456, 789, 2024). Average predictions in log space:

```python
y_pred_ensemble = np.expm1(np.mean([np.log1p(pred) for pred in seed_preds], axis=0))
```

This geometric-mean aggregation is theoretically correct for RMSLE (the RMSLE optimum is the conditional geometric mean of 1+Y).

### 8.2 Model-Level Ensembling

Following the M5 winning pattern:

1. **5 seeds of LightGBM-regression on log1p target** (primary)
2. **1 LightGBM-Tweedie** (p=1.2) on raw target (diversity)
3. **(Optional) 1 CatBoost/XGBoost on log1p** (framework diversity)

Blend weights via simplex-constrained RMSLE minimization on the validation fold:

```python
from scipy.optimize import minimize

def blend_rmsle(weights, preds_list, y_true):
    blended = sum(w * np.log1p(p) for w, p in zip(weights, preds_list))
    blended = np.expm1(blended)
    return np.sqrt(np.mean((np.log1p(blended) - np.log1p(y_true))**2))

# Simplex constraint: weights sum to 1, all non-negative
n_models = len(preds_list)
result = minimize(
    blend_rmsle, x0=np.ones(n_models)/n_models,
    args=(preds_list, y_val),
    method="Nelder-Mead",
    bounds=[(0, 1)] * n_models,
)
```

Typical expected weights: ~0.6–0.8 on the primary LightGBM ensemble, ~0.2–0.4 on Tweedie.

### 8.3 Expected RMSLE Ranges

| Model | Expected RMSLE |
|---|---|
| Global mean | 1.2–1.8 |
| Customer mean × 3 | 0.7497 (computed) |
| Last 3 months naive | **0.4826** (computed — the floor to beat) |
| Year-ago same window | 0.5493 (computed) |
| LightGBM basic (lag+rolling only) | 0.40–0.46 |
| LightGBM full features | 0.38–0.44 |
| LightGBM + Tweedie ensemble | 0.36–0.42 |

---

## 9. Post-Processing

### 9.1 Mandatory Steps

1. **Clip at 0:** `y_pred = np.maximum(y_pred, 0)`. RMSLE is undefined for negative predictions.
2. **Leave as float.** Do not round to integers — the RMSLE optimum is the conditional geometric mean, which is a real number. Integer rounding adds ~0.5–1% RMSLE.

### 9.2 Multiplicative Calibration

Fit a single scalar `c*` on the validation fold:

```python
from scipy.optimize import minimize_scalar

def rmsle_with_c(c, y_pred, y_true):
    pred = c * y_pred
    return np.sqrt(np.mean((np.log1p(pred) - np.log1p(y_true))**2))

result = minimize_scalar(rmsle_with_c, bounds=(0.85, 1.15), method="bounded",
                         args=(y_pred_val, y_val))
c_star = result.x  # Typically 0.93–1.03
y_pred_final = c_star * y_pred_test
```

This absorbs residual bias from the log-space training (the training loss optimizes the geometric mean, but the model may be systematically off by a multiplicative factor). Expected lift: 0.5–2%.

### 9.3 Per-Customer Sanity Check

For customers who have been dormant (0 transactions in the last 3 months), the model should predict near-zero. Verify this. For customers with extremely high historical counts, cap predictions at `historical_max_3m_count × 1.5` to prevent outlier predictions from dominating the RMSLE.

---

## 10. Complete Pipeline Pseudocode

```python
# ==========================================
# 1. LOAD AND CLEAN RAW DATA
# ==========================================
demographics = load_and_clean_demographics()  # EDA cleaning steps
transactions = load_transactions()            # Remove 366 exact dupes
financials = load_financials()                # Handle dual-snapshot, Oct 2015 anomaly

# ==========================================
# 2. BUILD MONTHLY PANEL
# ==========================================
monthly_txn = aggregate_transactions_monthly(transactions)  # Customer × month
monthly_fin = aggregate_financials_monthly(financials)       # Customer × product × month → pivot
monthly = join_txn_fin(monthly_txn, monthly_fin)             # Left join on customer × month
monthly = complete_grid_and_fill(monthly)                    # Full grid, zero-fill counts, ffill financials

# ==========================================
# 3. COMPUTE FEATURES AT CUTOFF
# ==========================================
# Primary: Oct 2015 cutoff
features_oct2015 = compute_all_features(monthly, cutoff="2015-10")

# Validation: Oct 2014 cutoff (recompute everything)
features_oct2014 = compute_all_features(monthly, cutoff="2014-10")

# ==========================================
# 4. JOIN DEMOGRAPHICS
# ==========================================
features_oct2015 = features_oct2015.merge(demographics, on="UniqueID", how="left")
features_oct2014 = features_oct2014.merge(demographics, on="UniqueID", how="left")

# ==========================================
# 5. SPLIT TRAIN / VAL / TEST
# ==========================================
# Train: features_oct2015 for train customers + actual target
# Val:   features_oct2014 for all customers with Nov14-Jan15 data + computed target
# Test:  features_oct2015 for test customers (no target)

train_ids = train_labels["UniqueID"]
test_ids = test_submission["UniqueID"]

X_train = features_oct2015[features_oct2015["UniqueID"].isin(train_ids)]
y_train = train_labels["next_3m_txn_count"]
y_train_log = np.log1p(y_train)

X_val = features_oct2014  # All customers active before Nov 2014
y_val = compute_novjan_target(monthly, year=2014)
y_val_log = np.log1p(y_val)

X_test = features_oct2015[features_oct2015["UniqueID"].isin(test_ids)]

# ==========================================
# 6. TRAIN LIGHTGBM
# ==========================================
model = lgb.LGBMRegressor(**params)
model.fit(X_train[feature_cols], y_train_log,
          eval_set=[(X_val[feature_cols], y_val_log)],
          callbacks=[lgb.early_stopping(100)])

# ==========================================
# 7. PREDICT AND POST-PROCESS
# ==========================================
y_pred_log = model.predict(X_test[feature_cols])
y_pred = np.expm1(y_pred_log)
y_pred = np.maximum(y_pred, 0)

# Calibrate
c_star = find_calibration_scalar(model, X_val, y_val)
y_pred = c_star * y_pred

# ==========================================
# 8. ENSEMBLE (repeat steps 6-7 with different seeds and Tweedie)
# ==========================================
final_pred = geometric_mean_ensemble([pred1, pred2, ..., pred_tweedie])
```

---

## 11. Critical Warnings and Anti-Patterns

### From the EDA Documents — Confirmed Issues

1. **`ReversalTypeDescription` is NOT a reversal indicator.** It's a processing method (Manual/System/Not Applicable). Do not use it to detect reversed transactions. The field should be renamed `ProcessingMethod`.

2. **October 2015 financial anomaly.** Transactional NIR collapses to 0, Mortgages NII drops 7×. Forward-fill from September for affected customers. If not fixed, the last encoder step (most important for LightGBM lag features) carries corrupted financial data.

3. **October 2015 transaction type reclassification.** Debit Orders spike 60%, Other/Unclassified drops 50%. Total counts are unaffected. Smooth per-type features over 3 months to mitigate.

4. **December 2012 partial month.** Only 31K transactions vs ~500K normal. Exclude from the panel or flag.

5. **Statement balance ±1M caps.** 2.8% of observations are censored. Replace with NaN + flag.

6. **Day-of-week features are useless.** Transaction volume is nearly uniform across days — the dataset is dominated by automated batch processing (89.6% System Defined).

7. **Year-ago seasonal features are noise at the individual level.** YoY uplift correlation = 0.044. Include lag-12 but don't expect it to rank highly.

8. **ResidentialCityName has 226 test-only cities.** Use province mapping, not raw city encoding.

9. **BirthDate placeholder ages > 100.** Median-impute and flag.

10. **`IncomeCategory` "Not Disclosed / Unknown" (7.2%) and `EducationLevel` "Not Disclosed / Unknown" (47.5%)** — these are real subpopulations, not missing data. Let LightGBM treat them as their own categorical level.

### Feature Engineering Leakage Risks

- **Target-encoding without out-of-fold splits** — ≥5% CV-LB gap (IEEE-CIS lesson)
- **Customer-level statistics computed over the full history** when computing features at a validation cutoff (peeks past the cutoff)
- **Age/tenure computed at 2015 for the 2014 validation fold** (compute age_at_ref as of the fold cutoff)
- **Financial features from after the cutoff** — ensure the ffill logic stops at the cutoff month
- **Using `n_active_months` or `history_months` that count past the cutoff**

---

## 12. Open Experiments (Ranked by Expected Impact)

| Priority | Experiment | Expected Impact | Notes |
|---|---|---|---|
| 1 | Tweedie power sweep (p ∈ {1.1, 1.2, 1.3, 1.5}) | 1–3% RMSLE | M5 found 1.1–1.2 optimal; our target has no zeros so higher p may work |
| 2 | num_leaves sweep (31, 63, 127, 255) | 2–5% RMSLE | Most impactful LightGBM hyperparameter |
| 3 | Rolling-window training augmentation | Unknown | More data may help or may add noise; compare against single-cutoff |
| 4 | Feature selection via null importances | 1–3% RMSLE | Remove features that don't beat random permutation |
| 5 | Segment-level seasonal adjustment | 1–2% RMSLE | Per-IncomeCategory or per-OccupationCategory seasonal ratio may be more stable than individual |
| 6 | CatBoost / XGBoost as ensemble partner | 1–2% RMSLE | Framework diversity in the ensemble |
| 7 | City→Province mapping quality | Variable | Need to source a good lookup table for SA cities |
| 8 | Target-encoded high-cardinality features | 0–2% RMSLE | Test on ResidentialCityName if retaining raw (out-of-fold only) |
| 9 | Custom RMSLE objective vs log1p+MSE | 0–1% RMSLE | Theoretically equivalent; numerical differences may exist |
| 10 | Multiplicative calibration grid | 0.5–1% RMSLE | Sweep c* ∈ [0.85, 1.10] on OOF |

---

## 13. Summary: The 10 Highest-Leverage Decisions for LightGBM

1. **Formulation:** Direct single-row prediction of 3-month aggregate (Formulation D). One row per customer. No panel/sequence machinery needed.

2. **Target transform:** `log1p(target)` + MSE objective = exact RMSLE surrogate. Do NOT Jensen-correct. Do NOT round predictions to integers.

3. **Most important features (in order):** Last-3-months sum (0.94 correlation), monthly lags {1,2,3,6}, rolling mean/std {3,6,12}m, days-since-last-txn, active-month-ratio, amount features.

4. **Handle the October 2015 anomalies:** Forward-fill financial NIR/NII from September. Smooth per-transaction-type features over 3 months to absorb the reclassification.

5. **Validation:** Temporal proxy — features at Oct 2014, target = Nov14+Dec14+Jan15 counts. Recompute ALL features at the cutoff. Never use random KFold.

6. **Demographics:** Province mapping for cities (eliminates unseen-category problem). Native categorical handling for all fields. Keep "Not Disclosed / Unknown" as a real level, not missing.

7. **LightGBM config:** `num_leaves=63`, `learning_rate=0.05`, `n_estimators=5000` with early stopping 100, `subsample=0.8`, `colsample_bytree=0.8`, moderate regularization.

8. **Ensembling:** 5 seeds of log1p+MSE LightGBM (geometric-mean aggregation) + 1 Tweedie LightGBM. Simplex-constrained weight optimization on OOF.

9. **Post-processing:** Clip at 0, leave as float, multiplicative calibration scalar c* on OOF (expected range 0.93–1.03).

10. **Seasonal insight:** The December dip (26% fewer transactions) is the dominant seasonal signal. Individual seasonal patterns are noise (YoY correlation 0.044). Recency dominates seasonality — last-3-months is a stronger baseline than year-ago-same-window.
