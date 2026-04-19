# A LightGBM playbook for Nedbank transaction forecasting

**Train a single LightGBM on a rolling-anchor 3-month panel with `log1p(y) + L2` regression, validate on a Nov 2014–Jan 2015 proxy plus three rolling-origin folds, and ensemble with Tweedie and MAE diversity models to target RMSLE 0.33–0.38.** This configuration is theoretically optimal for RMSLE (whose conditional minimizer is the geometric mean of `1+Y`), matches the recipe used by the winning solutions of Mercari, Favorita, Recruit Restaurant, and Rossmann, and exploits LightGBM's native handling of categoricals and missing values for the messy Nedbank demographics and 93%-sparse financial snapshots. The dominant risk is temporal leakage — lag features, rolling statistics, target encodings, and calibrations must all be rebuilt per fold cutoff, and the strongest naive baseline (last-3-months = RMSLE 0.4826) is the score floor you must clear by roughly 20% to sit in the top 10%. The report below walks the full pipeline from 18M raw transactions to final submission, with code-level recipes, parameter settings, and evidence from a dozen analogous competitions.

## Panel construction and the rolling-anchor target

**Use Formulation D: a monthly panel with one row per `(customer_id, anchor_month)` and target = sum of txn counts in anchor+1..+3.** With 35 months of history, about 28 valid anchors per customer yield **~330K training rows** (versus ~12K for single-row regression and ~360K for monthly-next-step-then-recursive). This formulation directly matches the metric (predict an aggregate, not a sum of three separate predictions whose variances compound) and maximizes supervised signal. The Favorita 1st-place (Shixin Gu) and 5th-place (LenzDu) solutions both trained on sliding anchors with a horizon-shaped target; the M5 Accuracy 2nd-place (Matthias Anderer) trained separate LightGBMs per future week rather than recursing; and the Bojer & Meldgaard (2020) meta-review of Kaggle forecasting competitions concludes that recursive/one-step panels "performed well by coincidence" and that direct multi-step dominated. Keep a **single-row formulation as an ensemble partner** — it has complementary error structure worth ~5–10% weight in the blend.

The panel build in Polars (3–16× faster than pandas at this scale) is:

```python
# Monthly aggregation (drop Dec 2012 partial month)
txn = txn.filter(pl.col("ym") >= date(2013,1,1))
monthly = txn.group_by(["customer_id","ym"]).agg([
    pl.len().alias("txn_count"),
    (pl.col("Amount").sign()*pl.col("Amount").abs().log1p()).sum().alias("slog_sum"),
    ... ])
# Dense customer×month grid, inactive months → 0 (observed zero, not NaN)
panel = all_customers.join(all_months, how="cross") \
                     .join(monthly, on=["customer_id","ym"], how="left").fill_null(0)
# Rolling 3-month target via look-ahead sum
panel = panel.with_columns(
    pl.col("txn_count").rolling_sum(3).shift(-3).over("customer_id").alias("y_3m"))
# Leak-safe lags (shift BEFORE rolling)
for L in [1,2,3,6,12]:
    panel = panel.with_columns(pl.col("txn_count").shift(L).over("customer_id").alias(f"lag_{L}"))
for W in [3,6,12]:
    panel = panel.with_columns(
        pl.col("txn_count").shift(1).rolling_mean(W).over("customer_id").alias(f"rmean_{W}"))
```

The **`.shift(1)` before `.rolling`** is the canonical no-leak pattern (MLforecast docs; M5 writeups). Inactive months fill with zero because dormancy is *observed*, not missing — filling with NaN would make LightGBM treat dormant months as unknown, biasing rolling means.

For the joins: demographics is a clean 1:1 left-join with one critical rule — **age must be recomputed per anchor** as `(anchor_ym − BirthDate).years`, never as "age today". Financial snapshots require four steps: (1) collapse dual snapshots per `(customer, product, month)` via **mean** (add `last` and `first` as optional features, let LightGBM prune via gain); (2) censor `|Balance| ≥ R1M` to NaN with a `balance_censored` flag (2.8% affected); (3) **forward-fill intra-customer gaps with a `financial_data_available` flag** — snapshot NII/NIR is a slowly-varying accounting quantity, so forward-fill is economically correct, unlike transaction counts where absence means zero; (4) `merge_asof` to the panel with `fm ≤ anchor_ym`. For the **567 customers missing all financials**, set `has_financials=0` and leave NII/NIR as NaN — LightGBM handles NaN natively.

Handle the **October 2015 financial anomaly** (Transactional NIR median collapses ~459→0, Mortgages NII drops 7×) by **forward-filling from September and adding `oct_2015_anomaly=1`**. This is a reporting artifact, not behavior — leaving it raw would train the model on a spurious drop that won't reproduce in Nov 2015. The **December 2012 partial month** (31K vs ~500K normal) should be **dropped** rather than flagged; its raw counts would poison lag-12 features.

## Target engineering and the RMSLE-optimal loss

**Train `objective='regression'` on `log1p(y)` and invert with `expm1`. Do not apply Jensen's `exp(σ²/2)` correction.** The mathematical justification is tight: RMSLE = √E[(log(1+f) − log(1+Y))²], and substituting g = log(1+f) reduces this to ordinary MSE, whose Bayes-optimal minimizer is E[log(1+Y)|X]. Back-transforming, the optimal point estimator is **f\*(X) = exp(E[log(1+Y)|X]) − 1 — the conditional geometric mean of (1+Y) minus 1**. Applying the lognormal `exp(σ²/2)` correction would convert this to the *arithmetic* mean, which minimizes RMSE not RMSLE and systematically over-forecasts. This is confirmed in the Kolassa forecasting literature ("When you use the squared-error version [RMSLE], you get models which predict the geometric mean of your data").

Kaggle evidence is uniform: **log1p + L2 is what RMSLE winners actually use**. Mercari Price Suggestion 1st (Jankiewicz & Lopuhin) averaged 4 MLPs on `log1p(price)`. Favorita (Shixin Gu 1st, LenzDu 5th, ceshine top-3%) all trained on `log1p(unit_sales)`. Recruit Restaurant 1st (pureheart) and 8th (MaxHalford) used `log1p(visitors)`. Rossmann 1st (Jacobusse) used `log(Sales)` with a 0.985 post-hoc multiplier. **Poisson is wrong** for this problem — the Fano factor of ~159.7 indicates massive overdispersion; Poisson's `Var=Mean` assumption will severely under-shrink tail predictions. **Tweedie** (`variance_power ∈ [1.1, 1.3]`) is the right *diversity partner* and can be calibrated post-hoc for RMSLE with a single scalar `k*` search on validation (typically k* ∈ [0.85, 0.95] — the "M5 magic multiplier" used by 5th-place Lahoud and many top teams). A custom RMSLE objective is mathematically equivalent to log1p+L2 via change of variables but numerically less stable (negative raw predictions destabilize the Hessian).

For the **target imputation problem** (M6 observed, A4 = M5+M6+M7 known, M5 and M7 unknown), use historical-proportion allocation anchored to the residual mass:

```
S = A4 − M6_observed
M5_hat = S · p_5 / (p_5 + p_7)
M7_hat = S · p_7 / (p_5 + p_7)
```

where p₅ and p₇ are the customer's average historical share of the equivalent calendar months within 3-month windows. Fall back to the global population share if the customer has fewer than 3 prior windows. These imputed values enter **only as features (lags)**, never as targets.

## Feature engineering for transactions, demographics, financial, and calendar

The feature table should land around **~80–100 columns after gain-based pruning** from an initial ~115. The transaction block contributes the most signal. Apply `signed_log = sign(Amount)·log1p(|Amount|)` *before* aggregation — a single monotone axis lets a tree split recover both magnitude and direction in one cut, versus two-column (sign, log|amount|) that costs an extra depth level. Base aggregates are txn_count, debit/credit counts, `log((debit+1)/(credit+1))`, and slog sum/abs_sum/mean/std. For transaction types, **use top-3 + "Other" (8 features total)** rather than all 13 — the 13-type explosion creates sparse columns LightGBM rarely splits on, and concentration is extreme (Transfers & Payments = 77.1%, Charges & Fees = 13%, Interest & Investments = 2.6%). Add `manual_share` from `ReversalTypeDescription` (**which is actually processing method, not a reversal indicator** — this misinterpretation is a documented modeling error). The October 2015 type reclassification gets a `reclass_applied` flag plus reliance on reclassification-invariant aggregates.

For lag structure, use **lags {1, 2, 3, 6, 12}** on txn_count, debit_count, and slog_sum, plus **rolling mean/std with windows {3, 6, 12}**. This mirrors Favorita 5th (windows 3/7/14/30/60/140), Recruit Restaurant (rolling means over 7/14/21/28/35/42/49/56 days), and M5 winner YeonJun In (lags 28/29/30, rolling 7/14/30/60/180). Include `lag_12` and `yoy_uplift` but expect LightGBM to downweight them — the **year-ago-uplift correlation of 0.044 reflects a real finding in the forecasting literature: individual-level seasonality is pure noise when customers have only 1–3 prior Novembers to average**, and must be pooled via a cross-sectional seasonal index (Wunderlich et al., HSMDO 2022). Compute that pooled index from training-only data: `pop_seasonal[month] = mean(txn_count|month) / global_mean`. Recency features (`days_since_last_txn`, `n_active_days_last_30/90/180`) will consistently appear in the top-10 importance, consistent with the observed last-3-months naive (0.4826) beating year-ago naive (0.5493).

For the 15 retained demographic fields, **LightGBM's native categorical (Fisher's 1958 exact partition)** dominates for cardinality ≤ ~50, which covers Gender, MaritalStatus, ClientType, CustomerBankingType, OccupationCategory (18), IndustryCategory (18), and CustomerOnboardingChannel. Pargent et al. (2022, *Computational Statistics*) benchmarked 24 datasets and showed regularized target encoding only wins for high cardinality. Three specific rules: **IncomeCategory is ordered — integer-encode as numeric 1..8, not categorical** (LightGBM docs: "for high cardinality it often works best to treat the feature as numeric", which extends to any ordered variable since trees don't exploit the order under Fisher partition). **Keep "Not Disclosed/Unknown" as an explicit category when it exceeds 5%** — non-disclosure is itself predictive (a pattern established in Home Credit, where `DAYS_EMPLOYED=365243` sentinel was a top-importance feature); converting to NaN loses that signal. **ResidentialCityName with 550 levels and 226 test-only OOV cities is the highest-risk field** — map to province (~11 levels) plus an `IsMetro` flag, and add an **OOF-smoothed target-encoded province** (using pre-cutoff monthly txn_count as the encoding target, *not* the forecast target which is unknown for test):

```python
def oof_target_encode(train, test, cat, target, n_splits=5, alpha=20):
    gm = train[target].mean()
    enc = np.full(len(train), gm)
    for tr, va in KFold(n_splits, shuffle=True, random_state=42).split(train):
        s = train.iloc[tr].groupby(cat)[target].agg(["mean","count"])
        smooth = (s["mean"]*s["count"] + gm*alpha) / (s["count"]+alpha)
        enc[va] = train.iloc[va][cat].map(smooth).fillna(gm)
    # Test: full-train smoothed means
    s = train.groupby(cat)[target].agg(["mean","count"])
    test_enc = test[cat].map((s["mean"]*s["count"]+gm*alpha)/(s["count"]+alpha)).fillna(gm)
    return enc, test_enc
```

**Drop CustomerStatus (99.9% Active) and LowIncomeFlag (redundant with IncomeCategory).** Prefer IncomeCategory over AnnualGrossIncome, which has 6.2% null and a pathological skew to R548M. Collapse CountryCodeNationality (70 codes, 93.7% ZA) to `is_za` binary. For the 619 customers with `age > 100`, median-impute and add an `age_gt_100_flag` — the dataset has no 1900-01-01 placeholders, so the standard Kaggle heuristic doesn't apply.

The financial block needs **product-presence flags** (`has_transactional`, `has_investments`, `has_mortgages`, `n_products`, `has_financials`), **per-product NII/NIR with mean aggregation of dual snapshots**, **forward-fill with availability flag** (93% gap rate), **MoM and 3-month deltas**, and a **`sign·log1p` transform** before feeding to LightGBM. Drop `NIR_investments` (median ≈ 0, low variance). Keep both per-product and aggregated columns and let feature importance decide — the M5 Finding 4 ("the value of combining") supports including mean/last/first as parallel features and letting the tree prune.

Calendar features for the single-window test are partly constants (Nov–Jan 2016 is fixed), so they provide discrimination *only* if you also train on historical anchors from different calendar positions — which Formulation D does automatically. Include integer `month_of_year` as a LightGBM categorical (M5/Favorita/Recruit winners all preferred integer over Fourier; Fourier adds nothing for trees since splits don't care about distance), plus `days_in_month`, `n_business_days`, `n_public_holidays`, `has_black_friday`, `days_to_next_SA_holiday`, `school_holiday_days`, and `days_to_payday`. The SA calendar is critical — **November–January is a 25.7% downturn, not an uplift**, driven by the 42–49 day payday gap, Day of Reconciliation, Christmas/Day of Goodwill, and New Year. Encode temporal distances (days-to/days-since) not just flags — Rossmann 2nd-place (Shahbazi) showed these beat raw one-hots.

## Validation, hyperparameters, and ensembling

**Validation is the highest-leverage design decision.** Because the test set = same customers at a future time, GroupKFold-by-customer is wrong (it leaks temporal info) and random KFold is disastrous (certain Kaggle postmortems cite this as the single most common forecasting mistake). Use a **Nov 2014–Jan 2015 calendar-aligned proxy holdout** plus three rolling-origin folds with cutoffs at T-3, T-2, T-1 (validation targets = Aug–Oct 2015, Jul–Sep 2015, Jun–Aug 2015). **All lag, rolling, target-encoding, and scaler statistics must be recomputed per fold** using only pre-fold data. Purge overlapping target windows: a training row with anchor `t` must not share any calendar month with any validation fold's target window (equivalently, training and validation must have disjoint `[t+1, t+3]` intervals with ≥ 3-month gap). The M5 (Matthias Anderer: "last five 28-day windows"), Favorita (ceshine: "validation consistent with leaderboard"), IEEE-CIS (Deotte: GroupKFold-by-month), and Recruit Restaurant (HaotianMXu: rolling slips) winners all used this pattern. **A CV-vs-LB gap ≤ 0.02 RMSLE is healthy; ≥ 0.05 indicates leakage or drift**; if persistent, run adversarial validation (train a binary classifier train-era vs test-era features — AUC ≈ 0.5 is safe, AUC > 0.8 means the top-importance feature is your leak).

For LightGBM hyperparameters, two starting configs:

- **Panel regime (~300K rows):** `objective='regression'`, `metric='rmse'`, `learning_rate=0.05`, `num_leaves=127`, `max_depth=-1`, `min_data_in_leaf=200`, `feature_fraction=0.8`, `bagging_fraction=0.85`, `bagging_freq=1`, `lambda_l2=1.0`, `cat_smooth=10`, `max_cat_to_onehot=4`, `n_estimators=20000` with `early_stopping(100)`.
- **Single-row regime (~12K rows):** lower to `num_leaves=31`, `max_depth=6`, `min_data_in_leaf=100`, `feature_fraction=0.7`, `lambda_l1=0.1`, `lambda_l2=1.0`, `cat_smooth=20` — heavier regularization because the model will otherwise memorize 12K rows in seconds.

Because training uses `log1p(y)`, **`metric='rmse'` in log space equals RMSLE on the raw scale** — no custom eval function needed. For Optuna HPO with TPE + MedianPruner, **60–100 trials is sufficient**; the parameters that actually move RMSLE (Bergstra & Bengio 2012) are, in descending order: `learning_rate`, `num_leaves`, `min_data_in_leaf`, `feature_fraction`, `lambda_l2`, `cat_smooth`. Use `gain` importance (not `split`, which biases toward high-cardinality features) and prune the bottom 20–40% of features after the first pass — the Home Credit winning pattern went from ~3000 features to ~600.

For **categorical handling specifically in LightGBM**: pass columns as `pd.Categorical` with categories built from `pd.api.types.union_categoricals([train[c], test[c]])` so integer codes align across sets. Pass `categorical_feature=cat_cols` to both `lgb.Dataset` and `lgb.train` to ensure consistency. `max_cat_to_onehot=4` means ≤4-level features get one-hot splits; above that LightGBM uses Fisher's sorted-bin partition that sorts categories by `sum_gradient/sum_hessian` and finds the optimal many-vs-many split. Raise `cat_smooth` to 20–50 and `min_data_per_group` to 100 for the 226 test-only cities to prevent overfitting on rare categories.

**Ensembling should compose three layers.** First, seed ensemble each objective with 5–10 seeds, **averaging in log space** (i.e., geometric mean on raw scale) — this is RMSLE-optimal by the same argument as the loss function, and delivers 2–5% RMSLE improvement per doubling of seeds with diminishing returns beyond 10. Second, diversity via **L2-on-log1p (primary, ~60% weight), Tweedie(p=1.2) on raw counts (~25%, post-hoc multiplicative calibration with scalar k\* ∈ [0.85, 0.95]), and MAE-on-log1p (~15%, targets median, robust to high-spender outliers)**. Typical OOF correlations: L2 vs Tweedie 0.96–0.98, L2 vs MAE 0.90–0.94 — MAE adds the most orthogonal signal. Third, for a further 1–3% improvement, add CatBoost (whose ordered target statistics bring the most cross-family diversity) and XGBoost, blending with SLSQP on OOF:

```python
def optimize_weights(oof_list, y_true):
    P = np.column_stack(oof_list); y_log = np.log1p(y_true)
    def loss(w): return np.sqrt(np.mean((np.log1p(np.clip(P @ w, 0, None)) - y_log)**2))
    m = P.shape[1]
    res = minimize(loss, np.full(m, 1/m), method="SLSQP", bounds=[(0,1)]*m,
                   constraints=({"type":"eq", "fun": lambda w: w.sum()-1},))
    return res.x, res.fun
```

Post-process with **clip ≥ 0** (prevent negative expm1 outputs) and **log-shift calibration** `β* = mean(log1p(y_oof) − log1p(ŷ_oof))`; apply as `expm1(log1p(ŷ) + β*)`. Typically worth 0.2–0.5% RMSLE against any systematic bias. Do not round — RMSLE is continuous.

## Score expectations and a non-negotiable anti-pattern checklist

Expected trajectory, calibrated against Recruit Restaurant (winner = 74% of best naive), Favorita (89%), Rossmann (72%), and Mercari (78%): your strongest naive baseline is the **last-3-months sum at 0.4826 RMSLE**, a 20–25% reduction is the typical top-10% ML gap, so target **RMSLE ≈ 0.36–0.39 for a well-tuned single LightGBM and 0.33–0.36 for a 3–5 model ensemble**. A first sanity-check model (LightGBM with just customer-level lag features, log1p+L2) should beat 0.4826 — if it doesn't, the pipeline is broken. Stage-wise improvements typically look like: baseline defaults → −3 to −6% from log1p+categorical; → −2 to −5% from Optuna-tuned config; → −2 to −4% from 5-seed ensemble; → −1 to −3% from L2+MAE+Tweedie diversity; → −0.5 to −2% from CatBoost addition; → −0.1 to −0.5% from log-shift calibration.

The seventeen-point pre-training sanity check every fold must pass — these correspond directly to the documented anti-patterns:

- **No post-cutoff features**: assert `panel.groupby('customer_id').ym.max() ≤ anchor_ym` for every training row; all aggregates filter on `ym ≤ anchor_ym` before computation.
- **OOF target encoding only**: never `groupby().mean()` on the full train set — always 5-fold OOF with Bayesian smoothing (`α ≈ 20`) toward the global mean, and encode using historical txn_count not the forecast target.
- **Per-anchor age, per-anchor features**: `age_at_anchor = (anchor_ym − birthdate).years` recomputed per row; no "mean_txn_all_history" static column (it contains the test window).
- **Missingness flags everywhere meaningful**: `income_missing`, `financial_data_available`, `balance_censored`, `age_gt_100_flag`, `oct_2015_anomaly`, `reclass_applied` — never silently impute high-signal missingness.
- **Canonicalization before categoricals**: `F2F → FACE_TO_FACE`, uppercase/strip all free text, build categorical dtype from `union_categoricals(train, test)`.

Additional must-haves: **keep dormant customers** (they appear in test); **never use StatementBalance at the forecast month** (not known at prediction time — this is a target-correlated leak); **treat ±R1M balance caps as NaN + flag** (right-censored, not real); **use `ReversalTypeDescription` as processing method categorical, not as a reversal indicator**; **fit RobustScaler/imputers on train only per fold**; and **run adversarial validation** as a final leak-detection pass. LightGBM is tree-invariant to monotonic scaling, so you can skip RobustScaler entirely unless you're blending with a neural network.

## Conclusion

The Nedbank competition rewards disciplined execution of a well-understood tabular forecasting recipe more than novel modeling. The mathematically correct loss (`log1p + L2`), the right target formulation (rolling anchor panel), and the right validation (rolling-origin with purging) together constitute roughly 80% of the achievable score gain; feature engineering on top-3 transaction types, recency windows, province-level geography, and forward-filled financials provides most of the rest; and a three-objective seed-bagged ensemble with log-space SLSQP weights and a final log-shift calibration closes the gap to the top of the leaderboard. Two insights are counterintuitive and worth internalizing: **individual-level seasonality is noise at 12K customers with 2–3 prior Novembers — only aggregate seasonal shape is learnable**, which is why the year-ago baseline (0.5493) loses to the recency baseline (0.4826); and **LightGBM's native categorical handling beats target encoding for the vast majority of the demographics** (cardinality ≤ 50), with OOF target encoding reserved only for ResidentialCity/Province and as a diversity trick. The single-biggest unforced error in Kaggle forecasting postmortems is random KFold — invest twice the planning time in validation design before writing a line of feature code, and the rest of the pipeline will pay dividends.
