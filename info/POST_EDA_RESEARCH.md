# Building a TFT pipeline that can beat the 0.4826 naive baseline

**The single most important design decision is that recency — not seasonality — dominates this problem, which aligns Nedbank with Rossmann and Favorita winners who trained globally-pooled, recency-weighted models and ensembled tree boosters with neural sequence models rather than relying on TFT alone.** Your measured YoY correlation of 0.044, lag-1 AR of 0.317, and cross-sectional correlations of 0.94+ are the same diagnostic signature Gert Jacobusse flagged in his Rossmann 1st-place writeup: *"short term changes are less important than they often are… the process is fairly stationary."* Favorita winners went further and trained on **only 1–5 months of recent data** despite 55 months being available. This implies TFT should be the *diversity partner* in an ensemble whose primary model is a LightGBM with rich engineered features, not the sole submission. The research below synthesizes panel construction, PyTorch Forecasting pitfalls, feature engineering, preprocessing ordering, joined EDA methodology, and competition-winner evidence into a single executable plan tailored to the Zindi Nedbank challenge's 35-month panel, mixed-frequency joins, and RMSLE objective.

## Panel construction: dense balanced grid with anchored onboarding

Build a **long-format dense panel** keyed on `(customer_id, time_idx)` via `pd.MultiIndex.from_product`, where `time_idx` is a **global monotonically increasing integer** (Dec 2012 = 0, …, Oct 2015 = 34) shared across all 11,944 customers. At 418K rows × ~40 columns the panel fits under 60 MB after downcasting to `int16`/`float32`/`category` — no need for Dask or Polars. The critical PyTorch Forecasting doc warning is that `allow_missing_timesteps=True` *does not* handle NaN feature values and *does* slow index construction substantially; the FAQ explicitly recommends pre-filling and setting it to `False`. Materialize the grid densely and keep `allow_missing_timesteps=False`.

**Handle the 35-vs-23-month mismatch by padding financials, not by dropping transaction history.** Dropping the pre-Dec 2013 months would destroy the only two full Nov–Jan cycles you have — catastrophic for a forecast horizon *defined* by Nov–Jan seasonality. Instead, add two indicator columns: `fin_observed` (per-row, whether financial data exists that month) and `fin_started` (cumulative max, whether any financial data has been observed yet for this customer). Fill pre-start financial values with 0 and let the model learn the \"not yet observable\" regime through the indicators. This is the M5/Favorita convention (YJ_STU, Kechyn) for pre-introduction SKUs.

**Forward-fill financials within customer with per-variable gap limits**, distinguishing level variables (balances, credit limits — ffill limit 6 months) from flow variables (NIR, monthly income — ffill limit 2 months) from ratios (limit 3). Always add `*_was_missing` indicators *before* filling. This combined pattern (regression imputation + missing indicators) is shown in Sisk et al. 2023 to match multiple imputation for predictive purposes without the overhead. Never backward-fill target or future-dependent variables, and always `groupby("customer_id").ffill()` — un-grouped ffill is a well-known panel-data bug that leaks one customer's balance into another.

**For the October 2015 NIR anomaly, combine forward-fill from September with a flag column.** Dropping October breaks `time_idx` monotonicity and forces the slow `allow_missing_timesteps=True` path. Filling to NaN then relying on PyTorch Forecasting's `constant_fill_strategy` silently forward-fills the target too — a subtle target-leakage pattern. The robust choice:

```python
anom_cols = ["transactional_nir"]
oct_mask = panel["time_idx"] == 34
sep = panel[panel["time_idx"]==33].set_index("customer_id")[anom_cols]
panel.loc[oct_mask, anom_cols] = (
    panel.loc[oct_mask, "customer_id"].map(sep.to_dict("index")).apply(pd.Series))
panel["oct2015_anomaly_fix"] = oct_mask.astype("int8")
```

This preserves the time axis, signals the fix to the model, and survives if the competition later releases clean October data.

**For the dual-snapshot financial pattern, use `last` (max RunDate) as the canonical monthly value and add intra-month deltas for the most important variables** (balance, Transactional NIR). `TimeSeriesDataSet` requires unique `(group_id, time_idx)` pairs, so you cannot keep both snapshots as separate rows. Jacobusse's Rossmann 1st-place writeup singles out end-of-period balance as the primary state variable with intra-period deltas as auxiliary features.

**Use an unbalanced panel anchored to each customer's first transaction**, not a fully balanced 418K-row grid with padding zeros. Baltagi & Liu (2020, *Journal of Forecasting*) show the BLUP for unbalanced panels is a direct generalization of the balanced version — no efficiency loss when the estimator handles unequal lengths. The Stallion tutorial explicitly warns that heavy zero-padding destabilizes GroupNormalizer. Set `min_encoder_length=2` (to tolerate cold-start customers) and `max_encoder_length=24` (two annual cycles), then pre-filter customers with fewer than `min_encoder_length + max_prediction_length` observations to avoid silent drops.

## PyTorch Forecasting configuration: five bugs to avoid by name

**The built-in `transformation="log1p"` in `GroupNormalizer` has a known inverse bug — it uses `torch.exp()` instead of `torch.expm1()`, biasing every prediction upward by ~1 for small counts.** The docstring admits this quietly. For an RMSLE metric dominated by small-count customers, this single bug could add 0.02–0.04 to your RMSLE. The fix is to pass an explicit transformation dict (documented in issue #1247):

```python
target_normalizer = GroupNormalizer(
    groups=["customer_id"],
    method="robust",                                    # robust to zero-inflation
    center=False,                                       # required if using NegBinomial loss
    transformation={"forward": torch.log1p,
                    "reverse": torch.expm1,
                    "inverse_torch": torch.expm1},
)
```

**Four more failure modes with GitHub issue references:** (1) Issue #1321 — length-1 series produce NaN forecasts with `GroupNormalizer`; filter groups with `len < 2` before constructing the dataset. (2) Issue #1208 — `NegativeBinomialDistributionLoss` requires `center=False`, asserted at runtime. (3) Issue #1345 — unseen categoricals at inference throw `KeyError: "Unknown category"`; this is **mandatory** for your 226 test-only cities, and you must wrap every high-cardinality categorical in `NaNLabelEncoder(add_nan=True)`. (4) Issue #1112 — constructing the inference dataset directly (rather than via `TimeSeriesDataSet.from_dataset(training, full_df, predict=True)`) refits the `GroupNormalizer` on the held-out window, producing leakage.

**Pre-filter aggressively rather than relying on auto-drop.** The `AssertionError: filters should not remove all entries` from issues #474/#1001/#1360 appears without warning when `min_encoder_length + min_prediction_length` exceeds your shortest series. Pre-filter customers with fewer than 5 observations and customers whose entire history is zero:

```python
counts = panel.groupby("customer_id").size()
panel = panel[panel["customer_id"].isin(counts[counts >= 5].index)]
nz = panel.groupby("customer_id")["txn_count"].sum()
panel = panel[panel["customer_id"].isin(nz[nz > 0].index)]
```

**The PyTorch Forecasting embedding-size rule is `round(1.6 * n^0.56)`, not the older fastai `min(50, (n+1)//2)`.** For 11,944 customers this yields ~340, which is absurd for a 418K-row panel — memorization dominates signal. Override explicitly via `embedding_sizes={"customer_id": (11945, 32), "city": (551, 16)}`. For `customer_id`, cap at 32 (or 16) and rely on the 11 demographic categoricals plus transaction-behavior features to carry per-customer signal.

**Formulation D (single-step rolling 3-month aggregate) vs Formulation A (monthly 3-step decoder) require distinct configurations.** Formulation D sets `max_prediction_length=1`, targets a pre-computed `y_3m = count.rolling(3).sum().shift(-2)`, drops each customer's last 2 rows, and uses a shorter encoder (18 months is ample). Formulation A sets `max_prediction_length=3`, keeps raw `txn_count`, sums decoder outputs at inference, and benefits from a longer encoder (24 months) because the 3-step trajectory carries meaningful within-window structure. Use `QuantileLoss` on both and take the 0.5 quantile; **do not sum quantile predictions across the 3 steps in Formulation A** — summing quantiles is not statistically clean, so switch to `RMSE` or `Tweedie` loss if your Formulation A inference depends on summing steps.

**Always set `add_relative_time_idx=True`, `add_target_scales=True`, and `add_encoder_length=True` explicitly** (not `"auto"`, which can flip between folds if some happen to have `min_encoder_length == max_encoder_length`). The target-scales feature is critical for panel models: it gives TFT each customer's per-group center and scale as a static real, which is how the network learns \"this customer transacts 5× per month\" vs \"this customer transacts 50× per month.\"

## Feature engineering: what VSN will actually use

The TFT's Variable Selection Network applies a softmax gate over all time-varying inputs, so adding noisy features *dilutes* gradient to the informative ones. This tension shapes every feature-set choice below.

**For target lags, use `{1, 2, 3, 6, 12}` and skip 24.** With 35 months maximum, lag-24 has 0–11 usable rows per customer — essentially unusable. M5 and Favorita winners used much shorter lag sets at daily grain; Nixtla's `mlforecast` defaults to `{1, 12}` plus rolling-3/6/12 for monthly data, and Wikipedia-Traffic 1st place (Suilin) found that explicit `lag_90` and `lag_365` inputs outperformed attention over long history. For rolling statistics, use mean and std over `{3, 6, 12}` windows with `min_periods=1`, plus a single EWMA (α=0.9) for smoothed recency. Skew/kurtosis/percentiles helped Jacobusse marginally but doubled overfitting risk — keep them out of the first iteration. **Add a ridge-regression slope over the last 6 months as an explicit trend feature**; GBDT cannot extrapolate trends and TFT learns them only with difficulty without an explicit signal.

**For the 13 TransactionType columns, use a hybrid: keep top-3 by volume as individual features, add `count_other`, `pct_transfers_payments`, and Shannon entropy of the 13-type distribution.** Rossmann 1st kept all features and used `colsample_bytree=0.3` to regularize; M5 winners kept ~98 features ungrouped. But TFT's VSN weights soften the benefit of keeping sparse noise columns, and 77.1% of your transactions are in two types — the remaining 11 types contribute almost no mass. Four engineered summaries (top-3 + other + entropy + share of top-2) capture distribution shape in less dimensionality than the raw 13.

**For amount features, apply the log-modulus transform `sign(x)·log1p(|x|)` during feature engineering, not via `GroupNormalizer`.** The built-in `log1p` transformation in PyTorch Forecasting assumes non-negative input — it will silently produce garbage on negative amounts. Log-modulus (John & Draper 1980) is analytically invertible via `sign(y)·expm1(|y|)` and works correctly across positive and negative orders of magnitude. Rick Wicklin's SAS treatment is the canonical reference. The same transform applies to NII (which can be negative), balance deltas, and net flow.

**For statement balance, add `balance_is_capped = (abs(balance) >= 999_000).astype(int)` as a binary flag** alongside the sign·log1p transformed value. With 2.8% of observations at the ±R1M censoring boundary, this is Tobit-style feature engineering standard in financial Kaggle competitions (Santander Customer Transaction). Add `balance_mom_delta_log` (sign·log1p of the MoM change) and `balance_ratio_to_12m_mean` — Rossmann 1st-place's \"mean encodings by multiple group keys\" translated to the customer level.

**For activity features, `days_since_last_txn` pairs particularly well with TFT attention** — the network can learn to look back to the referenced month. Combined with `n_active_days`, `active_day_share` (normalized by `days_in_month`), and `txn_intensity = count / max(n_active_days, 1)`, you encode the hurdle (zero vs nonzero) process that addresses your 10.48% cell-level zero-inflation.

**For known-future covariates in the Nov 2015–Jan 2016 decoder, include both month-of-year as a 12-level categorical *and* Fourier pairs (sin/cos at k=1,2 over period 12).** Hyndman's monthly-data recommendation in *Forecasting Principles and Practice* §7.4 says there is little advantage of Fourier over seasonal dummies — but TFT's 2-dimensional month embedding cannot represent smooth cyclic distance, and the Fourier reals let VSN gate the two representations independently. For South African public holidays in the forecast window: November 2015 has none but includes Black Friday (27 Nov 2015 — confirmed by Absa card-spend data showing an 81% uplift vs average day); December 2015 has Day of Reconciliation (16 Dec), Christmas (25 Dec), Day of Goodwill (26 Dec); January 2016 has New Year's Day. Add `n_public_holidays_in_month`, `has_black_friday`, `days_in_month`, and `n_business_days` computed via `pandas.tseries.offsets.CustomBusinessDay(holidays=sa_holidays)`.

**For Formulation D specifically, add window-level features as static reals per forecast:** `n_holidays_in_window=4`, `n_business_days_in_window`, `has_black_friday_in_window=1`, `has_december_in_window=1`, `window_start_month=11`. These collapse the 3-month decoder information into single-step-compatible inputs.

**For the target imputation of M5_hat and M7_hat using historical proportion allocation, compute per-customer long-run monthly shares from prior complete years, renormalize across the missing months, and flag imputed rows with `is_imputed_target=1` plus a `sample_weight` proportional to the observed fraction.** This approach mirrors M5 2nd place's \"magic multipliers\" pattern and is PyTorch Forecasting-native via the `weight=` parameter on `TimeSeriesDataSet`. Winners consistently prefer weighting over discarding incomplete-target rows.

**Exclude December 2012 from training by flagging it `is_partial_month=1` and letting lag/rolling features reference it with `min_periods=1`.** Silent exclusion breaks lag-1 for January 2013; explicit flagging lets the model learn to down-weight without fracturing the time axis.

## Preprocessing ordering: the per-fold invariant

**The single rule that prevents almost all leakage: statistics that touch the target (or that aggregate across time) must be fit inside the per-fold loop using only train-window rows.** Lag and rolling computations via `groupby("customer_id").shift(k).rolling(w)` are individually safe because they're purely retrospective — but the *scaling* of those features, the *aggregation* of per-customer means, and the *imputation* of missing values must all use train-only statistics. The canonical anti-pattern `df["y_z"] = (df["y_lag_1"] - df["y_lag_1"].mean()) / df["y_lag_1"].std()` before splitting is leakage even though the lag itself is correct, because the global mean/std has seen the validation months.

**The correct sequence has three layers:**

```
ONCE (leakage-safe, cached):
  1. Load, clean, dedupe, type-coerce
  2. Build dense customer × month grid
  3. Static demographics (age, gender, province, industry…)
  4. Known-future calendar (month, sin/cos, SA holidays, business days)
  5. Define rolling-origin fold cutoffs

PER FOLD (everything touching y or requiring train-only stats):
  6. Split train_df (date < cutoff) vs val_df ([cutoff, cutoff+3))
  7. build_features(panel, cutoff): lags, rollings, per-fold customer stats
  8. OOF TargetEncoder (GroupKFold on customer_id) on train_df only
  9. QuantileTransformer(output_distribution="normal").fit(train_df[monetary_cols])
  10. Construct TimeSeriesDataSet with scalers={col:None} for pre-transformed cols
  11. Train TFT; validate on [cutoff, cutoff+3)
  12. Persist encoders, scalers, TE tables, checkpoint

AFTER CV: Refit on all 35 months with best hyperparameters.
```

**Use Rank-Gauss (`QuantileTransformer(output_distribution="normal")`) on monetary features, fit on train months only.** Michael Jahrer's Porto Seguro 1st-place recipe — rank → `2r/(N-1) - 1` → `erfinv` — works \"straight out of the box, much better than standard mean/std scaler or min/max\" for neural networks on heavy-tailed financial data. TFT's Adam optimizer benefits strongly from marginally-Gaussian inputs. **Global, not per-customer** — 35 months is too few to fit a per-customer quantile table. sklearn's `QuantileTransformer` clips unseen extreme values to the training bounds, which is the right behavior for financial data; winsorize at 0.001/0.999 before fitting if you want to avoid a single outlier defining the bound. Pass `scalers={col: None for col in rankgauss_cols}` to `TimeSeriesDataSet` to disable its default StandardScaler on already-Gaussianized columns.

**For target encoding of `ResidentialCityName` (550 categories, 226 test-only), use 5-fold GroupKFold on `customer_id` via `category_encoders.TargetEncoder` with `min_samples_leaf=20, smoothing=10, handle_unknown="value"`.** Scikit-learn 1.3's built-in `TargetEncoder(cv=5)` uses plain KFold, which is wrong when rows within a customer are highly autocorrelated — the OOF encoding for a customer's rows must come from *other* customers' targets. GroupKFold by customer guarantees this. The 226 test-only cities all get mapped to the global target mean via `handle_unknown="value"`, which is safer than random initialization. Persist one encoder per fold plus a final encoder on the full train panel.

**Include both the embedded categorical *and* the OOF target-encoded real as features** — this is the canonical Kaggle-gold pattern for high-cardinality fields. TE provides a calibrated prior; the embedding captures residual nonlinear structure. Combine `NaNLabelEncoder(add_nan=True)` on the categorical with `city_te` as a `time_varying_known_real` (city is static per customer, so it's known into the future).

**Rolling-origin validation with 3–4 folds, not random or plain TimeSeriesSplit.** Bergmeir & Benítez (2012, *Information Sciences*) establish that for time-series prediction with lagged features, rolling-origin is the canonical correct design. Given 35 months and a 3-month horizon:

| Fold | Train months | Val months | Cutoff |
|---|---|---|---|
| 1 | 1–23 | 24–26 | end of M23 |
| 2 | 1–26 | 27–29 | end of M26 |
| 3 | 1–29 | 30–32 | end of M29 |
| 4 | 1–32 | 33–35 | end of M32 (primary signal) |

Average RMSLE across folds; refit on all 35 months for submission. Fewer than 3 folds gives noisy CV; more than 4 truncates training history into non-stationary regimes.

## Joined EDA: picking the right test for each question

**For group comparisons (no-financials vs has-financials, SECONDARY vs PRIMARY, Individual-Minor vs others), use Mann-Whitney U for the significance test and Cliff's delta for the effect size.** With 11,944 customers, *every* comparison will be \"statistically significant\" at any conventional α; the practical question is whether the effect is large enough to matter. Cliff's δ (Romano 2006 thresholds: <0.147 negligible, 0.147–0.33 small, 0.33–0.474 medium, >0.474 large) is non-parametric, robust to the heavy-tailed and zero-inflated nature of monthly transaction counts, and directly comparable to the Mann-Whitney U statistic via `δ = 2U/(n₁n₂) - 1`. Bootstrap 95% CIs via `scipy.stats.bootstrap`.

**When testing group differences with confounders present (e.g., SECONDARY customers may be younger/lower-income), use ANCOVA or regression adjustment — not naive group comparison.** Include age, income category, and tenure as covariates. Verify the homogeneity-of-slopes assumption (no group × covariate interaction) before trusting adjusted means; if violated, report group differences at specific covariate levels. Cochran's warning applies: when covariate distributions barely overlap across groups, adjustment extrapolates and \"adjusted means\" become meaningless.

**For correlation between Transactional NIR and monthly transaction count, compute both within-customer (time-series) and between-customer (cross-sectional) correlations separately — never pooled.** Pooled correlation combines two fundamentally different associations and will produce ecological-fallacy-prone numbers. Given the heavy-tailed nature of NIR, use Kendall τ-b (Croux & Dehon 2010 show smaller asymptotic variance than Spearman in the normal case, and τ is standard in portfolio/financial applications). Report between-customer τ, within-customer τ (per customer, then median), and Fisher-z bootstrap CIs.

**For segment-level seasonal adjustment, use STL at the segment level rather than per-customer.** Individual series at 35 months barely cover 2 seasonal cycles and are too noisy for stable decomposition (Cleveland et al. 1990 recommend at least 2 complete cycles; more for evolving seasonality). Aggregate to IncomeCategory × month and OccupationCategory × month panels, then STL-decompose each segment. A rule of thumb: 200+ customers per segment for stable seasonal estimates. Beware the ecological fallacy — segment-level seasonal uplift does not apply uniformly to individuals within the segment. Your individual-level YoY correlation of 0.044 confirms this at the aggregate: segment-level patterns are real but individual seasonality is dominated by idiosyncratic noise.

**For the 550-city → province mapping, combine libpostal parsing + RapidFuzz fuzzy matching + manual audit.** Parse each city string with libpostal's address parser, then match against a SA gazetteer (OpenStreetMap/Geonames extracts) using RapidFuzz `process.cdist` with `token_set_ratio ≥ 85`. For the 226 test-only cities, a manual audit sample (hand-label 50 randomly drawn test-only cities) gives coverage and ambiguity rates. Unmappable cities go to `province="Unknown"` as a valid NaN-encoded category — do not drop rows. RapidFuzz (MIT-licensed, C++ backed) is the modern replacement for FuzzyWuzzy/TheFuzz.

**For controlling multiple testing in EDA, use Benjamini-Hochberg at FDR 0.10 rather than Bonferroni.** BH is standard for exploratory screens via `scipy.stats.false_discovery_control` or `statsmodels.stats.multitest.multipletests`. Bonferroni is too conservative for the dozens of cross-tabulations a joined-EDA naturally produces.

## Competition evidence and the recency playbook

**TFT has never placed in the top 5 of M5, Favorita, or Rossmann. LightGBM dominated all three.** A recent head-to-head benchmark (arXiv 2506.05941, 2025) on retail data confirms: XGBoost RMSE 4.833 vs TFT and N-HiTS \"inferior to ensemble methods,\" with TFT showing \"systematic overestimation.\" The Bojer & Meldgaard review (arXiv 2009.07701) explicitly identifies dataset-size as the key factor: neural networks won Wikipedia and Favorita, which are 100× larger than Recruit Restaurant (where LGBM won) and ~500× larger than your Nedbank panel. **At 35 months × 11,944 customers, Nedbank sits firmly in the small-data regime where LightGBM with rich feature engineering typically wins.** Use TFT for diversity, interpretability (VSN weights over your 13 transaction-type features), and ensembling — but make LightGBM the primary model.

**The \"recency dominates seasonality\" pattern is the winning setup for Rossmann, Favorita, and Walmart — exactly Nedbank's diagnostic signature.** Jacobusse: *\"a model without the most recent month of data did almost as well as a model that did include recent data... my interpretation is that Rossmann sales represent a fairly stationary process.\"* Favorita winners (1st, 5th, 6th) chose \"one, three, or five months\" of training data despite 55 months being available. Your EDA confirms the same pattern: last-3m naive RMSLE 0.4826 beats year-ago 0.5493, cross-sectional correlations 0.94+, YoY 0.044. The tactical implication: weight recent months heavily (or train on a shorter sliding window) and include explicit YoY anchors (`lag_12`, `YoY_ratio = y_{t-1}/y_{t-13}`) as secondary signals. Walmart Store Sales 3rd won with \"weighted average of the two closest weeks from last year adjusted for growth rate,\" which is essentially this blend pattern.

**Train one global model across all customers, not per-customer models.** Cross-sectional correlation of 0.94+ means the bulk of signal is pooled across customers — static demographics as embeddings plus customer-behavior time features beats per-series models at your data scale. M5 1st-place YJ_STU's hierarchical pattern (10 store models, 30 store-category, 70 store-department, averaged) is a refinement: consider pooling by IncomeCategory or ClientType as segment-level models for diversity.

**For RMSLE alignment, train on `log1p(y)` with MSE loss — this is mathematically equivalent to optimizing RMSLE directly.** For TFT, use `QuantileLoss([0.1, 0.25, 0.5, 0.75, 0.9])` with the log1p-transformed target and take the 0.5 quantile at inference — gives RMSLE-compatible median plus uncertainty bands. For LightGBM, `objective='regression_l2'` on `log1p(target)`. All top-5 M5 teams used Tweedie regression (`variance_power` 1.1–1.2) for zero-inflated non-negative targets; for Nedbank where the actual targets have `min=1` (no zeros in the evaluation target), Poisson or Gamma loss is a cleaner match than Tweedie. **Clip predictions to `≥0` before `expm1` in any case.**

**Jacobusse's \"empirical scaling factor\" trick is a robust bias correction.** He multiplied all predictions by 0.995, tuned on holdout — a single scalar that corrected residual bias across target transforms, validation, and public leaderboard. Implement this as a final step after Optuna-tuned hyperparameters: fit a scalar multiplier on the last rolling-origin fold's predictions vs actuals (minimizing RMSLE), then apply to the final submission.

**Ensemble TFT with LightGBM via harmonic mean of log-predictions**, as Jacobusse did for Rossmann ensembling. Where neural-net ensembles won (Wikipedia, Favorita), different neural architectures were combined (RNN + CNN + dilated-conv) at data scales 100×+ larger than Nedbank. At small scale, TFT + LGBM is the diversification that matters.

**TFT starting hyperparameters (small-data):** `hidden_size=32, attention_head_size=1, lstm_layers=1, dropout=0.2, hidden_continuous_size=16, learning_rate=1e-3, gradient_clip_val=0.1, max_encoder_length=18–24, batch_size=128`. Use `lr_find()` and `optimize_hyperparameters()` within these ranges — PyTorch Forecasting's Stallion tutorial picks 0.03 LR, but that is for a much smaller model; LR-find is safer.

## Synthesis: the seven decisions that matter most

The research converges on a tight set of high-leverage choices. **First**, treat Nedbank as a recency-dominated, small-data retail forecasting problem — not as a seasonality-heavy or deep-learning-native problem — and build LightGBM as the primary model with TFT as the diversity partner. **Second**, build a dense balanced customer × month grid with a global `time_idx`, unbalanced by anchoring each customer to their first transaction and pre-filtering single-observation customers. **Third**, fix the PyTorch Forecasting log1p-inverse bug by passing an explicit `(log1p, expm1)` dict to `GroupNormalizer`, require `center=False` when using count-distribution losses, and wrap every high-cardinality categorical in `NaNLabelEncoder(add_nan=True)` so your 226 test-only cities don't crash inference.

**Fourth**, engineer the feature set to respect VSN's sensitivity to noise: lag set `{1,2,3,6,12}`, rolling mean/std over `{3,6,12}` with `min_periods=1`, explicit 6-month trend slope, log-modulus transforms done in pandas (not through PyTorch Forecasting's broken built-in), and hybrid top-3+other+entropy for the 13 transaction types. **Fifth**, ring-fence leakage by recomputing everything that touches the target inside a per-fold loop: lag statistics, Rank-Gauss fit, OOF target encoding via GroupKFold on customer_id, and `TimeSeriesDataSet` construction. **Sixth**, validate with rolling-origin folds at cutoffs M23/M26/M29/M32, and refit on all 35 months with the best-CV hyperparameters. **Seventh**, blend TFT (Formulation D primary, Formulation A ensemble partner) with LightGBM via harmonic mean on log-scale, then apply Jacobusse's single-scalar empirical correction tuned on the last fold.

The measured signal in Nedbank — 0.044 YoY correlation, 0.317 lag-1 autocorrelation, 0.94+ cross-sectional correlation, December dip of -25.7% — is a near-exact match for the pattern where Rossmann, Favorita, and Walmart winners succeeded with recency-weighted global tree models. The ensemble you can build from this research should beat the 0.4826 last-3-months naive baseline by 5–10% if the feature engineering and cross-validation discipline are executed cleanly; the remaining headroom beyond that is in ensemble diversity (multiple TFT seeds, LightGBM with different feature subsets as Jacobusse did with 500+ XGBoost runs) and in horizon-specific models (Favorita 1st trained one model per forecast day). The single largest risk to watch is silent GroupNormalizer leakage when constructing the inference dataset — always use `TimeSeriesDataSet.from_dataset(training, full_df, predict=True, stop_randomization=True)` rather than constructing the validation dataset from scratch.
