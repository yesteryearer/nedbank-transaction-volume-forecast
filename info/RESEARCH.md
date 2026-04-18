# Building a Temporal Fusion Transformer for the Nedbank Transaction Volume Forecasting Challenge

## Executive summary — 10 highest-leverage decisions

The single most consequential decision is **problem formulation**, and the evidence across TFT literature, PyTorch Forecasting mechanics, and RMSLE theory points to **formulation D — a rolling 3-month-aggregate label with a 1-step decoder — ensembled with formulation A (monthly 3-step sum) and a LightGBM-Tweedie baseline**. Everything else (features, losses, validation) flows from that choice. The ten highest-leverage defaults are:

1. **Problem formulation.** Primary: formulation D (rolling 3-month sum as a single-step label; anchor at each historical month with ≥3 months of forward data). Ensemble partner: formulation A (monthly panel with 3-step decoder, then sum). Avoid B, C, E-standalone. Rationale: D aligns the training loss directly with the submission scale and RMSLE metric; A preserves TFT's multi-horizon-with-known-future-inputs design strength.
2. **Target transform.** `GroupNormalizer(groups=["customer_id"], transformation=dict(forward=torch.log1p, reverse=torch.expm1), center=False, method="robust")`. Pass the `(log1p, expm1)` tuple explicitly — PyTorch Forecasting's built-in `"log1p"` string uses `exp` as inverse, which is off by 1 (sktime/pytorch-forecasting #1247).
3. **Loss.** Primary `RMSE(reduction="sqrt-mean")` on log1p-transformed target (exact RMSLE surrogate because the RMSLE-optimal point is the conditional geometric mean, i.e., `exp(E[log(1+Y)|X])−1`). Do **not** apply Jensen's `exp(σ²/2)` correction — it actively harms RMSLE. Ensemble with one `TweedieLoss(p≈1.2)` TFT for diversity and a `QuantileLoss` model for intervals.
4. **Encoder length.** Use the full feasible history — `max_encoder_length≈24–30`, `min_encoder_length=2`, `max_prediction_length=3` (formulation A) or 1 (formulation D). The widely repeated "2× prediction length" rule is **folklore**: the TFT paper uses ratios of 3× to 50×, and the canonical Stallion tutorial uses 4×.
5. **Starting architecture.** `hidden_size=32`, `hidden_continuous_size=16`, `attention_head_size=2`, `lstm_layers=1`, `dropout=0.2`, `gradient_clip_val=0.1`, `batch_size=64`, `learning_rate` from `lr_find` (start 1e-3). Grow `hidden_size` only if val loss keeps improving; the TFT paper's small-noisy-panel Volatility config (hidden=160, dropout=0.3, heads=1, clip=0.01) is the directional reference if the model underfits, but this panel is small enough that overfitting is the bigger risk (issue #1218).
6. **Validation.** Time-based rolling-origin CV with 3 outer folds ending at T-3, T-2, T-1 (per M5 and IEEE-CIS winners). Build a **Nov 2014–Jan 2015 proxy holdout** mimicking the target window; recompute *all* features with cutoffs per fold to prevent temporal leakage. Random GroupKFold by customer underestimates leaderboard error for same-customers/future-time test sets.
7. **Feature engineering top 5.** (i) target lags 1/2/3/6/12 and rolling mean/std on monthly count; (ii) recency/frequency (days-since-last-txn, active-month ratio L3/L6/L12); (iii) month-of-year + Fourier(k=1,2) + SA-holiday-calendar known-future features; (iv) per-TransactionType count matrix; (v) customer-level static embeddings with fastai-rule sizing but capped (e.g., customer_id ≤32-dim).
8. **Missing / short history.** Build a complete customer×month grid with `allow_missing_timesteps=True` and `constant_fill_strategy={"y":0,...}`. Filter to `≥2` months history to avoid the GroupNormalizer NaN bug (#1321). Use `NaNLabelEncoder(add_nan=True)` on every categorical; set `add_encoder_length=True` so the model can distinguish cold-start from tenured customers.
9. **Ensembling.** 5 seeds of the primary TFT (log-space arithmetic mean), plus one Tweedie TFT and one QuantileLoss TFT, plus a LightGBM-Tweedie baseline. Weights fit on OOF by simplex-constrained RMSLE minimization. 70–90% of M5/Favorita winning gains came from exactly this pattern.
10. **Post-processing.** Clip at 0; leave as float (integer rounding hurts); fit a single multiplicative calibration constant `c*` on OOF (typically in [0.93, 1.03]) to absorb residual bias — standard Favorita/Anderer practice.

The remainder of this report documents the evidence for each claim by stage, flags folklore explicitly, and provides the concrete configuration, open questions, and bibliography.

---

## Stage 1 — EDA specific to transaction-count forecasting

### EDA artifacts that actually change modeling choices

Seven artifacts are worth the compute because each drives a specific downstream decision:

- **Active-month distribution per customer** (#months with ≥1 tx out of 34). If >30% of customers have <12 active months, you need a hurdle model, Tweedie/NB loss, or per-customer zero-inflation features rather than plain MSE.
- **Zero-inflation rate at the customer-month cell.** Default MSE is wrong above ~20% zeros; M5 winners explicitly adopted Tweedie because "data has a probability mass of zero and non-negative, highly right-skewed distribution" (Makridakis et al., *IJF* 2022).
- **Fano factor (Var/Mean of monthly counts per customer).** Banking counts typically have Fano between 3 and 20 — overdispersed. This disqualifies Poisson and argues for Negative Binomial or Tweedie.
- **Churn / dormancy survival curve.** Baseline probability that a customer transacts at all in Nov–Jan; if heavy, add an `is_likely_active` gating feature.
- **Intra-month vs inter-month variance (nested ANOVA).** If intra-month variance dominates, daily-level features (7/30/90/180-day rolling windows) outperform monthly-only aggregates.
- **ACF/PACF at monthly grain.** Lag-1 and lag-12 spikes are expected; lag-12 is only observable for customers with ≥2 Novembers (most of this dataset). Because the encoder is ≤34 months, lag-12 must be an explicit feature — attention alone is insufficient evidence-wise.
- **STL/MSTL seasonality-strength feature (Hyndman's Fs)** per customer. Unreliable as a test at 34 observations, but perfectly fine as a static real feature per Hyndman & Athanasopoulos (FPP3 §3.4).

### Short-history, dormant, and closed accounts

South African banking dormancy thresholds differ across institutions; **Nedbank's operational definition is 6 months no activity** (IOL Personal Finance), vs. 12–36 months at most peers. Engineer both a 3-month "inactive" flag and a 6-month "dormant" flag, plus `months_since_last_txn`, `longest_inactive_streak`, `active_month_ratio_L12`. These RFM features have extensive support in banking churn (De Caigny et al., *Annals of Operations Research* 2023; Óskarsdóttir et al., *Financial Innovation* 2023). **Do not drop dormant customers** — they appear in the test set; dropping them guarantees over-prediction. I could not find the share of the Nedbank test set falling into each regime — this requires an EDA pass on release.

### Banking data-quality traps

Confirm each against the Nedbank data:

- **Reversal pairs** (same |amount|, opposite sign, minutes apart, usually flagged via `TransactionType` or `TransactionBatchDescription`). Mitigation: compute `reversal_pair_count` and subtract from "organic" counts; keep the count as a separate behavioural signal.
- **Synthetic duplicates** from batch replay. Deduplicate on (customer, amount, timestamp-to-second, type).
- **Rounded / placeholder balances** (0.01, 9999, ±99999): treat as missing, not as informative.
- **BirthDate placeholders** (1900-01-01, 1753-01-01, 1970-01-01): add an `age_is_placeholder` binary rather than silently imputing.
- **AnnualGrossIncome anomalies.** Zeros/nulls are themselves predictive (students, dependants, dormant); banded values (50k/100k/250k) indicate a questionnaire band — treat as ordinal categorical, not continuous. Do **not** median-impute silently.
- **Free-text `TransactionBatchDescription`**: canonicalise (case, whitespace, punctuation) before one-hot/embedding to prevent hundreds of spurious categories.
- **Batch-posting timezone drift** — all tx at 00:00:00 on posting day for certain batch types; invalidates intra-day features for those rows.

### South African Nov–Jan seasonality

The holiday signal is unusually strong and multi-peaked. Standard Bank's public analysis confirms (a) November is spent *faster* than December, (b) most large SA employers pay mid-December (~13th) rather than 25th, and (c) the resulting 42–49-day gap to January payday drives a characteristic second-half-January dip (Standard Bank retail analytics; BusinessTech 2023).

| Date | Event | Signal in transaction counts |
|---|---|---|
| Last Friday of Nov | Black Friday / Cyber Monday | Largest single-day retail POS spike of the year in SA |
| ~13 Dec | Early December payroll | Credit-side spike + debit surge within 48h |
| 15 Dec | Public schools break up | Travel/fuel increase |
| **16 Dec** | Day of Reconciliation (bank holiday) | ATM/branch near-zero; card-present continues; batch posting moves to 17 Dec |
| 24–26 Dec | Christmas Eve / Christmas / Day of Goodwill | Peak POS 24 Dec; near-zero 25–26 Dec |
| 27–31 Dec | "Dead week" | Reduced debit orders; continued travel/fuel |
| 1 Jan | New Year's (bank holiday) | Zero posting |
| ~9–15 Jan | Schools re-open (province-dependent) | Back-to-school retail + school-fee debit spike |
| ~25 Jan | January payday | Return to normal |

Cross-check against a SA public-holidays library (`holidays` Python lib) rather than hardcoding — SA occasionally declares ad-hoc holidays (e.g., 15 Dec 2023).

---

## Stage 2 — Problem formulation (the most consequential decision)

### Ground-truth facts that bound the comparison

- TFT's native loss is **per-step quantile/pinball summed across horizon and quantiles** (Lim et al. 2021, eqs. 23–24). PyTorch Forecasting's `MultiHorizonMetric` is intrinsically per-step; **there is no built-in loss that operates on the sum of decoder outputs**. Writing a custom metric that does is possible but non-trivial.
- RMSLE is minimised by the **conditional geometric mean** of (1+Y), not the conditional arithmetic mean (Gneiting 2008; Svetunkov, *ADAM* §11.2). Equivalently, it is minimised by the median of `log(1+Y)` conditional on X. This is the single theoretical fact that drives every loss/transform choice below.
- **Direct vs recursive vs MIMO multi-step taxonomy** (Bontempi/Ben-Taieb/Atiya, arXiv 1108.3259; Ben-Taieb & Hyndman 2012): direct strategies are unbiased for the target statistic at the price of higher variance; MIMO (what TFT does natively) sits between direct and recursive. For *single-aggregate* targets, direct is the theoretical match.
- **I found no public Zindi writeup** for the Nedbank Transaction Volume Forecasting Challenge at the time of research, and no Kaggle winner with the exact shape "single aggregated count for one fixed future window scored on RMSLE." The closest public analogues are **Santander Value Prediction** (single-row log1p RMSLE regression, won by a data leak + LightGBM) and **Acquire Valued Shoppers** (aggregated-window binary target, won by LR/GBM ensembles). Both were dominated by tree-based models, which is moderate evidence that a standalone deep model may underperform a strong GBM baseline on this metric/shape — so a GBM partner is non-negotiable.

### Comparative table of formulations

| Dimension | (A) Monthly, 3-step sum | (B) Weekly, 13-step sum | (C) Daily, 92-step | (D) Rolling 3m-target, 1-step | (E) TFT encoder → GBM | (F) A + GBM calibrator |
|---|---|---|---|---|---|---|
| **Label at training** | 3-vector (y_Nov,y_Dec,y_Jan); submission = sum | 13-vector of ISO-week counts; sum | ~92-vector daily counts; sum | Scalar `sum_{s∈(t,t+3m]} count_s` at each historical anchor t | None (TFT pretrained auto-regressively); GBM on `next_3m_txn_count` directly | (A)'s forecasts fed into `g(Σ ŷ_m, features) → y` |
| **Known-future covariates** | Per month: month-of-year, SA holidays, days-in-month, paydays, SARB rate | Per week: weekly holiday count, end-of-month flag | Per day: rich calendar, holidays, BF, school, payday | **Only window-level static future features** (loses TFT's per-step known-future strength) | Same calendar features consumed by GBM | (A)'s decoder features + calibrator window-stats |
| **RMSLE alignment** | **Indirect**: per-step MSE on log1p ≠ RMSLE on the sum (Jensen + correlated residuals; see §theory) | Worse than A (13 correlated residuals) | Worst (~92 noisy steps, zero-inflation dominates loss) | **Most direct**: log1p+MSE is literally RMSLE on the submitted quantity | Direct (GBM objective = RMSLE surrogate) | Direct at the calibrator step; A is upstream noise |
| **Short / absent history** | `min_encoder_length=1` handles cold-start; 0-fill new months | Much more zero-inflation | Extreme zero-inflation; ~90% of cells 0 for many customers | Limited rolling labels for cold customers; static encoder + demographics carry the load | GBM on statics is robust | Robust if A is robust |
| **Competition evidence** | Common pattern in M5/Favorita but metric is per-step there, not summed | Rare | Favorita 1st/5th used daily, but only 16-day horizon | Closest to the "direct" strategy (Ben-Taieb 2014); Rossmann/Acquire Valued Shoppers precedents | Instacart 2nd place and similar encoder-→-head hybrids | Hierarchical reconciliation literature (Hyndman MinT); supply-chain folklore |
| **PF implementation** | Easy (~293k cells) | Moderate (~1.2M rows) | Hard (8.4M rows; 92-step decoder stresses memory and masking) | Data-prep effort (materialise rolling labels; anchors limited to Jul-2015); model effort trivial | Two-phase pipeline; pool decoder_output via `predict(return_x=True, mode="raw")` | Two-phase standard stacking |
| **Expected RMSLE quality** | Decent baseline; log-vs-linear bias on the sum | Likely worse than A | Likely poor | Strong candidate; metric-aligned | Highest ceiling when head can directly optimise RMSLE/Tweedie | Often 1–3% improvement over A |

### Theoretical argument: why per-step log1p MSE ≠ RMSLE on the sum

Let `e_m = log(1+ŷ_m) − log(1+y_m)` and `r_i = log(1+Σ ŷ_{i,m}) − log(1+Σ y_{i,m})`. A first-order Taylor expansion around the true `y_m` gives

`Var(r) ≈ Σ w_m² Var(e_m) + 2 Σ_{m<n} w_m w_n Cov(e_m, e_n),  with  w_m = (1+y_m)/(1+Σ y_n).`

When monthly residuals are **positively correlated** — very likely, because a customer's seasonal level shifts together across Nov/Dec/Jan — the cross-covariance term is positive, so RMSLE on the sum **exceeds** the average per-step log-MSE. Formulation A therefore systematically mis-measures its own training objective against RMSLE; formulation D avoids the issue entirely.

### Jensen / log-transform bias — and why you should NOT correct

If you train on `Z = log(1+Y)` and submit `exp(Ẑ) − 1`, you are predicting the conditional geometric mean of (1+Y), which is the RMSLE optimum. Applying the standard `exp(Ẑ + σ̂²/2) − 1` correction converts your prediction to the conditional arithmetic mean — the *wrong* functional for RMSLE. This is a folk error that costs leaderboard positions. Only Jensen-correct if your training loss targeted the mean (Tweedie, Poisson, NegativeBinomial) and you want a mean-ish point estimate; even then, prefer **Duan's smearing estimator** (Duan 1983, JASA 78:605–610) or an **empirical multiplicative calibration** `c* = argmin_c RMSLE(c·ŷ, y)` over a held-out window.

### Optimal quantile for RMSLE

Quantiles are equivariant under monotone transforms. Predicting the **median** (q=0.5) **in log-space** is identical to predicting the q=0.5 quantile of (1+Y) on the original scale, and under a log-normal approximation that is exp(μ)−1 — the RMSLE optimum. So `QuantileLoss([...,0.5,...])` on log1p-transformed target is equivalent to MSE on log1p for the point forecast and gives intervals for free.

### Ranked recommendation

**1st — (D) rolling 3m-target with 1-step decoder, ensembled with (E)-style GBM head.** Direct alignment with the scored statistic; large effective training set (~10k customers × ~10 anchor months ≈ 80k rows); full 34-month history still consumed in the encoder. Mitigate the loss of per-step known-future inputs by encoding window-level future descriptors (#holidays in window, weekday counts, season id) as **static reals**.

**2nd — (F) hybrid: monthly TFT (A) + linear/GBM calibrator.** Plays to TFT's designed strength (multi-horizon + known future), empirically absorbs the sum-vs-step misalignment. Runs on top of any A with negligible extra cost.

**3rd — (A) monthly TFT with a custom sum-aware loss** (subclass `MultiHorizonMetric` so `loss = (log1p(Σ ŷ) − log1p(Σ y))²`). High effort, dominates (D) in theory (richer supervision), but less evidence from the wild.

**Do not prioritise** (B) weekly (more variance, zero-inflation, no theoretical advantage), (C) daily (architectural mismatch — 92-step decoder collapses to near-zero predictions, DeepAR pathology per Salinas et al. 2020), or (E) standalone (no good pretraining objective; encoder representations are weak without rich auto-regressive structure). E is best as the head of D or F.

---

## Stage 3 — Feature engineering

### Demographic fields ranked by predictive power

From De Caigny et al. 2023, Óskarsdóttir et al. 2023, Keramati et al. 2016, and the Cheng Guo / Guo & Berkhahn entity-embedding line: **Age/BirthDate** and **Tenure** are consistently top-5 in banking behaviour models; **OccupationCategory/EmploymentStatus** shows 5–10× differences in monthly tx counts across levels; **AnnualGrossIncome (banded)** is moderate but confounded with Occupation; **ResidentialProvinceName** is moderate with an urban premium (Gauteng/WC); **MaritalStatus, Gender, HomeLanguageCode, EducationLevel, IndustryCategory, ResidentialCityName** are weaker main effects or redundant, but useful as embeddings that interact with temporal features. **Caveat:** banking-churn papers reporting >99% test accuracy almost certainly leak via account-closure-date features; trust feature rankings from them but not magnitudes.

### High-cardinality handling

The **fastai rule** `emb_dim = min(600, round(1.6·n^0.56))` is implemented in PyTorch Forecasting's `get_embedding_size`. It over-allocates for small cardinality (month=12→7) and under-allocates for very high cardinality. For ~11,944 customer IDs the rule gives ~110 — too large relative to the data volume; cap at 32: `embedding_sizes={"customer_id": (11944, 32)}`. Group rare levels (<0.5% frequency) into `_rare_` before the embedding layer — standard practice from Guo & Berkhahn and IEEE-CIS 1st (Deotte). Pre-initialization of embeddings from target-encoded means is **folklore with no strong evidence** — Yandex Research's tabular-DL benchmarks (Gorishniy et al. NeurIPS 2022) and Rossmann all use random init. If you want the target signal, add the target-encoded column as a real feature (fit strictly out-of-fold).

### Past covariates to engineer (by ROI)

High-value: target itself lagged; `active_day_share_month`; `debit_count`, `credit_count`, `log(debit/credit_ratio)`; `amount_abs_sum`, `amount_signed_sum`, `amount_mean`, `amount_std`; per-TransactionType counts (13 cols); `inter_transaction_gap_mean/std`; `days_since_last_txn` at month-end; rolling counts over 7/30/90/180/365-day windows. Medium: TransactionType Shannon entropy; reversal count/net; end-of-period StatementBalance + MoM delta; per-TransactionBatchDescription counts; y_{t-12} for customers with ≥13 months. Low/risky: min/max amounts (outlier-dominated), higher moments (variance at low N), raw median (redundant with mean after log).

### Financial snapshots (NetInterestIncome / NetInterestRevenue by product)

Keep three product-level series *and* an aggregate; attention and VSN handle redundancy well. Compute levels and MoM deltas. For customers with a product missing, fill with zero **and** add a `has_product_X` binary so the model distinguishes "zero because no product" from "zero because no activity."

### Transformations for heavy-tailed monetary features

| Transform | When to use | Evidence |
|---|---|---|
| `sign(x)·log1p(|x|)` | Default for ± amounts | Ubiquitous M5/Favorita winners |
| **Rank-gauss** | Preferred for neural nets specifically | Jahrer, Porto Seguro 1st; rapids cuDF impl |
| `EncoderNormalizer` / `GroupNormalizer` | Per-sequence/per-group scaling, library default | PyTorch Forecasting Stallion tutorial |
| `log1p` target | Exact RMSLE alignment | RMSLE definition; Favorita 1st |

Recommend **rank-gauss for continuous monetary features** (fit on train only, cache the mapping) and **log1p for the target** through `GroupNormalizer` with explicit `(log1p, expm1)` tuple.

### Known-future covariates for the decoder

Month of year (categorical), `month_sin`/`month_cos` (k=1,2 Fourier), `days_in_month`, `n_weekdays`/`n_saturdays`/`n_sundays`, `n_public_holidays_in_month` (SA calendar), `is_decemberish_month`, `n_payday_days_in_month`, `has_black_friday`, `school_holiday_days_count`, `relative_time_idx`. With only 1–2 annual cycles observed, **attention cannot robustly infer 12-month periodicity from `time_idx` alone** — Darts' TFT examples explicitly add cyclic month encoders for this reason. **Add Fourier; don't skip.**

### Lag and rolling-window choice

The M5 and Favorita evidence base converges on: windows {7, 14, 28/30, 60, 90, 180, 365} days and monthly lags {1, 2, 3, 6, 12}. At monthly grain for Nedbank, use lags {1,2,3,6,12} and rolling (mean, std, count, n_active_days, days_since_last) over {3, 6, 12} months on top of the daily-window aggregates.

### Missing values in PyTorch Forecasting `TimeSeriesDataSet`

The library is strict — verified from the FAQ and the error message text:
- `allow_missing_timesteps=True` fills only missing **rows** in the time grid, not NaN values in columns.
- NaN inside columns raises `ValueError("NA values are not allowed. allow_missing_timesteps refers to missing rows, not to missing values")`. Pre-fill before creating the dataset.
- Categorical NaN → use `NaNLabelEncoder(add_nan=True)`.
- Continuous NaN → median-fill + add a `_was_missing` binary.
- Known-future covariates must have values for the entire horizon.

Practical recipe: build a complete customer×month grid, 0-fill the target and observed features, `allow_missing_timesteps=True` with `constant_fill_strategy={"y":0,...}`, `NaNLabelEncoder(add_nan=True)` for every static categorical.

### Feature-lift shortlist (ranked by expected lift)

| # | Feature | Expected lift | Primary evidence |
|---|---|---|---|
| 1 | Target lags {1,2,3,6,12} + rolling mean/std on monthly count | Very high | M5 1st (Tweedie LGBM with lag+rolling); Favorita top-5 |
| 2 | Days-since-last-txn + active-month-ratio L3/L6/L12 | High | De Caigny et al. 2023; Óskarsdóttir et al. 2023 |
| 3 | Month-of-year categorical + Fourier(k=1,2) | High | TFT paper ablation; Darts TFT examples |
| 4 | Static demographics as TFT embeddings (Occupation, Age, Income band) | Medium-high | Guo & Berkhahn 2016; De Caigny et al. 2023 |
| 5 | Per-TransactionType monthly counts (13 cols) | Medium-high | Mirrors M5 store-dept cross-learning |
| 6 | SA holiday calendar features (Black Friday flag, holiday count, school days) | Medium-high for target window | Standard Bank payday analysis; SA holidays lib |
| 7 | log(debit/credit ratio) + TransactionType entropy | Medium | Keramati et al. 2016 |
| 8 | End-of-period StatementBalance + MoM delta (per product) | Medium | RFM+B extensions in banking |
| 9 | Inter-transaction gap mean/std | Low-medium | Novel; cheap |
| 10 | Rank-gauss on amount features | Low-medium (1–3%) | Jahrer Porto Seguro 1st |

### Anti-patterns (documented failure modes)

- Including post-cutoff data in encoder features (temporal leak into decoder).
- Target-encoding without out-of-fold splits (≥5% CV-LB gap in IEEE-CIS).
- Customer-level summary stats computed over *full* 34 months as a static real when the encoder ends mid-history (peeks forward).
- Age/Tenure computed at "today" instead of per time step.
- Median-imputing AnnualGrossIncome without a missingness flag (obscures the informative "no income on file" subgroup).
- Dropping dormant customers before training (they reappear at test time).
- StatementBalance at the forecast month (not known at forecast time).
- Including reversal transactions in the target count.
- Un-canonicalised free-text fields → embedding collapse.
- BirthDate=1900-01-01 → age=115 as a continuous feature (placeholder signal lost).
- Country-level holiday calendars missing SA ad-hoc holidays.

---

## Stage 4 — Target and input transformations

### Three target options compared

**(i) log1p(y) + MSE loss** — targets the conditional geometric mean of (1+Y), i.e., the RMSLE optimum. Standard Kaggle recipe (Favorita, Santander, Rossmann, Recruit Restaurant). Caveat: PyTorch Forecasting's built-in `transformation="log1p"` uses `exp` as inverse, not `expm1` (issue #1247); pass `dict(forward=torch.log1p, reverse=torch.expm1)`.

**(ii) Direct `y` with RMSLELoss** — `RMSLELoss` is *not* a first-class class in PyTorch Forecasting. Either subclass `MultiHorizonMetric` with `(log1p(pred)−log1p(target))²` (and `clip(pred, min=-1+ε)` to prevent NaN) or use option (i), which is mathematically identical.

**(iii) Tweedie / Poisson / NegativeBinomial** — target the conditional mean, not the RMSLE optimum. Tweedie (p∈(1.1, 1.3)) is the zero-inflated-sales winner (4 of 5 M5 top teams used Tweedie LightGBM; Christophe Nicault found p=1.1–1.2 best across stores). Poisson under-fits over-dispersed banking counts. NegativeBinomialDistributionLoss is best-in-class for overdispersed counts but **incompatible with GroupNormalizer `center=True`** (#1208) — use `center=False` and `transformation="log1p"`; predict the median via `to_quantiles([0.5])` to align with RMSLE.

**Recommendation.** Primary: (i) `log1p + RMSE`. Secondary ensemble members: `TweedieLoss(p=1.2)` and `QuantileLoss` on log1p. Avoid Poisson and uncalibrated mean-targeting losses.

### GroupNormalizer: per-entity vs global

Per-customer scaling is necessary for heterogeneous panels — DeepAR's mean-scaling was empirically essential (Salinas et al. 2020); the Stallion tutorial's default is `GroupNormalizer` over (agency, sku). But per-customer statistics become unreliable at <3 months of history. Best compromise for Nedbank: `GroupNormalizer(groups=["customer_id"], transformation=dict(forward=torch.log1p, reverse=torch.expm1), center=True, method="robust")` for warm customers and a fallback to an income-band- or segment-level group for short-history ones. Remember: if you switch to NegativeBinomial downstream, you must set `center=False`.

### Robust vs standard scaler for amounts/balances

Standard scaling is dominated by power-law outliers (a single R10M corporate transfer = 100σ). Use `RobustScaler` (median/IQR) after a signed-log transform: `sign(x)·log1p(|x|)` then robust-scale. This is standard in fraud/AML pipelines (Pozzolo et al. 2018).

### Embedding sizing

Use the fastai rule as a starting point, then cap aggressively: customer_id to 32-dim (not 110), ResidentialCityName to 35–70. Low-cardinality fields (Gender=2, Province=9, OccupationCategory=19) use the rule directly. Random initialization + sufficient data beats target-encoded initialization in every published tabular-DL benchmark I found.

---

## Stage 5 — TFT architecture and hyperparameters

### Paper-reported optimal hyperparameters (Lim et al. 2021, Table 1)

| Param | Electricity | Traffic | Retail | Volatility |
|---|---|---|---|---|
| # entities | 370 | 440 | 130k | 41 |
| Encoder length k | 168 | 168 | 90 | 252 |
| Horizon τ | 24 | 24 | 30 | 5 |
| Dropout | 0.1 | 0.3 | 0.1 | 0.3 |
| Hidden size | 160 | 320 | 240 | 160 |
| # Heads | 4 | 4 | 4 | 1 |
| Batch | 64 | 128 | 128 | 64 |
| LR | 1e-3 | 1e-3 | 1e-3 | 1e-2 |
| Max grad norm | 0.01 | 100 | 100 | 0.01 |
| LSTM layers | 1 | 1 | 1 | 1 |

Optimizer was Adam with max-gradient-norm clipping. Search space: state size {10…320}, dropout {0.1…0.9}, batch {64,128,256}, LR {1e-4, 1e-3, 1e-2}, max grad norm {0.01, 1, 100}, heads {1, 4}. The **Volatility** config (small, noisy: 41 entities, high dropout 0.3, 1 head, aggressive clip 0.01) is the closest directional reference for small noisy panels like Nedbank.

### Sensitivity ranking (evidenced)

1. `learning_rate` — always; use `lr_find`.
2. `hidden_size` — docstring calls it the "main hyperparameter" (range 8–512).
3. `gradient_clip_val` — paper grid spans 0.01–100 across datasets; high sensitivity.
4. `dropout` — paper picks 0.1 or 0.3 per dataset.
5. `hidden_continuous_size` — constrained ≤ hidden_size.
6. `attention_head_size` — 1 for very small/noisy, 4 for richer data.
7. `lstm_layers` — docstring says "2 is mostly optimal" but **all 4 paper experiments use 1**; folklore-vs-paper mismatch.
8. `batch_size` — secondary.

### Recommended starting config for Nedbank

`hidden_size=32`, `hidden_continuous_size=16`, `attention_head_size=2`, `lstm_layers=1`, `dropout=0.2`, `batch_size=64`, `gradient_clip_val=0.1`, `learning_rate` from `lr_find` (≈1e-3). These sit between the Stallion tutorial's 20k-sample config (hidden=8–16) and Volatility's small-noisy config (hidden=160, dropout=0.3). Grow `hidden_size` only if validation loss continues improving. Issue #1218 documents easy overfitting on small-entity panels above roughly `hidden_size>64`.

### Heterogeneous history lengths

`min_encoder_length=2` (avoid NaN bug #1321 triggered at length 1), `allow_missing_timesteps=True`, `add_encoder_length=True` so VSN can distinguish cold-start from tenured, `add_relative_time_idx=True`. Warning: #864 reports `min_encoder_length ≠ max_encoder_length` sometimes emits samples exceeding the max bound; verify on current version.

---

## Stage 6 — Encoder and decoder length

The "`max_encoder_length ≈ 2 × max_prediction_length`" rule is **folklore**, not in the TFT paper. The paper ratios are 3× (Retail), 7× (Electricity, Traffic), and 50× (Volatility); Stallion uses 4×. With 34 months of history and a 3-month horizon (formulation A) or 1-month (formulation D), use `max_encoder_length=24–30, min_encoder_length=2, max_prediction_length=3 or 1`. Rolling-origin sampling is **native to `TimeSeriesDataSet` when `predict_mode=False`**: every valid `(encoder_start, decoder_start)` pair becomes a sample, yielding ~70k training samples per epoch without code changes. This dominates "more epochs" as a regularizer. Pitfall #1202: end-of-series samples where the decoder would shrink are *not* emitted — plan accordingly.

---

## Stage 7 — Training procedure

### Loss (evidence summary)

| Loss | RMSLE-aligned? | Zero-inflation friendly? | Notable |
|---|---|---|---|
| MSE on log1p (via GroupNormalizer + RMSE) | **Yes** (exact surrogate) | Moderate | Favorita, Santander, Recruit standard |
| Custom RMSLELoss module | Yes | Moderate | Requires clipping; redundant with log1p+RMSE |
| QuantileLoss@0.5 on log1p | Yes | OK unless >50% zeros | PF TFT default; gives intervals |
| TweedieLoss(p=1.1–1.3) | Mean-target; needs calibration | Best in class | M5 1st/2nd/3rd/4th |
| PoissonLoss | Mean-target; needs calibration | Assumes equi-dispersion (false for banking) | PF native |
| NegativeBinomialDistributionLoss | Mean-target; predict median via quantile | Best for overdispersed | PF native; requires `center=False` |

**Final recommendation (reiterated):** `RMSE()` loss with `GroupNormalizer(..., transformation=dict(forward=torch.log1p, reverse=torch.expm1), center=False, method="robust")` as primary; ensemble with one TweedieLoss TFT and one QuantileLoss TFT.

### Optimizer

`Ranger` was the default in pytorch-forecasting <1.2; `adam` is default from 1.2+. Both work. Use `lr_find` — it is the officially recommended workflow and is implemented as part of the `Tuner` API. Warmup isn't shipped by default; `reduce_on_plateau_patience=4` gives plateau-based decay. Warning #659: `ReduceLROnPlateau` needs validation metrics to exist before its first step; ensure `val_dataloaders` is provided and validation frequency is below patience.

### Regularisation defaults

Dropout 0.1–0.3 (start 0.2); weight decay 0 (Ranger/Adam default, 1e-4 optional); gradient clipping 0.05–0.1 (0.01 only if still diverging). Use Early stopping `monitor="val_loss", patience=10, min_delta=1e-4`. With rolling-origin expansion yielding ~70k samples, 20–40 epochs is typical.

---

## Stage 8 — Validation strategy

Nedbank's test set is the *same* ~12k customers at a future 3 months, so the dominant generalization gap is **temporal, not inter-customer**. Random GroupKFold by customer under-estimates leaderboard error — IEEE-CIS 1st (Chris Deotte) used **GroupKFold by month**, matching private LB within ~0.002 AUC. Favorita winners used 1–15 Aug 2017 as a time block; M5 winners used rolling 28-day back-tests.

**Recommended protocol:**

1. Cutoffs `T_final = 2015-10-31`, validation cutoffs `T_v1 = 2014-10-31` (proxy Nov 14–Jan 15), `T_v2 = 2015-07-31`, `T_v3 = 2015-04-30`.
2. **Rebuild all features three times**, one per cutoff. No lag, rolling window, target-encoding, or static snapshot may use data after its cutoff. Cache each feature set separately.
3. Out-of-fold target encoding for high-cardinality fields (`ResidentialCityName`), 5-fold GroupKFold on customer_id, fit only within the encoder-window data.
4. Build `TimeSeriesDataSet`: `time_idx`, `group_ids=["customer_id"]`, `allow_missing_timesteps=True`, `constant_fill_strategy={"y":0,...}`, static categoricals with `NaNLabelEncoder(add_nan=True)`, known-future calendar + SA holidays, observed tx aggregates, `target_normalizer=GroupNormalizer(..., transformation=(log1p, expm1), center=False)`.
5. Train TFT per outer fold, early-stop on fold val RMSLE, save weights.
6. Score each fold on the actual 3-month aggregate (sum predictions for formulation A; direct for D).
7. CV score = mean RMSLE (primary) + std (stability). If σ/μ > 0.10, simplify.
8. Track CV-vs-LB gap after each submission. <0.02 RMSLE = sound; >0.05 = leakage → audit feature cutoffs first.
9. Final model: retrain on all data up to `T_final` with hyperparameters fixed from CV. Never tune on public LB.
10. Ensemble 3–5 seeds of final TFT + LightGBM-Tweedie. Equal-weighted mean matched tuned stacks in M5.

**Proxy label pitfalls.** Population composition differs (some customers active in Nov 14 but not Nov 15); do not filter training to "active" only. Static snapshots dated end of 2015 leak into the 2014 proxy — use earliest available snapshot. Macro/SARB rate differences are irreducible.

---

## Stage 9 — Hyperparameter optimization

PyTorch Forecasting ships `optimize_hyperparameters` using Optuna's default TPE sampler, integrated with `PyTorchLightningPruningCallback`. Default search space: `hidden_size_range=(16, 265), hidden_continuous_size_range=(8, 64), attention_head_size_range=(1, 4), dropout_range=(0.1, 0.3), learning_rate_range=(1e-5, 1.0), gradient_clip_val_range=(0.01, 100.0)`. Stallion tutorial uses `n_trials=200, max_epochs=50, limit_train_batches=30, use_learning_rate_finder=False`. Trial runtime with `limit_train_batches=30` is single-digit minutes on GPU.

No published head-to-head for TFT HPO was found. General ML HPO evidence: ASHA/HyperBand dominates TPE when trials are cheap and early signals predictive; TPE better when trials are expensive. TFT trials are expensive, so the built-in TPE+MedianPruner is reasonable. Known pitfall (#736): MedianPruner is too aggressive by default, pruning at epoch 1 — pass a custom `HyperbandPruner`. Pitfall #1302: `optimize_hyperparameters` does not return best-trial checkpoint; reload manually from `model_path`.

Hyperparameters worth tuning: `learning_rate`, `hidden_size`, `dropout`, `gradient_clip_val`. Fix at defaults: `lstm_layers=1`, `attention_head_size=2–4`, `hidden_continuous_size=hidden_size/2`. TFT paper ablations (Fig. 3) show the **self-attention layer, sequence-to-sequence locality, variable selection, and gating** components each contribute 2–20% P90 on their respective datasets; do not ablate them.

---

## Stage 10 — Post-processing, ensembling, and calibration

### Post-processing checklist (ranked)

1. `ŷ ← max(ŷ, 0)`. Mandatory (RMSLE undefined at ≤−1).
2. **Empirical multiplicative calibration** `c* = argmin_c RMSLE(c·ŷ, y)` on OOF. Expected lift 0.5–2%. M5 Anderer's loss-multiplier grid {0.9, 0.93, 0.95, 0.97, 0.99} is the canonical pattern.
3. Leave as float. Integer-rounding hurts (RMSLE optimum is a real number, the conditional geometric mean). If forced, use banker's rounding — not `floor`.
4. Clip extreme outliers at ~99.9th percentile of training targets × 1.5.
5. Per-customer sanity (cap at historical max × 1.2 if long-dormant).

### Bias correction for log-space training

If training on log1p+MSE, **do not Jensen-correct** — you already predict the RMSLE optimum. Only correct if loss was mean-targeting (Tweedie/Poisson/NB); use Duan's smearing or — safer — the validation multiplier `c*` above. Parametric `exp(σ²/2)` assumes log-normality which is violated for zero-inflated counts.

### Seed ensembling

5–10 seeds captures ~90% of the variance-reduction gain (N-BEATS paper shows <0.5% loss at 10× smaller ensemble from 180). Aggregate via **log-space arithmetic mean** `ŷ = expm1(mean_i(log1p(ŷ_i)))` — this is the geometric mean of (1+ŷ)−1, theoretically correct for RMSLE. Median as robust alternative if any seed diverges.

### Model-level ensembling

The dominant winning pattern across M5, Favorita, and Recruit Restaurant is a **simple weighted or arithmetic mean** of 3–6 diverse base learners (LGBM-Tweedie + NN + seq2seq), each seed-stabilised. Stacking rarely beats simple blends. Recommended recipe for Nedbank:

1. 5 seeds of primary TFT (log1p+RMSE).
2. 1 TFT with TweedieLoss(p=1.2).
3. 1 TFT with QuantileLoss on log1p.
4. LightGBM-Tweedie on identical features plus pooled TFT decoder activations.
5. Simplex-constrained RMSLE minimisation on OOF to fit weights (typical solution ≈ 0.5 TFT-primary + 0.25 LGB-Tweedie + 0.15 TFT-Tweedie + 0.10 TFT-Quantile).
6. Apply `c*` calibration.
7. Submit one: the blended ensemble. Second submission slot: best-single CV model as hedge.

### Sanity baselines (expected RMSLE ranges extrapolated from analogous comps)

| Baseline | Expected RMSLE | Typical TFT lift |
|---|---|---|
| Global mean | 1.2–1.8 | 30–50% |
| Customer mean × 3 | 0.65–0.95 | 15–25% |
| Last 3 months naive | 0.55–0.85 | 10–20% |
| Year-ago same window | 0.50–0.75 | 8–15% |
| Seasonal naive + trend | 0.45–0.70 | 5–12% |
| LGBM-Tweedie basic | 0.40–0.55 | 3–8% |
| TFT best single | 0.38–0.50 | baseline |
| TFT + LGB ensemble | 0.36–0.47 | 2–5% over best single |

These are extrapolations — Nedbank's count distribution may shift the scale materially. Run the baselines first; they are the floor you must beat.

---

## Stage 11 — Interpretability and debugging

Use `best_tft.predict(val_dataloader, mode="raw", return_x=True)` and `best_tft.interpret_output(raw_predictions.output, reduction="sum")`. Extract `encoder_variables`, `decoder_variables`, `static_variables` (VSN weights) and `attention` (averaged over heads by TFT's interpretable-MHA design).

Diagnostic patterns (part evidenced, part folklore):
- **One VSN weight ≈ 1.0** — possible leakage, but benign if expected (the TFT paper's Retail example has past log-sales dominating legitimately). Interpret with domain knowledge.
- **Flat VSN weights** — underfit, or features equally uninformative; try larger hidden_size or more epochs.
- **Flat attention** — the paper explicitly shows this is correct for Volatility ("resembles a moving average"); on Nedbank monthly data you'd expect at least annual-lag importance, so flat = underfit.
- **Attention concentrated at lag-1 only** — model collapsed to naive persistence; LR too low or no structure beyond random walk.
- **Attention spike at encoder start** — encoder too short; increase `max_encoder_length`.

Documented failure modes with issue links (verify on current version):
NaN with GroupNormalizer on length-1 series (#1321) • GroupNormalizer leakage with `predict_mode=True` (#1112) • KeyError on unseen category at inference (#1345, #830) • exploding/divergent loss with MultiLoss (#542) • val_loss unavailable for ReduceLROnPlateau (#659) • `lr_find` missing-loss-tensor (#1349) • `encoder_length` > `max_encoder_length` with mixed min/max (#864) • end-of-series samples dropped with variable encoder length (#1202) • persistent overfitting despite reductions (#1218) • `optimize_hyperparameters` returns no best checkpoint (#1302) • memory blow-up with hidden=128/heads=4 (#1322) • Optuna pruner too aggressive (#736) • QuantileLoss requires 0.5 in the list (#1348) • determinism partially fails on CUDA (#401) • paper Electricity results don't exactly reproduce (#699) • TFT under-uses known-future covariates when only calendar is provided (#422) • NegativeBinomial incompatible with center=True normalization (#1208).

---

## Stage 12 — Reproducibility and engineering

### GPU memory / training time

Based on NVIDIA's DeepLearningExamples TFT benchmark, Jan Beitner's Stallion tutorial, and issue-thread anecdotes: for **Nedbank scale (10k × 34 × ~30 features, hidden=32, heads=2, batch=64)** expect <2 GB GPU memory and 5–15 s/epoch on RTX 3090/4090, 10–30 s/epoch on V100, ~3× faster on A100. Issue #1322 reports blow-up at hidden=128/heads=4 on small datasets — a warning against aggressive scaling. TFT paper's V100 Electricity run was 6 h total (52 min/epoch, 500k samples) — Nedbank is 15–30× smaller.

### TimeSeriesDataSet pitfalls

`allow_missing_timesteps=True` drastically slows index construction (FAQ). Short histories + GroupNormalizer → NaN (#1321). Unseen groups/categories at inference → KeyError (#1345, #830); fix with `NaNLabelEncoder(add_nan=True)`. `predict_mode=True` leaks future via normalizer refit (#1112). Variable-length encoder drops end-of-series samples (#1202). `target_normalizer="auto"` picks `NaNLabelEncoder` for integer targets and breaks regression (#958) — set explicitly.

### Reproducibility recipe

```python
import os, torch, pytorch_lightning as pl
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
pl.seed_everything(42, workers=True)
torch.use_deterministic_algorithms(True, warn_only=True)
trainer = pl.Trainer(deterministic=True, gradient_clip_val=0.1, ...)
```

`warn_only=True` is required because `InterpretableMultiHeadAttention` + `LayerNorm` + dropout combinations use non-deterministic CUDA kernels. In `to_dataloader`, use `num_workers=0–2` with `persistent_workers=True`. Set `drop_last=True` in the training dataloader for stable batch statistics across runs.

---

## Evidence table 1 — TFT applications in retail / customer / financial forecasting

| # | Paper / writeup | Year | Domain | Horizon | Loss | Key hparams | Notable finding | URL |
|---|---|---|---|---|---|---|---|---|
| 1 | Lim et al. — TFT (Electricity) | 2021 IJF | UCI ElectricityLoadDiagrams, 370 clients hourly | 24 h | Quantile | hidden=160, drop=0.1, enc=168, dec=24, heads=4 | ~7% P50 / 9% P90 lower vs DeepAR/ConvTrans | arxiv.org/abs/1912.09363 |
| 2 | Lim et al. — TFT (Traffic/PEMS-SF) | 2021 | 440 SF freeway sensors, hourly occupancy | 24 h | Quantile | hidden=320, drop=0.3, enc=168, dec=24, heads=4 | Attention reveals weekly seasonality | same |
| 3 | Lim et al. — TFT (Retail/Favorita) | 2021 | Grocery, per-store/item daily | 30 d | Quantile | hidden=240, drop=0.1, enc=90, dec=30, heads=4 | Rich static + known-future + observed inputs; TFT beats Seq2Seq | same |
| 4 | Lim et al. — TFT (Volatility) | 2021 | OMI realised vol, 31 indices | 5 d | Quantile | hidden=160, drop=0.3, enc=252, dec=5, heads=1 | Robust on small/noisy financial TS | same |
| 5 | Beitner — PyTorch Forecasting "Stallion" tutorial | 2020– | Stallion beer demand, 21k monthly SKU-agency rows | 6 m | QuantileLoss | hidden=16–160 (Optuna), attn=1–4, enc=60, dec=6, lr≈0.03 | Canonical small-panel reference; GroupNormalizer + log_volume | pytorch-forecasting.readthedocs.io/en/stable/tutorials/stallion.html |
| 6 | NVIDIA DeepLearningExamples TFT | 2021–2024 | UCI Electricity + PEMS | 24 h | Quantile | hidden=128, drop=0.1, enc=168, dec=24, heads=4, lr=1e-3 | Production recipe with AMP + DDP; ONNX/TensorRT | github.com/NVIDIA/DeepLearningExamples/tree/master/PyTorch/Forecasting/TFT |
| 7 | Google Vertex AI Tabular Forecasting (TFT) | 2022– | Managed retail-demand | user-defined | Quantile (MAE+pinball) | composite time-series ID, holiday regions | Productionised TFT with static + known-future | cloud.google.com/vertex-ai/docs/tabular-data/tabular-workflows/forecasting-train |
| 8 | Unit8 Darts — TFTModel | 2022– | Air Passengers + retail demos | user-defined | QuantileRegression / MSE | hidden=16, lstm_layers=1, heads=4, drop=0.1 | TFTExplainer for VSN / attention plots | unit8co.github.io/darts/generated_api/darts.models.forecasting.tft_model.html |
| 9 | Nixtla neuralforecast AutoTFT | 2023– | M4/M5 generic panel | h user | MAE/MSE/MQLoss | hidden ∈ {64,128,256}, n_head ∈ {4,8}, drop U(0.1,0.3) | Ray/Optuna HPO wrapper; competitive vs AutoNHITS | nixtlaverse.nixtla.io/neuralforecast/models.tft.html |
| 10 | Frank 2023 — TFT for Realized Volatility | 2023 | S&P 500 constituents, weekly/monthly | 1 period | MSE/Quantile | pooled sectoral training, enc=52/12, hidden≈160 | TFT beats LSTM, RF, GARCH in 2020 vol spike | iwf.rw.fau.de/files/2023/02/03_2023.pdf |
| 11 | Punati et al. 2025 — TFT weekly retail sales | 2025 | Walmart weekly, 45 stores 2010–12 | 1–5 w | Quantile 90% PI | static store ID + exog, enc=52, dec=5 | RMSE $57.9k, R²=0.9875; beats XGB/LSTM | arxiv.org/abs/2511.00552 |
| 12 | Muntinga MSc 2023 — TFT + MC-Dropout | 2023 | Picnic online-grocery SKU demand | 14 d | Quantile + MC-Dropout | hidden=160, p=0.1–0.3 at inference | MC-dropout yields calibrated intervals, reduces QL | thesis.eur.nl/pub/73012 |

**Cross-cutting patterns.** (a) Target transform: `log1p`/`log` or per-series GroupNormalizer is universal for skewed/zero-inflated targets. (b) Encoder/decoder ratios converge on 3–10× for demand, 50× for very noisy financial. (c) Hyperparameters converge: hidden 128–240, drop 0.1–0.3, heads 1–4, LR 1e-3, early stopping + gradient clipping. (d) Quantile/pinball loss dominates; TFT has no native Tweedie head — cover that gap with GroupNormalizer+log1p+RMSE. (e) Pooling across entities is the biggest lever — pool across Nedbank customers/segments.

---

## Evidence table 2 — Kaggle / Zindi winning solutions for customer-level & transaction-volume forecasting

| # | Competition | Year | Place | Architecture | Top 3 FE tricks | Validation | Loss / transform | Ensemble | Metric / score | URL |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | M5 Accuracy | 2020 | 1st YJ_STU | 220 LGBMs (per-store/cat/dept × recursive/non-recursive) | 57 sales lags/rolls, calendar+price, pool by hierarchy | 3 rolling 28-day CV folds | **Tweedie p≈1.1**; clip negatives to 0 | Equal-weighted mean of 6 variants per series | WRMSSE 0.52063 | kaggle.com/competitions/m5-forecasting-accuracy/discussion/163684 |
| 2 | M5 Accuracy | 2020 | 2nd Anderer | LGBM per-store + N-BEATS at aggregate levels | calendar+price only, N-BEATS multipliers, alignment by hierarchy | Last 4×28-day rolling | Asymmetric loss; forecasts × {0.9…0.99} | Ensemble of 5 multiplier variants | WRMSSE 0.52279 | github.com/matthiasanderer/m5-accuracy-competition |
| 3 | M5 Accuracy | 2020 | 3rd Jeon & Seong | 43 DeepAR LSTMs (24 w/ dropout + 19 w/o) | Tweedie-NLL, train on sampled data, hierarchical embeddings | 14×28-day rolling | Tweedie NLL on sampled targets | Equal mean of 43 checkpoints | WRMSSE ≈0.5244 | kaggle.com/competitions/m5-forecasting-accuracy/discussion/164599 |
| 4 | Corp. Favorita | 2018 | 1st shixw125 | LGBM + CNN+DNN + seq2seq RNN blend | Rolling mean/lag at store/item/family/class over 3–140 d, onpromotion history, zero-day flags | Last 16 days holdout, separate model per horizon | `log1p(unit_sales)`, NWRMSLE | Weighted avg of 3 families, seed-stabilised | NWRMSLE 0.506 / 0.511 | kaggle.com/code/shixw125/1st-place-nn-model-public-0-507-private-0-513 |
| 5 | Corp. Favorita | 2018 | 5th LenzDu | GBM + WaveNet-CNN + LSTM seq2seq | 200-day raw sequence to NN + hand-crafted lags for GBM, entity embeddings, per-series mean subtraction | Rolling last-16-day, seed averaging | `log1p(sales)`, NWRMSLE | Weighted blend of 3 families | top-5 of 1675 | github.com/LenzDu/Kaggle-Competition-Favorita |
| 6 | Rossmann | 2015 | 3rd Cheng Guo | Feed-forward NN with entity embeddings | Entity embeddings (store→10-D vector recovering German map), minimal hand features, log(sales) | Last ~10% time range as val | log(sales); RMSPE | Single NN | RMSPE ≈0.108 | arxiv.org/abs/1604.06737 |
| 7 | Walmart Recruiting | 2014 | 1st D. Thaler | Mean of 6 classical TS models (ARIMA, ETS, stlf+ARIMA, seasonal naive variants) + Christmas shift correction | Per-dept×store matrix, Christmas shift post-transform, holiday weighting | Hold out last year | WMAE (holidays 5×), no transform | Unweighted mean of 6 TS models | WMAE 2301.48 | kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/writeups/david-thaler-first-place-entry |
| 8 | Recruit Restaurant | 2018 | 1st team pocket | LightGBM + XGBoost + NN | Rolling visitors 7/14/28/70 d per restaurant/genre/area, reservation lead-time from hpg+air, holiday+weather | Rolling time CV | RMSLE; `log1p(visitors)`; 2.4σ outlier cap per restaurant | Simple mean of 3 | RMSLE 0.47149 | kaggle.com/competitions/recruit-restaurant-visitor-forecasting/discussion/49166 |
| 9 | Web Traffic | 2017 | 1st A. Suilin | GRU seq2seq, single global model | `log1p` target, minimal features (agent/country/site one-hot + autocorr year/quarter lags), ASGD + cuDNN GRU | COCOB optimiser, 3-seed model soup | SMAPE; `log1p` target | 3 seeds × checkpoints averaged | SMAPE 35.48 | github.com/Arturus/kaggle-web-traffic |
| 10 | Santander Value | 2018 | Top (post-leak) | LGBM on leak-imputed rows | 16-col time-series structure detected, tsne + manual stitching, greedy forward feature selection by RMSLE | CV on public LB | `log1p(value)`; RMSLE | Single LGBM post-leak | RMSLE ≈0.52 (leak) vs ~1.36 non-leak | kaggle.com/c/santander-value-prediction-challenge/discussion/63907 |
| 11 | Acquire Valued Shoppers | 2014 | Top Triskelion/MLWave | LR / GBM / VW on customer-aggregated features | Customer × {all-time, 30/60/90/180 d} aggregates, offer-match features, SQL pipelines | Time-ordered by offer date | Binary log-loss / AUC | Rank / uniform blend | AUC ≈0.628 | github.com/MLWave/kaggle_acquire-valued-shoppers-challenge |
| 12 | IEEE-CIS Fraud | 2019 | 1st FraudSquad | XGB + CatBoost + LGBM | "Magic" client UID = card1 + addr1 + (Day − D1), group-agg by UID, frequency encoding | Chronological 6-fold | AUC; no transform | Rank-blend weighted by CV | Private AUC 0.9459 | kaggle.com/competitions/ieee-fraud-detection/discussion/111284 |
| 13 | Zindi Xente Credit Scoring | 2019 | 1st–2nd | LGBM / XGB | Missed-payment counts, mean/min/max/std of amount per customer, features in/out of loan windows | Stratified KFold over customers | Log-loss; no transform | LGBM+XGB blend | — | zindi.africa/learn/meet-the-winners-of-the-xente-credit-scoring-challenge |
| 14 | Zindi Xente Fraud | 2019 | Top | LGBM + XGB | Customer-level agg (count/sum/mean/std/unique) over windows, time-since-last + rolling velocity, target encoding of provider | Time holdout + KFold | F1 / log-loss | Weighted blend | — | zindi.africa/competitions/xente-fraud-detection-challenge |

**Cross-cutting patterns.** (a) Target transform: nearly every zero-inflated/heavy-tailed target uses `log1p` or `log` on the NN side, and **LGBM with Tweedie (p≈1.1–1.2)** whenever the target is a non-negative count with zeros (4 of M5 top 5). For Nedbank this argues for Tweedie-LGBM ensembled with log1p-TFT. (b) Validation: universally **time-ordered / rolling-origin CV** with 3–14 folds aligned to horizon length; never random KFold by date. (c) FE: per-customer aggregated windows dominate — rolling mean/std/count at 7/14/28/70/180 d; entity embeddings or frequency encodings for high-cardinality IDs; calendar / promotion / holiday flags. (d) Ensembling: simple **arithmetic / rank mean** of 3–6 diverse base learners, each seed-stabilised; complex stacking rarely wins. (e) Post-processing: clip negatives to 0; per-metric multiplicative calibration (Anderer's {0.9…0.99} grid).

---

## Recommended baseline Python configuration for PyTorch Forecasting

```python
import os, torch, pytorch_lightning as pl
from pytorch_forecasting import (
    TimeSeriesDataSet, TemporalFusionTransformer,
    GroupNormalizer, NaNLabelEncoder,
)
from pytorch_forecasting.metrics import RMSE, QuantileLoss, TweedieLoss
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor
from pytorch_lightning.tuner import Tuner

# --- determinism ---
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
pl.seed_everything(42, workers=True)
torch.use_deterministic_algorithms(True, warn_only=True)

# --- dataset (formulation A — monthly 3-step, which we sum; swap max_prediction_length=1
#     and target=`next_3m_txn_count_rolling` for formulation D) ---
training = TimeSeriesDataSet(
    df_train,
    time_idx="time_idx",
    target="txn_count",
    group_ids=["customer_id"],
    min_encoder_length=2,
    max_encoder_length=24,
    min_prediction_length=3,
    max_prediction_length=3,
    static_categoricals=[
        "Gender", "MaritalStatus", "HomeLanguageCode",
        "ResidentialProvinceName", "OccupationCategory", "IndustryCategory",
        "EmploymentStatus", "EducationLevel",
        "AnnualGrossIncome_band", "age_is_placeholder",
    ],
    static_reals=["age_at_cutoff", "tenure_months"],
    time_varying_known_categoricals=[
        "month", "has_black_friday_month", "n_holidays_bucket",
    ],
    time_varying_known_reals=[
        "time_idx", "relative_time_idx",
        "month_sin_1", "month_cos_1", "month_sin_2", "month_cos_2",
        "days_in_month", "n_weekdays", "n_saturdays", "n_sundays",
        "n_payday_days", "school_holiday_days",
    ],
    time_varying_unknown_reals=[
        "txn_count",
        "active_day_share",
        "debit_count", "credit_count", "log_debit_credit_ratio",
        "amount_abs_sum", "amount_signed_sum", "amount_mean", "amount_std",
        "reversal_count",
        "end_period_balance", "balance_mom_delta",
        # per-TransactionType 13 cols
        *[f"txn_type_{i}_count" for i in range(13)],
        # rolling windows
        "roll_count_7d", "roll_count_30d", "roll_count_90d",
        "roll_count_180d", "roll_count_365d",
        "roll_mean_90d", "roll_std_90d",
        "days_since_last_txn", "active_month_ratio_l6", "active_month_ratio_l12",
        "txn_type_entropy", "inter_txn_gap_mean", "inter_txn_gap_std",
        # financial snapshots per product
        "nii_prod1", "nii_prod2", "nii_prod3", "nii_agg",
        "nir_prod1", "nir_prod2", "nir_prod3", "nir_agg",
    ],
    target_normalizer=GroupNormalizer(
        groups=["customer_id"],
        transformation=dict(forward=torch.log1p, reverse=torch.expm1),  # #1247 workaround
        center=False,
        method="robust",
    ),
    categorical_encoders={
        col: NaNLabelEncoder(add_nan=True) for col in [
            "Gender", "MaritalStatus", "HomeLanguageCode",
            "ResidentialProvinceName", "OccupationCategory", "IndustryCategory",
            "EmploymentStatus", "EducationLevel",
            "AnnualGrossIncome_band", "age_is_placeholder",
            "month", "has_black_friday_month", "n_holidays_bucket",
        ]
    },
    embedding_sizes={
        # cap customer_id aggressively vs fastai rule
        "customer_id": (11944, 32),
    },
    add_relative_time_idx=True,
    add_target_scales=True,
    add_encoder_length=True,
    allow_missing_timesteps=True,
    constant_fill_strategy={"txn_count": 0.0},
)

train_dl = training.to_dataloader(train=True, batch_size=64, num_workers=2,
                                  persistent_workers=True, drop_last=True)
val_dl   = validation.to_dataloader(train=False, batch_size=128, num_workers=2,
                                    persistent_workers=True)

tft = TemporalFusionTransformer.from_dataset(
    training,
    learning_rate=1e-3,            # overwrite with lr_find
    hidden_size=32,
    hidden_continuous_size=16,
    attention_head_size=2,
    lstm_layers=1,
    dropout=0.2,
    loss=RMSE(reduction="sqrt-mean"),   # RMSLE surrogate via log1p normalizer above
    log_interval=10,
    reduce_on_plateau_patience=4,
    optimizer="adam",
)

trainer = pl.Trainer(
    max_epochs=40,
    accelerator="gpu", devices=1, precision="16-mixed",
    gradient_clip_val=0.1,
    deterministic=True,
    callbacks=[
        EarlyStopping("val_loss", patience=10, min_delta=1e-4, mode="min"),
        LearningRateMonitor(),
    ],
)

# lr_find once before full training
Tuner(trainer).lr_find(tft, train_dl, val_dl, max_lr=1.0, min_lr=1e-6)

trainer.fit(tft, train_dl, val_dl)

# Ensemble partners (swap loss, keep everything else):
#  - TweedieLoss(p=1.2)  with GroupNormalizer(center=False, transformation=("log1p","expm1"))
#  - QuantileLoss(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
# Plus LightGBM-Tweedie(p=1.2) on the same tabularised features.
```

For **formulation D** (strongly recommended primary), set `max_prediction_length=1, min_prediction_length=1`, redefine the target as the pre-computed rolling 3-month sum, and move the calendar/holiday features into **static reals describing the forecast window** (n_holidays_in_window, n_weekdays_in_window, has_black_friday, window_id).

---

## Open questions and resolving experiments

1. **Direct (D) vs sum-of-monthly (A) head-to-head** on the proxy Nov 14–Jan 15 window. Experiment: train both under identical features and seed; compare OOF RMSLE. Theoretically D dominates; empirically could differ because A benefits from richer supervision signal per customer.
2. **Tweedie power sweep**: p ∈ {1.1, 1.2, 1.3, 1.5, 1.7}. Nicault's M5 finding that 1.1–1.2 was best store-dependent suggests Nedbank's less-zero-inflated counts may prefer slightly higher p.
3. **GroupNormalizer fallback for cold customers**: per-customer vs income-band fallback for <6-month history. Unresolved how much the cold-start RMSLE hurts without hierarchical normalizers.
4. **Validation of PF's `log1p` inverse**: run a forward-pass with known targets through `GroupNormalizer(transformation="log1p")` vs `transformation=dict(forward=log1p, reverse=expm1)` and compute RMSLE on both. The difference should be small but non-zero; quantify.
5. **Bias-correction multiplier**: grid-search `c ∈ [0.85, 1.05]` on OOF for formulation A sum; should be <1 because RMSLE wants the geometric mean below arithmetic mean.
6. **Embedding pre-init**: A/B random vs target-encoded init for `customer_id` embedding (32-dim).
7. **Encoder length**: test `max_encoder_length ∈ {12, 18, 24, 30}`. Longer may not help if seasonality is primarily annual and captured by Fourier features.
8. **Ensemble weights**: linear blend vs isotonic vs LightGBM stacker with monotonic constraint on TFT prediction.
9. **NB median vs mean point forecast**: does `NegativeBinomialDistributionLoss.to_quantiles([0.5])` beat the distribution mean for RMSLE? Theory says yes; confirm.
10. **Hierarchical reconciliation (MinT / bottom-up)**: if you produce both monthly and 3-month forecasts, does Hyndman MinT reconciliation help?
11. **Two-stage hurdle** (TFT-classifier P(active) × conditional count) vs one-stage Tweedie. Theoretically cleaner for zero-inflation; needs empirical test.
12. **Share of test set falling into short-history / dormant regimes** — unknown until the test split is inspected; may shift the balance between formulations.
13. **SA ad-hoc holidays in historical training data** — verify via the `holidays` Python library against actual Nedbank transaction-volume dips to calibrate the holiday feature.
14. **PF determinism extent on CUDA** — how much non-determinism remains after the full recipe; may require CPU fallback for final reproducible submissions.

---

## Bibliography

**Primary TFT source**
- Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). *Temporal Fusion Transformers for interpretable multi-horizon time series forecasting.* International Journal of Forecasting 37(4): 1748–1764. https://arxiv.org/abs/1912.09363 and https://www.sciencedirect.com/science/article/pii/S0169207021000637

**PyTorch Forecasting library**
- Official docs (v1.4): https://pytorch-forecasting.readthedocs.io/en/stable/
- Stallion tutorial: https://pytorch-forecasting.readthedocs.io/en/v1.4.0/tutorials/stallion.html
- TFT API: https://pytorch-forecasting.readthedocs.io/en/stable/api/pytorch_forecasting.models.temporal_fusion_transformer._tft.TemporalFusionTransformer.html
- TimeSeriesDataSet: https://pytorch-forecasting.readthedocs.io/en/stable/data.html
- FAQ: https://pytorch-forecasting.readthedocs.io/en/stable/faq.html
- Metrics source: https://pytorch-forecasting.readthedocs.io/en/stable/_modules/pytorch_forecasting/metrics/point.html
- Encoders source (log1p gotcha): https://pytorch-forecasting.readthedocs.io/en/stable/_modules/pytorch_forecasting/data/encoders.html
- `optimize_hyperparameters`: https://pytorch-forecasting.readthedocs.io/en/stable/api/pytorch_forecasting.models.temporal_fusion_transformer.tuning.optimize_hyperparameters.html
- Beitner intro: https://medium.com/data-science/introducing-pytorch-forecasting-64de99b9ef46
- Key issues: #401 (seeding), #659 (val_loss), #699 (reproduce paper), #736 (HPO pruning), #830 (unknown categories), #864 (encoder length), #1112 (normalizer leakage), #1202 (sample gaps), #1208 (NB + center), #1218 (overfitting), #1247 (log1p inverse), #1302 (HPO checkpoint), #1321 (NaN length-1), #1322 (memory), #1345 (unseen category), #1348 (QL 0.5), #1349 (lr_find), #1507 (val metric bug)

**Competition winners**
- M5 summary: Makridakis, Spiliotis, Assimakopoulos (2022), *IJF*. https://www.sciencedirect.com/science/article/pii/S0169207021001874
- M5 1st: https://www.kaggle.com/competitions/m5-forecasting-accuracy/discussion/163684
- M5 2nd (Anderer): https://github.com/matthiasanderer/m5-accuracy-competition
- M5 3rd: https://www.kaggle.com/competitions/m5-forecasting-accuracy/discussion/164599
- Christophe Nicault M5 writeup: https://www.christophenicault.com/post/m5_forecasting_accuracy/
- Favorita 1st NN: https://www.kaggle.com/code/shixw125/1st-place-nn-model-public-0-507-private-0-513
- Favorita 5th (LenzDu): https://github.com/LenzDu/Kaggle-Competition-Favorita
- Rossmann 3rd (Cheng Guo, entity embeddings): https://arxiv.org/abs/1604.06737
- Walmart Recruiting 1st: https://github.com/davidthaler/Walmart_competition_code
- Recruit Restaurant 1st: https://www.kaggle.com/competitions/recruit-restaurant-visitor-forecasting/discussion/49166
- Web Traffic 1st: https://github.com/Arturus/kaggle-web-traffic
- Santander Value leak: https://www.kaggle.com/c/santander-value-prediction-challenge/discussion/63907
- Acquire Valued Shoppers: https://github.com/MLWave/kaggle_acquire-valued-shoppers-challenge
- IEEE-CIS Fraud 1st: https://www.kaggle.com/competitions/ieee-fraud-detection/discussion/111284 and https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/
- Porto Seguro 1st (rank-gauss): https://kaggler.com/2017/12/01/winners-solution-porto-seguro.html
- Zindi Xente Credit Scoring: https://zindi.africa/learn/meet-the-winners-of-the-xente-credit-scoring-challenge
- Zindi Nedbank competition: https://zindi.africa/competitions/nedbank-transaction-volume-forecasting-challenge

**Theory and methodology**
- Gneiting, T. *Making and evaluating point forecasts* (mean/median/mode optimal predictors). https://cmps-people.ok.ubc.ca/sesterby/ties08/talks/TilmannGneiting.pdf
- Svetunkov, I. *ADAM* textbook §11.2 (RMSLE ↔ geometric mean). https://openforecast.org/adam/
- Duan, N. (1983). Smearing estimate. *JASA* 78: 605–610.
- Bontempi, G., Ben-Taieb, S., Borgne, Y.-A. L. (2013/arXiv 1108.3259). Direct vs recursive vs MIMO multi-step.
- Ben-Taieb, S., Hyndman, R. (2012). Rectify strategies for multi-step forecasting.
- Hyndman, R., Athanasopoulos, G. *Forecasting: Principles and Practice* §3.4 (STL). https://otexts.com/fpp3/
- Oreshkin, B. et al. (2019). N-BEATS. https://openreview.net/pdf?id=r1ecqn4YwB
- Salinas, D. et al. (2020). DeepAR. *IJF* 36(3): 1181–1191.
- Gorishniy, Y. et al. (2022). On embeddings for numerical features in tabular DL. NeurIPS. https://arxiv.org/abs/2203.05556
- Guo, C., Berkhahn, F. (2016). Entity embeddings of categorical variables. https://arxiv.org/abs/1604.06737
- Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes.
- Jensen gap / Taylor breakdown: https://medium.com/data-science/mind-the-jensen-gap-c54e0eb9e1b7
- Smearing retransformation summary: https://en.wikipedia.org/wiki/Smearing_retransformation
- Zero-inflated count modeling for banking: https://mcpanalytics.ai/articles/negative-binomial-regression-practical-guide-for-data-driven-decisions and UCLA ZINB https://stats.oarc.ucla.edu/r/dae/zinb/

**Banking / SA context**
- De Caigny, A. et al. (2023). *Annals of Operations Research*. https://link.springer.com/article/10.1007/s10479-023-05259-9
- Óskarsdóttir, M. et al. (2023). *Financial Innovation*. https://jfin-swufe.springeropen.com/articles/10.1186/s40854-023-00558-3
- Keramati, A. et al. (2016). *Financial Innovation*. https://link.springer.com/article/10.1186/s40854-016-0029-6
- SA public holidays: https://en.wikipedia.org/wiki/Public_holidays_in_South_Africa
- SA December payday gap: https://businesstech.co.za/news/lifestyle/803608/ and https://www.standardbank.co.za/southafrica/news-and-media/newsroom/half-of-salary-earners-have-nearly-empty-accounts-before-payday
- Nedbank dormancy policy: https://www.iol.co.za/personal-finance/my-money/money-in-dormant-accounts-can-be-claimed-at-any-time-992944

**TFT application papers and benchmarks**
- Frank (2023). Realised volatility with TFT. https://www.iwf.rw.fau.de/files/2023/02/03_2023.pdf
- Punati et al. (2025). TFT for weekly Walmart sales. https://arxiv.org/abs/2511.00552
- Muntinga (2023) MSc thesis. https://thesis.eur.nl/pub/73012
- NVIDIA TFT benchmark: https://github.com/NVIDIA/DeepLearningExamples/tree/master/PyTorch/Forecasting/TFT
- Google Vertex AI forecasting (TFT): https://cloud.google.com/vertex-ai/docs/tabular-data/tabular-workflows/forecasting-train
- Unit8 Darts TFT: https://unit8co.github.io/darts/generated_api/darts.models.forecasting.tft_model.html
- Nixtla neuralforecast AutoTFT: https://nixtlaverse.nixtla.io/neuralforecast/models.tft.html

**Flagged folklore (for clarity)**
- "max_encoder_length ≈ 2× max_prediction_length" — folklore; paper uses 3×–50×.
- "lstm_layers=2 is mostly optimal" — docstring claim; all 4 paper experiments use 1.
- "TFT overfits above hidden_size≈64 on small panels" — extrapolation from issue #1218 and Stallion; no formal threshold.
- "RMSLE penalises under-prediction more than over-prediction" — true on raw scale only; symmetric in log space.
- "Tweedie dominates for zero-inflated" — true for mean-targeting metrics (WRMSSE); not automatic for RMSLE without calibration.
- "exp(μ + σ²/2) corrects log-bias universally" — valid only under log-normal errors; actively harms RMSLE.
- "PyTorch Forecasting has a built-in RMSLE loss" — false; use log1p normalizer + RMSE or a custom subclass.
- "PF's log1p inverse is expm1" — false; it's `exp`; pass the tuple explicitly.
- "One feature dominating VSN = leakage" — context-dependent; paper's Retail example dominates legitimately.
- "Flat attention = underfit" — context-dependent; paper's Volatility has legitimately flat attention.
- "Embedding pre-init from target-encoding helps" — no published evidence for TFT or tabular DL broadly.
