# Demographics EDA Findings — Nedbank Transaction Volume Forecasting

**Date:** 2026-04-18
**Dataset:** `demographics_clean.parquet` (11,944 rows × 17 columns)
**Purpose:** Inform all static-covariate decisions for the TFT pipeline.
**Downstream consumer:** Feature engineering and `TimeSeriesDataSet` configuration.

---

## Coverage and Integrity

**All clear — no gaps, no duplicates, no leakage.**

- 11,944 unique customers in demographics = 8,360 + 3,584 exactly. Zero overlap between train and test. Zero customers in demographics missing from either split. Zero orphan demographic rows. Zero duplicate UniqueIDs. The demographic table is a clean 1:1 join key to both splits.

**Implication:** Every customer in both train and test has a complete demographic row. No imputation of entire rows is needed. The join to the monthly panel will not drop or duplicate customers.

---

## Field-by-Field Findings

### 1. BirthDate → Age

**No nulls, no known placeholder dates, but 619 suspect ages (5.2%).**

The three common placeholder dates (1900-01-01, 1753-01-01, 1970-01-01) are absent. However, 619 customers have ages below 16 or above 100 at the reference date of Oct 2015. Given that 788 customers are classified as `Individual – Minor` in `ClientType`, some ages below 16 are legitimate — these are custodial or savings accounts opened for children. Ages above 100 (max = 125.7 years) are almost certainly data quality issues.

Age statistics for the full population: mean 53.5, median 55.5, std 17.4, IQR [44.9, 64.7]. The distribution is plausible for a South African retail banking customer base — skewed older than the general population, consistent with the economic profile needed to hold a Nedbank account.

**Modeling decisions:**

- Compute `age_at_ref = (2015-10-31 − BirthDate) / 365.25` as a static real.
- Create `age_is_suspect` binary for ages > 100 (not for < 16, since those align with `Individual – Minor`).
- For suspect ages > 100: replace `age_at_ref` with the population median (55.5) and let `age_is_suspect=1` carry the signal. Do not drop these customers.
- `age_at_ref` enters TFT as a `static_real`. No additional binning needed — the embedding layer handles non-linearity.

### 2. Gender

**Near-clean binary: M (62.8%), F (37.2%), 33 NaN (0.28%).**

No whitespace issues — repr confirms clean `'M'` and `'F'` strings. Train/test distributions are nearly identical (37.0% vs 37.5% F), confirming no gender-based domain shift.

**Modeling decisions:**

- Use `NaNLabelEncoder(add_nan=True)`. The 33 NaN become a third category.
- Enters TFT as `static_categorical`.

### 3. IncomeCategory

**8 ordered levels, 0 hard nulls, but 863 (7.2%) are "Not Disclosed / Unknown" sentinels.**

Distribution (sorted by economic rank):

| Level | Count | Share |
|---|---|---|
| No Income | 1,224 | 10.2% |
| Low Income | 2,020 | 16.9% |
| Lower-Middle Income | 126 | 1.1% |
| Middle Income | 1,680 | 14.1% |
| Upper-Middle Income | 1,589 | 13.3% |
| High Income | 1,573 | 13.2% |
| Very High Income | 2,869 | 24.0% |
| Not Disclosed / Unknown | 863 | 7.2% |

Train/test distributions match to within ±0.1pp on every level — no domain shift.

Notable: the largest single category is "Very High Income" (24%). The distribution is bimodal — clustering at the low end (No Income + Low Income = 27.1%) and the high end (High + Very High = 37.2%). "Lower-Middle Income" at 1.1% is suspiciously thin and may represent a category that was introduced or retired mid-collection.

**Modeling decisions:**

- This is the **primary income signal** — more reliable than `AnnualGrossIncome` given the latter's 6.2% null rate and extreme skew.
- Encode as `static_categorical` with `NaNLabelEncoder(add_nan=True)` (treating "Not Disclosed / Unknown" as a learned embedding, not as missing).
- Optionally also encode as an ordinal `static_real` (No Income=0 through Very High Income=6, Not Disclosed=NaN → median-impute) to give the model both ordinal and categorical access.
- "Lower-Middle Income" (126 customers) is small but not critically rare — keep as-is; the embedding will have limited learning signal but will not cause errors.

### 4. AnnualGrossIncome

**740 nulls (6.2%), 1,583 zeros, extreme right skew (max R548M, mean R1.3M, median R630K).**

This field is **not banded** — only 14.1% of non-null values are divisible by 1,000, and the top 20 most common values (after zero) are precise decimals in the R1,085–R1,195 range, each appearing only 2–3 times. This suggests actual computed or reported income, not questionnaire buckets.

The 1,583 zeros are concentrated in the "No Income" (median R0) and "Not Disclosed / Unknown" (median R0, 61.8% null) IncomeCategory groups. These zeros are informative — they represent students, dependants, retirees, or economically inactive customers — not data errors.

Cross-validation against IncomeCategory confirms monotonic ordering of medians:

| IncomeCategory | Median AGI | Null rate |
|---|---|---|
| Very High Income | R2,116,338 | 0.2% |
| High Income | R1,253,088 | 0.2% |
| Upper-Middle Income | R807,239 | 0.3% |
| Middle Income | R341,621 | 0.9% |
| Lower-Middle Income | R85,714 | 0.8% |
| Low Income | R1,183 | 0.6% |
| No Income | R0 | 13.6% |
| Not Disclosed / Unknown | R0 | 61.8% |

The extremely low "Low Income" median (R1,183/year ≈ R99/month) and the cluster of values around R1,100–R1,200 suggests this may represent a monthly rather than annual figure for some records, or a government grant amount (~R1,890/month in 2015). This warrants further investigation but is not actionable without external confirmation.

**Modeling decisions:**

- Do **not** use as a continuous `static_real` directly — the R548M max makes any linear scaling useless, and the bimodal zero/non-zero structure violates continuous-feature assumptions.
- **Option A (recommended):** Drop `AnnualGrossIncome` as a feature and rely on `IncomeCategory` as the ordinal/categorical income proxy. The two are highly correlated, and `IncomeCategory` has cleaner coverage.
- **Option B:** If retaining, apply `sign(x)·log1p(|x|)` transform, impute nulls from `IncomeCategory` group median, and add `income_is_imputed` binary. Cap at the 99.5th percentile before transform to contain the R548M outlier.
- In either case, the 1,583 zeros should **not** be treated as missing — they are a real economic signal.

### 5. LowIncomeFlag

**Binary Y/N with 48 actual NaN (0.4%). Largely redundant with IncomeCategory — but the mismatches are interesting.**

Distribution: N=8,270 (69.2%), Y=3,626 (30.4%), NaN=48 (0.4%). The `"None"` values in the raw output are actual Python `None`/NaN, not string sentinels.

Cross-tabulation reveals **imperfect alignment** with IncomeCategory:

- 1,472 of 2,020 "Low Income" are flagged Y (72.9%).
- 1,212 of 1,224 "No Income" are flagged Y (99.0%).
- 852 of 863 "Not Disclosed / Unknown" are flagged Y (98.7%).
- But: 8 "High Income" and 20 "Very High Income" customers are also flagged Y, and 536 "Low Income" customers are flagged N.

The mismatches suggest that `LowIncomeFlag` uses a different threshold or time window than `IncomeCategory`, or reflects a regulatory classification (e.g., FICA affordability assessment) rather than a purely income-based split.

**Modeling decisions:**

- **Likely drop.** The signal is almost entirely captured by `IncomeCategory`, and the 48 NaN + imperfect alignment add noise without clear lift.
- If retained, encode as `static_categorical` with `NaNLabelEncoder(add_nan=True)`.
- The mismatch customers (High Income flagged Y) are worth investigating during the joined EDA — they may be customers with high assets but low regular income (retirees, trust beneficiaries), which could correlate with unusual transaction patterns.

### 6. CustomerStatus

**Near-constant: Active Customer 99.9% (11,931), Prospect 0.1% (12), Former Customer 0.008% (1).**

This field carries effectively zero information. The 12 Prospects and 1 Former Customer are too few to learn from.

**Modeling decision:** Drop. A column with 99.9% concentration in one level contributes nothing to the TFT's variable selection network and wastes an embedding slot.

### 7. ClientType

**Dominated by Individual – Adult (86.9%), with two meaningful minority classes.**

| Level | Count | Share |
|---|---|---|
| Individual – Adult | 10,384 | 86.9% |
| Individual – Minor | 788 | 6.6% |
| Foreign Individual | 770 | 6.4% |
| Estate | 2 | 0.02% |

"Individual – Minor" (788 customers, 6.6%) is a meaningful subpopulation — these are under-18 accounts with likely distinct transaction profiles (lower volume, no debit orders, no salary credits). "Foreign Individual" (770, 6.4%) may have distinct patterns due to remittances, forex, or cross-border transactions. "Estate" (2 customers) is too rare to learn from.

**Modeling decisions:**

- Merge "Estate" into "Individual – Adult" (or into a catch-all `_rare_` level).
- Encode as `static_categorical` with `NaNLabelEncoder(add_nan=True)`.
- Cross-reference "Individual – Minor" with the `age_at_ref` < 16 subgroup during joined EDA to verify consistency.

### 8. MaritalStatus

**4 levels, 0 hard nulls, but 15.1% "Not Disclosed / Unknown" sentinels.**

| Level | Count | Share |
|---|---|---|
| Married | 6,703 | 56.1% |
| Not Married | 2,494 | 20.9% |
| Not Disclosed / Unknown | 1,803 | 15.1% |
| Previously Married | 944 | 7.9% |

Train/test distributions match closely (±0.6pp max deviation).

**Modeling decisions:**

- Encode as `static_categorical`. The 15.1% "Not Disclosed / Unknown" is too large to be treated as missing — it's a real subpopulation (likely online-onboarded customers who skipped the question). Let the embedding learn its own representation.
- Use `NaNLabelEncoder(add_nan=True)`.

### 9. OccupationCategory (18 levels)

**Extremely top-heavy: 3 levels account for 84.4% of the data. 9 levels are below 1%.**

| Level | Count | Share | Below 1%? |
|---|---|---|---|
| Management / Executive | 5,490 | 46.0% | |
| Not Economically Active | 3,200 | 26.8% | |
| Other / Unclassified | 1,391 | 11.6% | |
| Finance & Accounting | 389 | 3.3% | |
| Legal & Judiciary | 315 | 2.6% | |
| Healthcare & Medical | 284 | 2.4% | |
| Engineering & Technical | 247 | 2.1% | |
| Sales / Marketing | 171 | 1.4% | |
| Arts / Media / Sports | 128 | 1.1% | |
| Education & Academia | 117 | 1.0% | Yes |
| Primary Industries | 70 | 0.6% | Yes |
| Public Sector & Protective Services | 34 | 0.3% | Yes |
| Information Technology | 29 | 0.2% | Yes |
| Construction & Skilled Trades | 23 | 0.2% | Yes |
| Transport & Logistics | 21 | 0.2% | Yes |
| Hospitality & Services | 17 | 0.1% | Yes |
| Not Disclosed / Unknown | 11 | 0.1% | Yes |
| Religious / Clergy | 7 | 0.06% | Yes |

The 9 sub-1% levels collectively represent only 329 customers (2.8%). "Management / Executive" at 46% is strikingly dominant — this likely reflects Nedbank's positioning as a higher-income bank (consistent with the 37.2% High+Very High income share).

Train/test proportions are very stable (max deviation ~0.5pp on Sales / Marketing).

**Uninformative levels:** 11.7% of the data falls in "Other / Unclassified" (11.6%) or "Not Disclosed / Unknown" (0.1%). These labels carry no occupation information — but "Other / Unclassified" at 11.6% is large enough that its embedding may learn a meaningful representation from its correlation with other fields and the target.

**Cross-field signal with IncomeCategory:** The Occupation × Income crosstab shows meaningful differentiation. IT (24% High Income), Legal & Judiciary (42% Very High), and Management / Executive (34% Very High) clearly separate from Not Economically Active (25% Low Income, 26% No Income) and Hospitality & Services (18% Low, 12% No Income). This confirms Occupation carries independent signal beyond Income alone.

**Modeling decisions:**

- Keep all 18 levels — TFT embeddings handle this cardinality natively (fastai rule gives ~8-dim embedding).
- Do **not** group the sub-1% levels into `_rare_` — they are small but not critically so for an embedding approach, and grouping destroys real occupational signal (a doctor and a religious leader have very different transaction profiles).
- Exception: merge "Not Disclosed / Unknown" (11 customers) into "Other / Unclassified" — they are functionally the same "we don't know" category.
- Encode as `static_categorical` with `NaNLabelEncoder(add_nan=True)`.

### 10. IndustryCategory (18 levels)

**Less concentrated than Occupation: top 3 levels cover 63.8%. 5 levels below 1%.**

| Level | Count | Share | Below 1%? |
|---|---|---|---|
| Households / Individuals | 4,039 | 33.8% | |
| Finance, Insurance & Real Estate | 2,014 | 16.9% | |
| Professional & Business Services | 1,561 | 13.1% | |
| Other / Unclassified | 1,085 | 9.1% | |
| Manufacturing | 794 | 6.6% | |
| Education, Health & Social Services | 524 | 4.4% | |
| Construction | 335 | 2.8% | |
| Agriculture, Forestry & Fishing | 255 | 2.1% | |
| Mining & Quarrying | 240 | 2.0% | |
| Other Services | 225 | 1.9% | |
| Transportation & Warehousing | 220 | 1.8% | |
| Wholesale Trade | 215 | 1.8% | |
| Information & Communications | 122 | 1.0% | |
| Accommodation & Food Services | 113 | 0.9% | Yes |
| Retail Trade | 91 | 0.8% | Yes |
| Public Administration | 90 | 0.8% | Yes |
| Not Disclosed / Unknown | 15 | 0.1% | Yes |
| Utilities (Electricity, Gas & Water) | 6 | 0.05% | Yes |

"Households / Individuals" (33.8%) maps almost entirely to "Not Economically Active" in Occupation (2,940 of the 4,039 from the cross-tab), confirming the overlap. The 9.1% "Other / Unclassified" partly overlaps with Occupation's "Other / Unclassified."

**Train/test divergence:** Mostly stable, but "Finance, Insurance & Real Estate" shows 16.4% in train vs 17.9% in test (1.5pp gap), and "Professional & Business Services" shows 13.5% in train vs 12.1% in test (1.4pp gap). These are small but non-trivial deviations worth monitoring — they could indicate that the test split was not purely random or that the population composition shifted slightly.

**Modeling decisions:**

- Keep all 18 levels. Same rationale as OccupationCategory.
- Merge "Not Disclosed / Unknown" (15) into "Other / Unclassified."
- Consider merging "Utilities" (6 customers) into "Other / Unclassified" to avoid a nearly-empty embedding — with only 6 customers, the embedding for this level cannot learn anything meaningful. Alternatively, rely on `NaNLabelEncoder(add_nan=True)` and let it survive as a noise level.
- Encode as `static_categorical`.

### 11. CustomerBankingType

**3 levels + 3.4% null. PRIMARY dominates.**

| Level | Count | Share |
|---|---|---|
| PRIMARY | 10,848 | 90.8% |
| SECONDARY | 669 | 5.6% |
| MAIN BANK | 22 | 0.2% |
| NaN | 405 | 3.4% |

"SECONDARY" at 5.6% is a meaningful minority — these customers use Nedbank as a secondary account, likely with lower transaction volumes and different transaction type profiles (e.g., savings/investments rather than day-to-day transacting). "MAIN BANK" (22 customers) is suspiciously close to "PRIMARY" in meaning — could be a legacy label or a different classification system.

**Modeling decisions:**

- Keep as `static_categorical` with `NaNLabelEncoder(add_nan=True)`.
- Consider merging "MAIN BANK" (22) into "PRIMARY" — they are likely semantically identical.
- The 405 NaN are genuinely unknown — let the NaN embedding learn its own representation.
- **Predictive value is likely moderate-to-high:** secondary banking customers should have distinctly lower transaction counts, making this a useful signal for the TFT.

### 12. CustomerOnboardingChannel

**Confirmed near-duplicate issue. Effectively binary after cleanup.**

| Raw level | Count |
|---|---|
| FACE-TO-FACE | 10,586 |
| NON-FACE-TO-FACE | 1,354 |
| F2F | 2 |
| NON F2F | 1 |
| NaN | 1 |

`F2F` (2 customers) and `FACE-TO-FACE` (10,586) are the same channel. `NON F2F` (1 customer) and `NON-FACE-TO-FACE` (1,354) are the same channel.

**Modeling decisions:**

- Canonicalize: `F2F → FACE-TO-FACE`, `NON F2F → NON-FACE-TO-FACE`.
- After merging: FACE-TO-FACE=10,588 (88.6%), NON-FACE-TO-FACE=1,355 (11.3%), NaN=1.
- Encode as `static_categorical` with `NaNLabelEncoder(add_nan=True)`.
- **Cleaning code:**
  ```python
  channel_map = {"F2F": "FACE-TO-FACE", "NON F2F": "NON-FACE-TO-FACE"}
  df["CustomerOnboardingChannel"] = df["CustomerOnboardingChannel"].replace(channel_map)
  ```

### 13. ResidentialCityName

**High cardinality (550 unique), extreme long tail, and 226 test-only cities. This is the most problematic field.**

Coverage profile:

| Threshold | Cities needed |
|---|---|
| 50% of customers | 6 cities |
| 75% of customers | 33 cities |
| 90% of customers | 99 cities |
| 95% of customers | 184 cities |

Top 5 cities: Johannesburg (18.2%), Cape Town (11.7%), Pretoria (7.4%), "NOT APPLICABLE" (7.3%), Durban (3.0%). "NOT APPLICABLE" at 7.3% (874 customers) is a sentinel value, not a real city — likely used for foreign nationals, PO Box addresses, or unknown residences.

The tail is severe: 439 cities have fewer than 10 customers, collectively covering only 1,056 customers (8.8%).

**Critical unseen-category problem:** 226 cities appear in the test set but not in the training set. These include a mix of small SA towns (Tzaneen, Ladysmith, Dundee, Barberton) and international locations (Hong Kong, Geneva, Toronto, Dublin 4, Riyadh). Any categorical encoding that cannot handle unseen levels will fail at inference.

**Modeling decisions — three options, ranked:**

- **Option 1 (recommended): Province-level mapping + metro flag.** Map each city to its SA province (9 provinces + "International" + "Unknown"). Add a binary `is_metro` flag for the top 6 cities. This reduces cardinality from 550 to ~11, eliminates the unseen-category problem entirely, and preserves the geographic signal that matters (Gauteng vs Western Cape vs KZN vs rural vs international). Requires a city→province lookup table.
- **Option 2: Top-N grouping.** Keep the top 30–50 cities as individual levels, group everything else into `_rare_`. Use `NaNLabelEncoder(add_nan=True)` to handle the 226 unseen test cities (they'll map to the NaN embedding). Risk: the NaN embedding conflates "rare SA town" with "international city" with "truly unknown."
- **Option 3: Keep raw with NaNLabelEncoder.** All 550 levels as embeddings. The 226 unseen cities map to the NaN token. Embedding size would need to be capped (550 levels → fastai rule gives ~37-dim, but the tail levels have ≤10 training samples each, so most embeddings are effectively random). Wastes parameters.

### 14. CountryCodeNationality

**70 codes, but 93.7% are ZA. Collapse aggressively.**

Top nationalities: ZA (11,188), GB (220), ZW (100), DE (70), NL (30). After the top 5, all countries have ≤23 customers. 9 NaN.

**Modeling decisions:**

- Collapse to: `ZA`, `GB`, `ZW`, `DE`, `_other_foreign`, `_unknown_`. This gives 6 levels with no level below ~30 customers.
- Alternatively: binary `is_za` (93.7% vs 6.3%). Simpler and almost certainly sufficient — the foreign-national subpopulations are too small for the TFT to learn country-specific patterns.
- Encode as `static_categorical` with `NaNLabelEncoder(add_nan=True)`.

### 15. CertificationTypeDescription

**This field is mislabeled — it contains education level, not ID document type.**

| Level | Count | Share |
|---|---|---|
| Not Disclosed / Unknown | 5,673 | 47.5% |
| Tertiary Education | 2,404 | 20.1% |
| Postgraduate Education | 1,927 | 16.1% |
| Secondary Education | 1,831 | 15.3% |
| Primary Education | 109 | 0.9% |

Nearly half the data (47.5%) is "Not Disclosed / Unknown." The remaining distribution is plausible for Nedbank's customer base: 36.2% have tertiary or postgraduate education, consistent with the high-income skew. "Primary Education" at 0.9% (109 customers) is small but real.

**Modeling decisions:**

- Rename to `EducationLevel` for clarity in the pipeline.
- Encode as `static_categorical` with `NaNLabelEncoder(add_nan=True)`.
- The 47.5% "Not Disclosed / Unknown" level is large enough to learn its own embedding — do not treat as missing.
- Optionally encode as ordinal `static_real` (Primary=1, Secondary=2, Tertiary=3, Postgraduate=4, Not Disclosed=NaN → median-impute) alongside the categorical.
- "Primary Education" (109) is small but above the danger zone — keep as-is.

### 16. ContactPreference

**3 levels, clean, weak expected predictive power.**

| Level | Count | Share |
|---|---|---|
| Opted Out | 6,930 | 58.0% |
| Opted In | 3,490 | 29.2% |
| No Response | 1,524 | 12.8% |

**Modeling decisions:**

- Encode as `static_categorical` with `NaNLabelEncoder(add_nan=True)`.
- Weak predictor — customers who "Opted In" to communications may be marginally more engaged (higher transaction counts), but this is speculative and likely dominated by other features.
- Include but do not expect meaningful lift.

---

## Cross-Field Interactions

### OccupationCategory × IncomeCategory

The crosstab confirms that Occupation carries independent signal beyond Income. Key separations:

- **High-income occupations:** IT (24% High + 24% Very High), Legal & Judiciary (18% High + 42% Very High), Management / Executive (18% High + 34% Very High), Engineering & Technical (18% High + 33% Very High).
- **Low-income occupations:** Not Economically Active (25% Low + 26% No Income), Hospitality & Services (18% Low + 12% No Income), Transport & Logistics (19% Low + 5% No Income).
- **"Not Disclosed / Unknown" Occupation is 91% "Not Disclosed / Unknown" Income** — these 11 customers disclosed nothing.

**Implication:** Both fields should be included as separate `static_categorical` features. They carry partially independent information. The TFT's variable selection network will weight them appropriately.

### IndustryCategory × OccupationCategory

The dominant combination (Not Economically Active × Households / Individuals = 2,940 customers) is mechanically expected — unemployed, retired, and student customers are classified into both catch-all categories. Management / Executive × Finance, Insurance & Real Estate (1,384) is the largest "informative" combination.

**Uninformative level prevalence:** OccupationCategory has 11.7% uninformative ("Other / Unclassified" + "Not Disclosed / Unknown"), IndustryCategory has 9.2%. These rates are moderate — the fields still carry meaningful signal for the remaining ~88–91% of customers.

---

## Effective Missingness Summary

Combining hard NaN with sentinel string values ("Not Disclosed / Unknown", "Other / Unclassified", "None", etc.), the true information availability per field:

| Field | Hard NaN | Sentinel | Effective missing | Action |
|---|---|---|---|---|
| CertificationTypeDescription | 0% | 47.5% | **47.5%** | Keep as learned embedding |
| MaritalStatus | 0% | 15.1% | **15.1%** | Keep as learned embedding |
| OccupationCategory | 0% | 11.7% | **11.7%** | Keep as learned embedding |
| IndustryCategory | 0% | 9.2% | **9.2%** | Keep as learned embedding |
| IncomeCategory | 0% | 7.2% | **7.2%** | Keep as learned embedding |
| AnnualGrossIncome | 6.2% | — | **6.2%** | Prefer IncomeCategory; impute or drop |
| BirthDate (as age) | 0% | 5.2% suspect | **5.2%** | Impute + flag |
| CustomerBankingType | 3.4% | 0% | **3.4%** | NaN embedding |
| LowIncomeFlag | 0.4% | 0% | **0.4%** | Likely drop (redundant) |
| Gender | 0.28% | 0% | **0.28%** | NaN embedding |
| ResidentialCityName | 0.13% | 7.3% "NOT APPLICABLE" | **7.4%** | Province mapping |
| CountryCodeNationality | 0.08% | 0% | **0.08%** | Collapse to ZA/non-ZA |
| CustomerOnboardingChannel | 0.01% | 0% | **0.01%** | Canonicalize + NaN embedding |
| CustomerStatus | 0% | 0% | **0%** | Drop (constant) |
| ClientType | 0% | 0% | **0%** | Merge Estate into Adult |
| ContactPreference | 0% | 0% | **0%** | Keep |

The critical pattern: **no field has missing-at-random data.** Every sentinel category ("Not Disclosed / Unknown", "Other / Unclassified", "NOT APPLICABLE") represents a specific subpopulation that chose not to disclose or could not be classified. These should be treated as real categories with their own learned embeddings, not as missing data to be imputed.

---

## Train vs Test Distribution Alignment

All fields show near-identical proportional distributions across the train and test splits (max deviation < 2pp). This confirms that the train/test split is **random by customer**, not stratified by time or geography, and there is no demographic domain shift to worry about.

The only minor deviations are in IndustryCategory (Finance/Insurance: 1.5pp gap; Professional/Business Services: 1.4pp gap), which are consistent with sampling noise at these population sizes.

**Implication for validation:** A time-based validation strategy (using the Nov 2014–Jan 2015 window as proxy) is safe — the demographic composition of the train and test sets is interchangeable, so temporal generalization is the only gap to worry about.

---

## Recommended Feature Pipeline — Static Covariates for TFT

### Static categoricals (11 fields):

```python
static_categoricals = [
    "Gender",                     # 2 levels + NaN
    "IncomeCategory",             # 8 levels (keep "Not Disclosed / Unknown" as level)
    "ClientType",                 # 3 levels (merge Estate → Adult)
    "MaritalStatus",              # 4 levels (keep "Not Disclosed / Unknown" as level)
    "OccupationCategory",         # 17 levels (merge Not Disclosed → Other)
    "IndustryCategory",           # 17 levels (merge Not Disclosed → Other; merge Utilities → Other)
    "CustomerBankingType",        # 3 levels + NaN
    "CustomerOnboardingChannel",  # 2 levels (after canonicalizing F2F)
    "ResidentialProvince",        # ~11 levels (from city→province mapping)
    "CountryCodeNationality_grp", # 2 levels (ZA vs non-ZA)
    "EducationLevel",             # 5 levels (renamed from CertificationTypeDescription)
]
```

### Static reals (2 fields):

```python
static_reals = [
    "age_at_ref",       # continuous, suspect ages median-imputed
    "tenure_months",    # to be derived from transaction history (not in demographics)
]
```

### Fields to drop (4 fields):

```python
drop_fields = [
    "CustomerStatus",       # near-constant (99.9% Active)
    "LowIncomeFlag",        # redundant with IncomeCategory
    "AnnualGrossIncome",    # prefer IncomeCategory; extreme skew, 6.2% null
    "ContactPreference",    # weak predictor — include only if compute budget permits
]
```

Note: `ContactPreference` is borderline — include if running a broad feature sweep, drop if budget-constrained. It costs one embedding slot and is unlikely to rank above noise in the VSN.

### Cleaning code summary:

```python
# 1. Age
df["age_at_ref"] = (pd.Timestamp("2015-10-31") - df["BirthDate"]).dt.days / 365.25
df["age_is_suspect"] = (df["age_at_ref"] > 100) | df["BirthDate"].isna()
df.loc[df["age_is_suspect"], "age_at_ref"] = df.loc[~df["age_is_suspect"], "age_at_ref"].median()

# 2. Onboarding channel
df["CustomerOnboardingChannel"] = df["CustomerOnboardingChannel"].replace({
    "F2F": "FACE-TO-FACE", "NON F2F": "NON-FACE-TO-FACE"
})

# 3. Occupation/Industry: merge tiny uninformative levels
df["OccupationCategory"] = df["OccupationCategory"].replace(
    {"Not Disclosed / Unknown": "Other / Unclassified"}
)
df["IndustryCategory"] = df["IndustryCategory"].replace({
    "Not Disclosed / Unknown": "Other / Unclassified",
    "Utilities (Electricity, Gas & Water)": "Other / Unclassified",
})

# 4. ClientType: merge Estate
df["ClientType"] = df["ClientType"].replace({"Estate": "Individual – Adult"})

# 5. CustomerBankingType: merge MAIN BANK into PRIMARY
df["CustomerBankingType"] = df["CustomerBankingType"].replace({"MAIN BANK": "PRIMARY"})

# 6. Nationality: collapse
df["CountryCodeNationality_grp"] = df["CountryCodeNationality"].apply(
    lambda x: "ZA" if x == "ZA" else ("_non_ZA" if pd.notna(x) else np.nan)
)

# 7. Education: rename
df = df.rename(columns={"CertificationTypeDescription": "EducationLevel"})

# 8. City → Province (requires lookup table)
# df["ResidentialProvince"] = df["ResidentialCityName"].map(city_to_province_map).fillna("_unknown")

# 9. Drop
df = df.drop(columns=["CustomerStatus", "LowIncomeFlag", "AnnualGrossIncome", "ContactPreference"])
```

---

## Open Questions for Joined EDA

1. **Do "Individual – Minor" customers actually transact less?** Cross-reference with monthly transaction counts to confirm the hypothesis.
2. **Do SECONDARY banking customers have systematically lower volume?** If yes, `CustomerBankingType` moves to the top of the static-feature importance ranking.
3. **Is the `AnnualGrossIncome` ≈ R1,100 cluster a monthly figure or a grant amount?** Compare transaction patterns of these customers to the "Low Income" cohort broadly.
4. **City → Province mapping:** Source a lookup table for SA cities, handle international cities (map to "International"), and handle "NOT APPLICABLE" (map to "Unknown").
