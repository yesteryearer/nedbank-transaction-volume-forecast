# Target Imputation Strategy: Rolling 3-Month Transaction Volume

## 1. Context

The target variable is a rolling 3-month forward transaction volume, computed at every step of a ~30-month sequence per group. At each step `t`, the target is:

```
A_t = M_{t+1} + M_{t+2} + M_{t+3}
```

For the vast majority of timesteps, all three constituent monthly values are observed and the target is directly computable. The problem is confined to the tail of each sequence, where the final window's monthly breakdown is not available.

This document describes the gap, the algebraic reduction that makes it tractable, the imputation method, and the expected impact on downstream TFT training.

## 2. The Gap

Let the last four months of the sequence be `M4`, `M5`, `M6`, `M7` (renumbered locally for clarity; these sit at the end of the ~30-month group timeline).

| Timestep | Window | Aggregate | What is known |
|----------|--------|-----------|---------------|
| T1 | M2–M4 | A1 | A1 (full), plus M3, M4 individually |
| T2 | M3–M5 | A2 | M3, M4 individually; M5 unknown |
| T3 | M4–M6 | A3 | M4 individually; M5, M6 unknown |
| T4 | M5–M7 | A4 | A4 (full), no individual months |

The targets at T2 and T3 cannot be computed directly because `M5` and `M6` are not observed individually. Only the aggregate `A4 = M5 + M6 + M7` is available for the final window.

This affects **exactly two target values per group**: the second-to-last and third-to-last rolling aggregates. All other targets in the 30-month sequence are fully observed.

## 3. Algebraic Reduction

Naively, three months (`M5`, `M6`, `M7`) are unknown, suggesting three values need to be imputed. However, because the downstream use requires only the **aggregates** `A2` and `A3`, not the individual months, the system reduces substantially.

### 3.1 Expressing A2 and A3 in terms of knowns and unknowns

```
A2 = M3 + M4 + M5
A3 = M4 + M5 + M6
A4 = M5 + M6 + M7   (known)
```

From the A4 constraint: `M5 + M6 = A4 - M7`.

Substituting into A3:

```
A3 = M4 + (M5 + M6) = M4 + A4 - M7
```

So A3 depends only on `M4` (known), `A4` (known), and `M7` (unknown).

A2 still requires `M5`.

### 3.2 Final form

```
A2 = M3 + M4 + M5_hat
A3 = M4 + A4 - M7_hat
```

Two estimates are needed: `M5_hat` and `M7_hat`. The middle month `M6` is fully absorbed by the A4 constraint and never needs to be imputed. Errors in `M5_hat` and `M7_hat` do not compound across A2 and A3 — each aggregate depends on one imputed value only.

This is the core efficiency of the approach: three unknowns collapse to two independent estimates, and A4 does real work rather than being a passive constraint.

## 4. Imputation Method

### 4.1 Constraints on method choice

Three properties shape the choice:

1. **One-shot, per-group.** Imputation is applied independently to each group. No need for a scalable model.
2. **Target variable status.** Imputed values feed the training target. Overfitting, stochasticity, or opaque methods introduce risk that propagates into any downstream model consuming this target.
3. **Limited historical data.** One to two years of same-month historical data per group. Insufficient to train a distributional model; sufficient to inform a transparent heuristic.

These constraints rule out Bayesian posterior means (prior-dominated with this little data), learned ML imputers (underfit, opaque), and stochastic draws (non-reproducible for a target).

### 4.2 Chosen approach: historical proportion allocation, anchored to current-period level

For each group:

**Step 1. Compute historical shares.** From the 1–2 years of same-month history, compute the average share each of M5 and M7 contributed to their surrounding 3-month total:

```
p5 = mean over history of ( M5_hist / (M3_hist + M4_hist + M5_hist) )
p7 = mean over history of ( M7_hist / (M5_hist + M6_hist + M7_hist) )
```

**Step 2. Anchor to current-period level.** If the group's current year M3 and M4 are running systematically above or below the same months historically, scale the shares accordingly. A simple ratio adjustment on the inferred level avoids locking in stale seasonality when the group's trajectory has shifted.

**Step 3. Apply.**

```
M5_hat = p5 * (M3 + M4 + M5_hist_level_adjusted)   # implicit solve; in practice use the share directly on the known A2-style anchor
M7_hat = p7 * A4
```

In practice, for M7 the cleanest form is `M7_hat = p7 * A4`, since A4 is known exactly. For M5, the natural anchor is harder because the A2 total is itself what we're trying to compute; a reasonable choice is to apply p5 to a historical A2 level adjusted by the group's current-year M3/M4 ratio versus historical M3/M4.

**Step 4. Sanity-clip.** Enforce any known minimums (e.g., non-negativity, floor amounts). Clip and, if necessary, renormalize so the A4 constraint remains exactly satisfied: `M5 + M6 + M7 = A4`, with `M6 = A4 - M5_hat - M7_hat`.

### 4.3 Fallback for implausible cases

For each group, after imputation, compare `M5_hat` and `M7_hat` against the trailing trend of the observed months (M2, M3, M4). Flag any group where the imputed value is inconsistent with the group's recent behavior — e.g., a large spike or drop with no precedent in the observed run-up.

For flagged groups, fall back to a simple allocation: `M5_hat = M7_hat = A4 / 3`, with `M6 = A4 / 3`. This removes the historical-share leverage but is strictly defensible and bounded.

## 5. Impact on TFT Training

The downstream model is a PyTorch Forecasting TemporalFusionTransformer with sliding-window sampling over each group's full sequence.

### 5.1 Why the imputation is benign in this setup

- Only 2 of ~30 target values per group are imputed. The remaining 28 are fully observed.
- TFT's `TimeSeriesDataSet` emits many (encoder, decoder) windows per group, anchored across the full timeline. Imputed positions appear as decoder targets in only the small subset of samples whose decoder window lands on them. The majority of training samples use fully observed targets.
- Imputed values appear **only as decoder targets**, never as encoder inputs, because they sit at the end of the sequence with nothing after them. Encoder context is always observed.
- The sliding-window structure means the model is not structurally biased toward end-of-sequence behavior. Each decoder horizon position (1, 2, ..., P) sees samples drawn from across the full timeline.

Effectively, the imputed values act as a small amount of label noise on a minority of samples. TFT is robust to label noise at this scale.

### 5.2 Risks to monitor

- **Evaluation contamination.** If validation or test windows land on imputed positions, metrics are computed against imputed rather than observed ground truth. Confirm that `training_cutoff` and held-out windows do not rely on the two imputed positions as "truth." If they must, report this caveat alongside metrics.
- **Systematic imputation bias.** If `p5` or `p7` are consistently over- or under-stated across groups, the model learns a small, systematic offset at the tail. Sanity-check imputed values per group against observed trends before training.
- **Group-level outliers.** Groups with unusual recent trajectories are where imputation goes sideways. The fallback rule in §4.3 mitigates this.

### 5.3 What is *not* a risk

- Tail bias from end-of-sequence position alone. The sliding window averages over all anchor positions during training; the model does not learn a "tail regime" from imputed labels.
- Imputed values feeding forward as encoder features. This cannot happen because the imputed positions are the final two in the sequence.

## 6. Provenance and Documentation

For every imputed row, record:

- A boolean `target_imputed` flag.
- The imputation method applied (historical share vs. fallback).
- The imputation date and the historical window used.

This ensures downstream consumers of the target know which rows are observed and which are estimated, and allows retrospective audit if model behavior at the tail looks anomalous.

## 7. Summary

| Item | Decision |
|------|----------|
| Months needing imputation | `M5`, `M7` (two values per group) |
| Months *not* needing imputation | `M6` — absorbed by the A4 constraint |
| Method | Historical share allocation, anchored to current-period level |
| Fallback | `A4 / 3` equal split for groups with implausible imputations |
| Constraint respected | `M5 + M6 + M7 = A4` exactly |
| Targets affected per group | 2 of ~30 |
| Encoder contamination | None (imputed values are terminal) |
| Primary evaluation risk | Validation windows landing on imputed positions |
| Primary training risk | Systematic bias in historical shares |
| Required provenance | `target_imputed` flag per row; method recorded |

The approach is conservative, transparent, and reproducible. It uses the A4 constraint as genuine information rather than treating it as a nuisance, and it reduces the imputation surface by one-third (three unknowns to two estimates) through algebraic manipulation alone. Given the one-shot nature of the problem and the limited historical data, no more sophisticated method is justified.

