# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Zindi competition: predict `next_3m_txn_count` (total bank transactions per customer, Nov 2015–Jan 2016) for ~3,584 Nedbank customers. This is a regression problem scored with **RMSLE** (Root Mean Squared Logarithmic Error). Predictions must be non-negative.

## Key Commands

```bash
# Local evaluation (requires a reference CSV with ground truth)
python src/evaluate.py <submission.csv> <reference.csv>

# Example
python src/evaluate.py submission.csv data/PublicReference.csv
```

## Data Architecture

Three feature sources in `data/` join to Train/Test via `UniqueID`:

- **data/transactions_features.parquet** (~18M rows): Individual transactions Dec 2012–Oct 2015. Primary feature source. `TransactionAmount` is signed (negative=debit, positive=credit). Join on `UniqueID` (or `AccountID` for account-level work — customers can have multiple accounts).
- **data/financials_features.parquet** (~372K rows): Monthly financial snapshots Dec 2013–Oct 2015 by product (Transactional/Investments/Mortgages). 567 customers have no records here — always use left joins. `AccountID` is 100% null for Mortgages rows.
- **data/demographics_clean.parquet** (~12K rows, one per customer): Static demographics. Full coverage of train+test. `BirthDate` has data quality issues. `AnnualGrossIncome` is ~6% null.

Train has 8,360 customers; Test has 3,584; total universe is 11,944.

## Data Pitfalls

- The prediction window (Nov–Jan) spans the South African holiday season — seasonality matters
- `BirthDate` needs inspection/cleaning before use as a feature
- Financials `AccountID` is 100% null for Mortgages — join via `UniqueID` instead
- Submission format must match `data/SampleSubmission.csv` exactly: columns `UniqueID`, `next_3m_txn_count`

## Submission Format

CSV with columns `UniqueID` and `next_3m_txn_count`. Must cover all 3,584 test customers. No NaN or negative values allowed.
