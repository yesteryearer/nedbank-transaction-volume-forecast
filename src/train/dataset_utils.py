import pandas as pd
import numpy as np
from pytorch_forecasting import TimeSeriesDataSet

from constants import (
    DATA_PATH,
    TIME_IDX,
    TARGET,
    GROUP_IDS,
    MAX_ENCODER_LENGTH,
    MIN_ENCODER_LENGTH,
    MAX_PREDICTION_LENGTH,
    STATIC_CATEGORICALS,
    STATIC_REALS,
    TIME_VARYING_KNOWN_CATEGORICALS,
    TIME_VARYING_KNOWN_REALS,
    TIME_VARYING_UNKNOWN_CATEGORICALS,
    TIME_VARYING_UNKNOWN_REALS,
    ADD_RELATIVE_TIME_IDX,
    ADD_TARGET_SCALES,
    ADD_ENCODER_LENGTH,
    ALLOW_MISSING_TIMESTEPS,
    BATCH_SIZE,
    NUM_WORKERS,
)


def load_data(data_path=DATA_PATH):
    train_df = pd.read_parquet(data_path / "train_panels.parquet")
    test_df = pd.read_parquet(data_path / "test_panels.parquet")
    fold_map = pd.read_parquet(data_path / "fold_map.parquet")
    return train_df, test_df, fold_map


def build_reference_dataset(train_df, test_df):
    reference_df = pd.concat([train_df, test_df], ignore_index=True)

    return TimeSeriesDataSet(
        reference_df,
        time_idx=TIME_IDX,
        target=TARGET,
        group_ids=GROUP_IDS,
        max_encoder_length=MAX_ENCODER_LENGTH,
        max_prediction_length=MAX_PREDICTION_LENGTH,
        min_encoder_length=MIN_ENCODER_LENGTH,
        static_categoricals=STATIC_CATEGORICALS,
        static_reals=STATIC_REALS,
        time_varying_known_categoricals=TIME_VARYING_KNOWN_CATEGORICALS,
        time_varying_known_reals=TIME_VARYING_KNOWN_REALS,
        time_varying_unknown_categoricals=TIME_VARYING_UNKNOWN_CATEGORICALS,
        time_varying_unknown_reals=TIME_VARYING_UNKNOWN_REALS,
        add_relative_time_idx=ADD_RELATIVE_TIME_IDX,
        add_target_scales=ADD_TARGET_SCALES,
        add_encoder_length=ADD_ENCODER_LENGTH,
        allow_missing_timesteps=ALLOW_MISSING_TIMESTEPS,
    )


def get_fold_data(train_df, fold_idx, reference_dataset, batch_size=BATCH_SIZE):
    val_mask = train_df["fold"] == fold_idx
    fold_train_df = train_df[~val_mask].copy()
    fold_val_df = train_df[val_mask].copy()

    train_ids = set(fold_train_df["unique_id"])
    val_ids = set(fold_val_df["unique_id"])
    assert len(train_ids & val_ids) == 0, f"Fold {fold_idx}: customer leak!"

    train_dataset = TimeSeriesDataSet.from_dataset(
        reference_dataset, fold_train_df, stop_randomization=False,
    )
    val_dataset = TimeSeriesDataSet.from_dataset(
        reference_dataset, fold_val_df, stop_randomization=True,
    )

    train_loader = train_dataset.to_dataloader(
        train=True, batch_size=batch_size,
        num_workers=NUM_WORKERS, persistent_workers=True,
    )
    val_loader = val_dataset.to_dataloader(
        train=False, batch_size=batch_size * 4,
        num_workers=NUM_WORKERS, persistent_workers=True,
    )

    n_train = fold_train_df["unique_id"].nunique()
    n_val = fold_val_df["unique_id"].nunique()
    print(f"Fold {fold_idx}: {n_train} train customers, {n_val} val customers")

    return train_dataset, val_dataset, train_loader, val_loader


def get_test_data(test_df, reference_dataset, batch_size=BATCH_SIZE * 4):
    """Build test dataset and dataloader for inference."""
    test_dataset = TimeSeriesDataSet.from_dataset(
        reference_dataset, test_df, predict=True, stop_randomization=True,
    )
    test_loader = test_dataset.to_dataloader(
        train=False, batch_size=batch_size, num_workers=NUM_WORKERS,
    )
    return test_dataset, test_loader