import pandas as pd
import argparse
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks import EarlyStopping
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.encoders import NaNLabelEncoder

from pytorch_optimizer import Ranger
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.metrics import (
    QuantileLoss,
    MAPE,
    RMSE,
)


MAX_ENCODER_LENGTH = 60
MIN_ENCODER_LENGTH = 1
MAX_PREDICTION_LENGTH = 1
MIN_PREDICTION_LENGTH = MAX_PREDICTION_LENGTH
BATCH_SIZE = 128
LEARNING_RATE = 0.000153928842366034
HIDDEN_SIZE = 32
ATTENTION_HEAD_SIZE = 4
DROPOUT = 0.17868069170560064
HIDDEN_CONTINUOUS_SIZE = 21
OUTPUT_SIZE = 5
REDUCE_ON_PLATEAU_PATIENCE = 3
LSTM_LAYERS = 2
OPTIMIZER = Ranger
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
WEIGHT_DECAY = 1e-3
TRANSFORMATION = "softplus"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or load a TFT model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        help="Path to checkpoint file to load model from",
        default=None,
    )
    args = parser.parse_args()

    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("MPS available:", torch.backends.mps.is_available())

    device = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    print("Using device:", device)

    dataset_df = pd.read_csv("./weekly_feature_set_1.csv")

    # Filter out rows with NaN values in GNDVI columns
    gndvi_columns = ["gndvi_average", "gndvi_min", "gndvi_max", "gndvi_std"]
    dataset_df = dataset_df.dropna(subset=gndvi_columns)

    # Display the shape of the dataset after filtering
    print(f"Dataset shape after filtering NaN GNDVI values: {dataset_df.shape}")

    dataset_df["grow_start_date"] = pd.to_datetime(dataset_df["grow_start_date"])
    dataset_df["harvest_date"] = pd.to_datetime(dataset_df["harvest_date"])
    dataset_df["growth_completion"] = (
        dataset_df["age_in_days"]
        / (dataset_df["harvest_date"] - dataset_df["grow_start_date"]).dt.days
    )
    dataset_df["harvest_date"] = (
        dataset_df["harvest_date"] - dataset_df["grow_start_date"]
    ).dt.days
    dataset_df["grow_start_date"] = 0
    dataset_df["cycle_count"] = dataset_df["season_year"].astype(int) - 2000

    categorical_columns = [
        "field_name",
        "season_year",
        "variety",
        "section_name",
        "rain_gauge_name",
        "meteorologic_site_name",
        "soil_type",
        "soil_parent",
        "soil_group",
        "mineralisation_category",
        "irrigation_type",
    ]

    for col in categorical_columns:
        dataset_df[col] = (
            dataset_df[col]
            .astype(str)
            .str.lower()
            .str.replace(" ", "")
            .astype("category")
        )

    season_years = dataset_df["season_year"].unique()
    print(season_years)

    training_seasons = [
        "2015",
        "2016",
        "2017",
        "2018",
        "2019",
        "2020",
        "2021",
        "2022",
        "2023",
    ]
    validation_seasons = ["2024"]
    testing_seasons = ["2024"]

    training_df = dataset_df[dataset_df["season_year"].isin(training_seasons)]
    validation_df = dataset_df[dataset_df["season_year"].isin(validation_seasons)]
    testing_df = dataset_df[dataset_df["season_year"].isin(testing_seasons)]

    print(f"Training seasons: {training_seasons}")
    print(f"Validation seasons: {validation_seasons}")
    print(f"Testing seasons: {testing_seasons}")
    print(f"Training set size: {len(training_df)}")
    print(f"Validation set size: {len(validation_df)}")
    print(f"Testing set size: {len(testing_df)}")

    LOSS = QuantileLoss(QUANTILES)
    TRANSFORMATION = "softplus"

    training = TimeSeriesDataSet(
        training_df,
        time_idx="age_in_weeks",
        target="tons_cane_per_hectare",
        group_ids=["field_name", "season_year"],
        min_encoder_length=MIN_ENCODER_LENGTH,
        max_encoder_length=MAX_ENCODER_LENGTH,
        min_prediction_length=MIN_PREDICTION_LENGTH,
        max_prediction_length=MAX_PREDICTION_LENGTH,
        static_categoricals=[],
        static_reals=[
            "field_area_hectares",
            "center_latitude",
            "center_longitude",
            "elevation",
            "clay_percentage",
            "ratoon",
        ],
        time_varying_known_categoricals=[],
        variable_groups={},
        time_varying_known_reals=[
            "age_in_days",
            "date_day_of_year_sin",
            "date_day_of_year_cos",
            "growth_completion",
        ],
        time_varying_unknown_categoricals=[],
        time_varying_unknown_reals=[
            "max_temperature",
            "min_temperature",
            "max_relative_humidity",
            "min_relative_humidity",
            "solar_radiation",
            "rainfall",
            "gndvi_average",
            "cumulative_rainfall",
            "cumulative_net_irrigation",
            "evapotranspiration",
        ],
        # target_normalizer=GroupNormalizer(
        #     groups=["field_name"], transformation=TRANSFORMATION
        # ),
        target_normalizer=None,
        categorical_encoders={
            # "season_year": NaNLabelEncoder(add_nan=True),
            # "field_name": NaNLabelEncoder(add_nan=True),
        },
        add_relative_time_idx=True,
        add_target_scales=False,
        add_encoder_length=False,
        allow_missing_timesteps=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training, validation_df, predict=True, stop_randomization=True
    )

    test = TimeSeriesDataSet.from_dataset(
        training, testing_df, predict=True, stop_randomization=True
    )

    train_dataloader = training.to_dataloader(
        train=True, batch_size=BATCH_SIZE, num_workers=7, persistent_workers=True
    )
    val_dataloader = validation.to_dataloader(
        train=False, batch_size=BATCH_SIZE * 10, num_workers=7, persistent_workers=True
    )
    test_dataloader = test.to_dataloader(
        train=False, batch_size=BATCH_SIZE * 10, num_workers=7, persistent_workers=True
    )

    if args.checkpoint:
        print(f"Loading model from checkpoint: {args.checkpoint}")
        tft = TemporalFusionTransformer.load_from_checkpoint(args.checkpoint)
    else:
        tft = TemporalFusionTransformer.from_dataset(
            dataset=training,
            hidden_size=HIDDEN_SIZE,
            lstm_layers=LSTM_LAYERS,
            dropout=DROPOUT,
            output_size=OUTPUT_SIZE,
            loss=LOSS,
            weight_decay=WEIGHT_DECAY,
            hidden_continuous_size=HIDDEN_CONTINUOUS_SIZE,
            learning_rate=LEARNING_RATE,
            optimizer=OPTIMIZER,
            log_interval=0,
            reduce_on_plateau_patience=REDUCE_ON_PLATEAU_PATIENCE,
            logging_metrics=[RMSE(), MAPE()],
            embedding_sizes={},
        )

    print(f"Number of parameters in network: {tft.size()/1e3:.1f}k")

    epoch_checkpoint_callback = ModelCheckpoint(
        dirpath="./checkpoints",
        filename="tft-{epoch:02d}-{val_loss:.4f}",
        every_n_epochs=1,
        save_top_k=-1,
        save_on_train_epoch_end=True,
    )

    # step_checkpoint_callback = ModelCheckpoint(
    #     dirpath="./checkpoints",
    #     filename="tft-{epoch:02d}-{step}",
    #     every_n_train_steps=1000,
    #     save_top_k=-1,
    # )

    early_stop_callback = EarlyStopping(
        monitor="val_loss", min_delta=0.0001, patience=10, verbose=True, mode="min"
    )

    trainer = pl.Trainer(
        max_epochs=50,
        gradient_clip_val=0.44061004539710236,
        log_every_n_steps=0,
        callbacks=[
            epoch_checkpoint_callback,
            # step_checkpoint_callback,
            early_stop_callback,
        ],
    )

    if args.checkpoint:
        trainer.fit(
            tft,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
            ckpt_path=args.checkpoint,
        )
    else:
        trainer.fit(
            tft, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader
        )
