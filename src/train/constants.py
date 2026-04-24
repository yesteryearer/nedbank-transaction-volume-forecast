from pathlib import Path
from pytorch_forecasting.metrics import RMSE

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PATHS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATA_PATH = Path("../../data/prepared/")
SOURCE_PATH = Path("../../data/transfigured/")
RAW_PATH = Path("../../data/source/")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DATASET STRUCTURE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TIME_IDX = "time_idx"
TARGET = "next_3m_txn_count_log"
GROUP_IDS = ["unique_id"]

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENCODER / DECODER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MAX_ENCODER_LENGTH = 35
MIN_ENCODER_LENGTH = 1
MAX_PREDICTION_LENGTH = 1

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FEATURES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STATIC_CATEGORICALS = [
    "gender",
    "income_category",
    "marital_status",
    "customer_banking_type",
    "industry_category",
]

STATIC_REALS = ["n_accounts"]

TIME_VARYING_KNOWN_CATEGORICALS = []
TIME_VARYING_KNOWN_REALS = ["time_idx", "month_sin", "month_cos", "age"]

TIME_VARYING_UNKNOWN_CATEGORICALS = []
TIME_VARYING_UNKNOWN_REALS = ["txn_count_log", "eom_balance"]

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DATASET OPTIONS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ADD_RELATIVE_TIME_IDX = True
ADD_TARGET_SCALES = False
ADD_ENCODER_LENGTH = True
ALLOW_MISSING_TIMESTEPS = False

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# VALIDATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
N_FOLDS = 5
FOLD_RANDOM_STATE = 42
TUNING_FOLD = 0

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DATALOADER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BATCH_SIZE = 128
NUM_WORKERS = 0
PERSISTENT_WORKERS = True
PIN_MEMORY = False


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MODEL — fixed across all trials and folds
# These go via **kwargs to TemporalFusionTransformer.from_dataset()
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OPTIMIZER = "adam"                   # RAdam + Lookahead; alternatives: "adam", "adamw", "sgd"
LSTM_LAYERS = 1                        # number of LSTM layers in encoder/decoder
WEIGHT_DECAY = 0.0                     # L2 regularization; try 1e-5 to 1e-2
SHARE_SINGLE_VARIABLE_NETWORKS = False # share variable selection weights between encoder/decoder
OPTUNA_VERBOSE = 2                     # 0 = warnings only, 1 = log pruning events, 2 = debug

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LR SCHEDULER — ReduceOnPlateau (built into PyTorch Forecasting)
# Fires after REDUCE_ON_PLATEAU_PATIENCE epochs without val_loss improvement
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
REDUCE_ON_PLATEAU_PATIENCE = 1000         # epochs before LR reduction; default 1000 (=disabled)
REDUCE_ON_PLATEAU_REDUCTION = 2.0      # divide LR by this factor; 2.0 = halve
REDUCE_ON_PLATEAU_MIN_LR = 1e-5       # floor for LR reduction

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# OPTUNA — hyperparameter search configuration
# These are direct parameters to optimize_hyperparameters()
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STUDY_NAME = "tft-tuning-v0.01"
OPTUNA_N_TRIALS = 60                  # total trials
OPTUNA_MAX_EPOCHS = 25                 # max epochs per trial (no early stopping)
OPTUNA_TIMEOUT = 3600 * 144  # 6 days

# Search ranges — Optuna samples within these per trial
GRADIENT_CLIP_VAL_RANGE = (0.01, 1.0)          # log-uniform
HIDDEN_SIZE_RANGE = (16, 128)                   # log-uniform int; 64-128 likely sweet spot
HIDDEN_CONTINUOUS_SIZE_RANGE = (8, 64)         # log-uniform int; capped at hidden_size
ATTENTION_HEAD_SIZE_RANGE = (1, 4)              # uniform int
DROPOUT_RANGE = (0.1, 0.3)                     # uniform float
LEARNING_RATE_RANGE = (0.0005, 0.01)             # log-uniform (only used if LR finder is off)

# LR finder
USE_LEARNING_RATE_FINDER = False       # False = Optuna searches LR; True = Lightning LR finder

# Speed optimization
OPTUNA_LIMIT_TRAIN_BATCHES = 0.35       # use 50% of training data per epoch during tuning
HYPERBAND_MIN_RESOURCES = 3
HYPERBAND_REDUCTION_FACTOR = 3
TPE_STARTUP_TRIALS = 10
TPE_MULTIVARIATE = True
TPE_CONSTANT_LIAR = True
TPE_GROUP = True
TPE_SEED = 42

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TRAINING — full K-fold training after tuning
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TRAIN_MAX_EPOCHS = 100                 # max epochs per fold (early stopping will fire first)
EARLY_STOPPING_PATIENCE = 4           # epochs without val_loss improvement before stopping
EARLY_STOPPING_MIN_DELTA = 1e-5       # minimum improvement to count as progress
GRADIENT_CLIP_VAL = 0.5                # overridden by Optuna's best result at training time