"""Shared constants for the psoriasis classification pipeline."""

IMG_SIZE = 256
INPUT_SHAPE = (IMG_SIZE, IMG_SIZE, 3)

DISEASE_DIR = "data/disease_with_online_data"
NORMAL_DIR = "data/normal"

N_FOLDS = 5
RANDOM_STATE = 42
BATCH_SIZE = 50
BASE_EPOCHS = 10
FINE_TUNE_EPOCHS = 10
FINE_TUNE_AT = 30  # number of top base-model layers to unfreeze during fine-tuning

BASE_LR = 1e-3
FINE_TUNE_LR = 1e-5
