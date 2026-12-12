"""Absolute paths inside ai/, so scripts work no matter where they are run from."""

from pathlib import Path

AI_ROOT = Path(__file__).resolve().parent
ENV_FILE = AI_ROOT / ".env"

DATASET_DIR = AI_ROOT / "datasets"          # CSVs + images
CARD_IMAGE_DIR = DATASET_DIR / "images"     # cropped illustrations (data/download.py)
FULL_CARD_IMAGE_DIR = DATASET_DIR / "card_images_small"  # whole cards; datasets crop the illustration
WEIGHTS_DIR = AI_ROOT / "weights"           # pretrained / reference weights (inputs)
RUNS_DIR = AI_ROOT / "runs"                 # training outputs, one folder per task
