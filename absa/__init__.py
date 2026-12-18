"""Türkçe aspect-based sentiment analysis (ATE + ASC)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

BIO_LABELS = ["O", "B-ASP", "I-ASP"]
POLARITIES = ["negative", "neutral", "positive"]
IGNORE_INDEX = -100


def load_config(path=ROOT / "config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
