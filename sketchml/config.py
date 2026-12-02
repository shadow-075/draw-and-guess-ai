"""Central configuration: class list, image size and filesystem paths.

Everything that must be IDENTICAL between training, evaluation and the live
backend (image size, rendering constants) lives in this package so that the
three can never drift apart.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DNG_DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.getenv("DNG_MODELS_DIR", ROOT / "models"))

# Input resolution of the CNN. 32x32 keeps CPU training/inference cheap while
# still showing enough detail for doodles (Quick, Draw! bitmaps are 28x28).
IMG_SIZE = 32

# Level at which the offline evaluation measures accuracy (ink completion, %)
COMPLETION_LEVELS = (10, 20, 30, 50, 70, 90, 100)

# 50 default categories: a mix of visually distinct and deliberately confusable
# classes (sun/star/circle/clock, cat/dog/rabbit, ...). All are official
# Quick, Draw! category names.
DEFAULT_CLASSES = [
    "airplane", "apple", "banana", "bicycle", "bird", "book", "bridge", "bus",
    "butterfly", "cactus", "cake", "camera", "car", "cat", "chair", "circle",
    "clock", "cloud", "cow", "cup", "dog", "door", "elephant", "envelope",
    "eye", "fish", "flower", "guitar", "hat", "house", "key", "knife",
    "ladder", "lightning", "moon", "mountain", "mushroom", "pizza", "rabbit",
    "rainbow", "sailboat", "scissors", "smiley face", "snowman", "spider",
    "star", "sun", "tree", "umbrella", "wine glass",
]

CATEGORIES_URL = (
    "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
)


def get_class_list(num_classes: int | None = None, class_names: list[str] | None = None) -> list[str]:
    """Return the list of categories to use.

    * ``class_names`` wins if given.
    * ``num_classes <= 50`` takes the first N of DEFAULT_CLASSES.
    * ``num_classes > 50`` appends further categories from the official
      categories.txt (requires internet).
    """
    if class_names:
        return list(class_names)
    n = num_classes or len(DEFAULT_CLASSES)
    if n <= len(DEFAULT_CLASSES):
        return DEFAULT_CLASSES[:n]
    import requests  # imported lazily: only needed for >50 classes

    text = requests.get(CATEGORIES_URL, timeout=30).text
    extra = [c.strip() for c in text.splitlines() if c.strip() and c.strip() not in DEFAULT_CLASSES]
    return (DEFAULT_CLASSES + extra)[:n]
