"""Download Food-101 and build the fixed 20-class train/val/test split.

Run once before training:
    python prepare_data.py

The split is written to data/split_20class.json and reused by every model,
so all experiments see exactly the same images.

Split strategy:
  * test  = the official Food-101 test images for our 20 classes (250/class)
  * train / val = the official training images (750/class), with
    VAL_FRACTION of each class held out for validation (stratified).
Food-101 has no duplicated or pre-augmented images, and augmentation is only
applied on the fly during training, so no image appears in two splits.
"""

import json
import random
from collections import Counter

from torchvision.datasets import Food101

from src import config


def load_official_lists(food_dir):
    """Read Food-101's own meta/train.json and meta/test.json.

    Each file maps a class name to a list of "class/image_id" strings.
    """
    with open(food_dir / "meta" / "train.json") as f:
        train = json.load(f)
    with open(food_dir / "meta" / "test.json") as f:
        test = json.load(f)
    return train, test


def build_split(train_lists, test_lists):
    rng = random.Random(config.SEED)
    split = {"classes": config.CLASSES, "train": [], "val": [], "test": []}

    for label, name in enumerate(config.CLASSES):
        images = sorted(train_lists[name])  # sort first so the shuffle is reproducible
        rng.shuffle(images)
        n_val = int(len(images) * config.VAL_FRACTION)

        # Each entry is [relative path without extension, integer label]
        split["val"] += [[img, label] for img in images[:n_val]]
        split["train"] += [[img, label] for img in images[n_val:]]
        split["test"] += [[img, label] for img in sorted(test_lists[name])]

    return split


def main():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    # torchvision handles the ~5 GB download and extraction (skipped if present)
    print("Downloading / checking Food-101 ...")
    Food101(root=str(config.DATA_DIR), split="train", download=True)
    food_dir = config.DATA_DIR / "food-101"

    train_lists, test_lists = load_official_lists(food_dir)
    split = build_split(train_lists, test_lists)

    with open(config.SPLIT_FILE, "w") as f:
        json.dump(split, f)

    # Print a per-class count table so the numbers can go straight into the report
    print(f"\nSaved split to {config.SPLIT_FILE}")
    counts = {s: Counter(label for _, label in split[s]) for s in ("train", "val", "test")}
    print(f"{'class':<16}{'train':>7}{'val':>6}{'test':>6}")
    for label, name in enumerate(config.CLASSES):
        print(f"{name:<16}{counts['train'][label]:>7}{counts['val'][label]:>6}{counts['test'][label]:>6}")
    print(f"{'total':<16}{len(split['train']):>7}{len(split['val']):>6}{len(split['test']):>6}")


if __name__ == "__main__":
    main()
