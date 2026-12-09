"""Shared settings for the Food-101 subset experiments.

Everything that both models need to agree on (classes, paths, image size,
split seed) lives here so the two runs are directly comparable.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"                  # torchvision downloads Food-101 here
SPLIT_FILE = DATA_DIR / "split_20class.json"  # fixed train/val/test file lists
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs"             # metrics, plots, histories

# ---------------------------------------------------------------------------
# The 20 selected classes
# ---------------------------------------------------------------------------
# Chosen so that several groups look alike (cuts of meat, noodle soups,
# breakfast items, desserts, raw fish). This makes the confusion analysis
# more interesting than 20 very different foods would.
CLASSES = [
    # red meat / pork
    "steak", "filet_mignon", "prime_rib", "pork_chop", "baby_back_ribs",
    # soups
    "pho", "ramen", "miso_soup",
    # breakfast
    "pancakes", "waffles", "french_toast",
    # desserts
    "cheesecake", "chocolate_cake", "tiramisu",
    # raw fish
    "sushi", "sashimi",
    # visually distinct "control" classes
    "pizza", "hamburger", "french_fries", "caesar_salad",
]
NUM_CLASSES = len(CLASSES)

# ---------------------------------------------------------------------------
# Data split and preprocessing
# ---------------------------------------------------------------------------
SEED = 42
VAL_FRACTION = 0.15   # taken from the official training images, per class
IMAGE_SIZE = 224      # both models see 224x224 crops

# ImageNet statistics, used for normalization by both models so the only
# difference between them is the network itself.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
