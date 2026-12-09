"""Dataset and DataLoader helpers built on the saved split file."""

import json

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src import config


def get_transforms(train):
    """Return the preprocessing pipeline.

    Training uses light augmentation (random crop/scale, flip, small color
    changes) so the from-scratch CNN does not simply memorize 12k images.
    Validation/test use a deterministic resize + center crop.
    """
    normalize = transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)

    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            normalize,
        ])

    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        normalize,
    ])


class FoodSubset(Dataset):
    """One split ("train", "val" or "test") of the 20-class subset."""

    def __init__(self, split_name, transform=None):
        with open(config.SPLIT_FILE) as f:
            split = json.load(f)
        self.samples = split[split_name]  # list of [relative_path, label]
        self.image_dir = config.DATA_DIR / "food-101" / "images"
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def image_path(self, idx):
        rel_path, _ = self.samples[idx]
        return self.image_dir / f"{rel_path}.jpg"

    def __getitem__(self, idx):
        label = self.samples[idx][1]
        # A few Food-101 images are grayscale, so always convert to RGB
        image = Image.open(self.image_path(idx)).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def get_loaders(batch_size=32, num_workers=4):
    """Build train/val/test loaders. Only the training loader is shuffled."""
    loaders = {}
    for name in ("train", "val", "test"):
        is_train = name == "train"
        dataset = FoodSubset(name, transform=get_transforms(train=is_train))
        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            # keep workers alive between epochs; spawning them is slow on macOS
            persistent_workers=num_workers > 0,
        )
    return loaders


def seed_everything(seed=config.SEED):
    """Make runs as repeatable as the hardware allows."""
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
