"""Quick check that the pipeline works, without a full training run.

Run after prepare_data.py (takes about a minute):
    python smoke_test.py

Checks the split for overlap, loads a batch, and runs a few training steps
on both models. It writes nothing to checkpoints/ or outputs/.
"""

import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src import config
from src.data import FoodSubset, get_transforms, seed_everything
from src.engine import get_device
from src.models import build_model, param_groups


def check_split():
    with open(config.SPLIT_FILE) as f:
        split = json.load(f)
    paths = {name: {p for p, _ in split[name]} for name in ("train", "val", "test")}

    # No image may appear in more than one split
    assert not paths["train"] & paths["val"], "train/val overlap"
    assert not paths["train"] & paths["test"], "train/test overlap"
    assert not paths["val"] & paths["test"], "val/test overlap"
    assert split["classes"] == config.CLASSES, "split file was built for different classes"
    print("split ok:", {name: len(p) for name, p in paths.items()})


def check_training_steps(model_name, device, steps=3):
    seed_everything()
    # A small random sample covering several classes
    dataset = FoodSubset("train", transform=get_transforms(train=True))
    indices = torch.randperm(len(dataset))[: steps * 8].tolist()
    loader = DataLoader(Subset(dataset, indices), batch_size=8)

    model = build_model(model_name).to(device)
    optimizer = torch.optim.AdamW(param_groups(model, model_name, 1e-3))
    criterion = nn.CrossEntropyLoss()

    model.train()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        assert outputs.shape == (len(labels), config.NUM_CLASSES)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss), "loss is not finite"
    print(f"{model_name} ok: {steps} training steps, last loss {loss.item():.3f}")


def main():
    device = get_device()
    print("device:", device)
    check_split()
    for name in ("scratch", "resnet50"):
        check_training_steps(name, device)
    print("All checks passed.")


if __name__ == "__main__":
    main()
