"""Evaluate a trained model on the held-out test split.

Example:
    python evaluate.py --model resnet50

Outputs (in outputs/):
    <model>_metrics.json            accuracy, macro-F1 and per-class scores
    <model>_confusion_matrix.png    row-normalized confusion matrix
    <model>_test_predictions.json   per-image labels/predictions for error analysis
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")  # write image files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src import config
from src.data import FoodSubset, get_transforms
from src.engine import get_device, run_inference
from src.models import build_model


def plot_confusion_matrix(cm, title, path):
    """Confusion matrix normalized per true class, so each row sums to 1."""
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(config.NUM_CLASSES), config.CLASSES, rotation=90)
    ax.set_yticks(range(config.NUM_CLASSES), config.CLASSES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)

    # Print the value in each cell that is not ~0, to keep the plot readable
    for i in range(config.NUM_CLASSES):
        for j in range(config.NUM_CLASSES):
            if cm_norm[i, j] >= 0.02:
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                        fontsize=7, color=color)

    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model on the test split")
    parser.add_argument("--model", choices=["scratch", "resnet50"], required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    device = get_device()
    model = build_model(args.model)
    checkpoint = config.CHECKPOINT_DIR / f"{args.model}_best.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.to(device)

    test_set = FoodSubset("test", transform=get_transforms(train=False))
    loader = DataLoader(test_set, batch_size=args.batch_size, num_workers=args.workers)
    _, _, y_true, y_pred = run_inference(model, loader, nn.CrossEntropyLoss(), device)

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, target_names=config.CLASSES,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(config.NUM_CLASSES))

    print(f"{args.model}: test accuracy {accuracy:.4f}, macro-F1 {macro_f1:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=config.CLASSES, digits=3, zero_division=0))

    config.OUTPUT_DIR.mkdir(exist_ok=True)
    with open(config.OUTPUT_DIR / f"{args.model}_metrics.json", "w") as f:
        json.dump({
            "model": args.model,
            "test_accuracy": accuracy,
            "test_macro_f1": macro_f1,
            "per_class": {name: report[name] for name in config.CLASSES},
            "confusion_matrix": cm.tolist(),
        }, f, indent=2)

    with open(config.OUTPUT_DIR / f"{args.model}_test_predictions.json", "w") as f:
        json.dump({
            "paths": [str(test_set.image_path(i)) for i in range(len(test_set))],
            "y_true": np.asarray(y_true).tolist(),
            "y_pred": np.asarray(y_pred).tolist(),
        }, f)

    title = f"{args.model} - test accuracy {accuracy:.3f}, macro-F1 {macro_f1:.3f}"
    plot_confusion_matrix(cm, title, config.OUTPUT_DIR / f"{args.model}_confusion_matrix.png")
    print(f"Saved metrics and plots to {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
