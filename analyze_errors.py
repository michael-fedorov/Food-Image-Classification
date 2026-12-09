"""Error analysis for a trained model (run evaluate.py first).

Example:
    python analyze_errors.py --model resnet50

Prints the most-confused class pairs and saves two image grids to outputs/:
    <model>_errors.png    random misclassified test images (true -> predicted)
    <model>_correct.png   random correctly classified test images
"""

import argparse
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src import config


def most_confused_pairs(cm, top_k=10):
    """Rank class pairs by how often they are mixed up, in either direction.

    Adding cm[i, j] and cm[j, i] treats "steak predicted as filet mignon" and
    "filet mignon predicted as steak" as one look-alike pair.
    """
    pairs = []
    n = cm.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            total = cm[i, j] + cm[j, i]
            if total > 0:
                pairs.append((total, cm[i, j], cm[j, i], i, j))
    pairs.sort(reverse=True)
    return pairs[:top_k]


def image_grid(indices, preds, title, path, cols=6):
    """Show test images with their true and predicted labels."""
    rows = int(np.ceil(len(indices) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.9))

    for ax in axes.flat:
        ax.axis("off")
    for ax, idx in zip(axes.flat, indices):
        true_name = config.CLASSES[preds["y_true"][idx]]
        pred_name = config.CLASSES[preds["y_pred"][idx]]
        image = Image.open(preds["paths"][idx]).convert("RGB")
        ax.imshow(image)
        color = "green" if true_name == pred_name else "red"
        ax.set_title(f"true: {true_name}\npred: {pred_name}", fontsize=8, color=color)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Error analysis on the test predictions")
    parser.add_argument("--model", choices=["scratch", "resnet50"], required=True)
    parser.add_argument("--num-images", type=int, default=24)
    args = parser.parse_args()

    with open(config.OUTPUT_DIR / f"{args.model}_metrics.json") as f:
        cm = np.array(json.load(f)["confusion_matrix"])
    with open(config.OUTPUT_DIR / f"{args.model}_test_predictions.json") as f:
        preds = json.load(f)

    print(f"Most confused class pairs for {args.model} (250 test images per class):")
    print(f"{'pair':<36}{'total':>6}{'a->b':>6}{'b->a':>6}")
    for total, a_to_b, b_to_a, i, j in most_confused_pairs(cm):
        pair = f"{config.CLASSES[i]} / {config.CLASSES[j]}"
        print(f"{pair:<36}{total:>6}{a_to_b:>6}{b_to_a:>6}")

    # Fixed seed so the same examples appear every time the script is run
    rng = random.Random(config.SEED)
    y_true, y_pred = np.array(preds["y_true"]), np.array(preds["y_pred"])
    wrong = np.flatnonzero(y_true != y_pred).tolist()
    right = np.flatnonzero(y_true == y_pred).tolist()

    image_grid(rng.sample(wrong, min(args.num_images, len(wrong))), preds,
               f"{args.model}: misclassified test images",
               config.OUTPUT_DIR / f"{args.model}_errors.png")
    image_grid(rng.sample(right, min(args.num_images, len(right))), preds,
               f"{args.model}: correctly classified test images",
               config.OUTPUT_DIR / f"{args.model}_correct.png")
    print(f"\n{len(wrong)} of {len(y_true)} test images misclassified. Grids saved to {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
