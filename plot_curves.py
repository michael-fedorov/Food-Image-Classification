"""Plot the learning curves of both models side by side.

Run after training both models:
    python plot_curves.py

Reads outputs/<model>_history.json and writes outputs/learning_curves.png.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config

MODELS = {"scratch": ("Scratch CNN", "tab:orange"), "resnet50": ("ResNet-50 (transfer)", "tab:blue")}


def load_history(name):
    path = config.OUTPUT_DIR / f"{name}_history.json"
    if not path.exists():
        print(f"Skipping {name}: {path} not found (train it first)")
        return None
    with open(path) as f:
        return json.load(f)


def main():
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 5))

    for name, (label, color) in MODELS.items():
        history = load_history(name)
        if history is None:
            continue
        epochs = range(1, len(history["train_loss"]) + 1)

        # Same color per model: dashed = training, solid = validation
        ax_loss.plot(epochs, history["train_loss"], "--", color=color, label=f"{label} train")
        ax_loss.plot(epochs, history["val_loss"], "-", color=color, label=f"{label} val")
        ax_acc.plot(epochs, history["train_acc"], "--", color=color, label=f"{label} train")
        ax_acc.plot(epochs, history["val_acc"], "-", color=color, label=f"{label} val")

        best = max(history["val_acc"])
        print(f"{label}: best val acc {best:.3f} at epoch {history['val_acc'].index(best) + 1}")

    ax_loss.set_title("Loss (cross-entropy, label smoothing 0.1)")
    ax_acc.set_title("Accuracy")
    for ax in (ax_loss, ax_acc):
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    ax_acc.set_ylim(0, 1)

    fig.tight_layout()
    out_path = config.OUTPUT_DIR / "learning_curves.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
