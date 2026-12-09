"""Training and evaluation loops shared by both models."""

import json
import time

import torch
import torch.nn as nn
from tqdm import tqdm


def get_device():
    """Prefer the Apple GPU (MPS), then CUDA, then CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="train", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # Accumulate per-sample sums so the averages are exact
        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)

    return total_loss / seen, correct / seen


@torch.no_grad()
def run_inference(model, loader, criterion, device):
    """Evaluate on a loader. Returns loss, accuracy, true labels and predictions."""
    model.eval()
    total_loss, seen = 0.0, 0
    all_labels, all_preds = [], []

    for images, labels in tqdm(loader, desc="eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item() * labels.size(0)
        seen += labels.size(0)
        all_labels.append(labels.cpu())
        all_preds.append(outputs.argmax(dim=1).cpu())

    y_true = torch.cat(all_labels).numpy()
    y_pred = torch.cat(all_preds).numpy()
    accuracy = float((y_true == y_pred).mean())
    return total_loss / seen, accuracy, y_true, y_pred


def fit(model, loaders, optimizer, scheduler, epochs, device, checkpoint_path, history_path):
    """Train for a fixed number of epochs, keeping the best model on validation.

    The test set is never touched here; it is only used by evaluate.py.
    Per-epoch losses/accuracies are written to history_path (JSON) for the
    learning-curve plots.
    """
    # Label smoothing helps a bit with Food-101's noisy training labels
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_loss, val_acc, _, _ = run_inference(model, loaders["val"], criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(optimizer.param_groups[-1]["lr"])
        scheduler.step()

        # Save whenever validation accuracy improves
        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            marker = "  (saved)"

        print(f"epoch {epoch:2d}/{epochs}  "
              f"train loss {train_loss:.3f} acc {train_acc:.3f} | "
              f"val loss {val_loss:.3f} acc {val_acc:.3f} | "
              f"{time.time() - start:.0f}s{marker}")

        # Rewrite the history every epoch so a stopped run still has its curves
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

    return history
