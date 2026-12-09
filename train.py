"""Train one of the two models on the 20-class Food-101 subset.

Examples:
    python train.py --model scratch
    python train.py --model resnet50

Outputs:
    checkpoints/<model>_best.pt       best weights by validation accuracy
    outputs/<model>_history.json      per-epoch losses/accuracies
    outputs/<model>_run_config.json   the settings used for the run
"""

import argparse
import json

import torch

from src import config
from src.data import get_loaders, seed_everything
from src.engine import fit, get_device
from src.models import build_model, count_parameters, param_groups

# Default hyperparameters per model. The scratch CNN needs many more epochs
# to converge; the pretrained ResNet is close to its best after ~10.
DEFAULTS = {
    "scratch": {"epochs": 40, "lr": 1e-3, "weight_decay": 5e-4},
    "resnet50": {"epochs": 12, "lr": 1e-3, "weight_decay": 1e-4},
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=DEFAULTS.keys(), required=True)
    parser.add_argument("--epochs", type=int, help="override the default epoch count")
    parser.add_argument("--lr", type=float, help="override the default learning rate")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    settings = dict(DEFAULTS[args.model])
    if args.epochs:
        settings["epochs"] = args.epochs
    if args.lr:
        settings["lr"] = args.lr
    settings.update(model=args.model, batch_size=args.batch_size, seed=config.SEED)

    seed_everything()
    config.CHECKPOINT_DIR.mkdir(exist_ok=True)
    config.OUTPUT_DIR.mkdir(exist_ok=True)

    device = get_device()
    loaders = get_loaders(batch_size=args.batch_size, num_workers=args.workers)
    model = build_model(args.model).to(device)
    print(f"Model: {args.model}  ({count_parameters(model):,} trainable parameters)  device: {device}")

    # AdamW with a cosine learning-rate decay over the whole run
    optimizer = torch.optim.AdamW(
        param_groups(model, args.model, settings["lr"]),
        weight_decay=settings["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"])

    with open(config.OUTPUT_DIR / f"{args.model}_run_config.json", "w") as f:
        json.dump(settings, f, indent=2)

    fit(
        model, loaders, optimizer, scheduler,
        epochs=settings["epochs"],
        device=device,
        checkpoint_path=config.CHECKPOINT_DIR / f"{args.model}_best.pt",
        history_path=config.OUTPUT_DIR / f"{args.model}_history.json",
    )


if __name__ == "__main__":
    main()
