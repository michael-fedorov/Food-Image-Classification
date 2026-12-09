"""Model definitions: a CNN trained from scratch and a transfer-learning model."""

import torch.nn as nn
from torchvision import models

from src import config


def conv_block(in_ch, out_ch):
    """Two 3x3 conv layers (with BatchNorm + ReLU), then 2x2 max pooling.

    Each block halves the spatial size and increases the number of channels,
    the usual VGG-style pattern.
    """
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ScratchCNN(nn.Module):
    """Five conv blocks + global average pooling + a small classifier head.

    Input 224x224 -> 112 -> 56 -> 28 -> 14 -> 7 after the five blocks.
    Global average pooling (instead of flattening the 7x7 map) keeps the
    parameter count low, which matters with only ~640 training images/class.
    """

    def __init__(self, num_classes=config.NUM_CLASSES, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
            conv_block(256, 512),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_resnet50(num_classes=config.NUM_CLASSES, pretrained=True):
    """ResNet-50 pretrained on ImageNet, with a new 20-way output layer.

    The whole network is fine-tuned, but the pretrained layers get a smaller
    learning rate than the new head (see param_groups below), so the useful
    ImageNet features are adjusted rather than overwritten.
    """
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def param_groups(model, model_name, lr, backbone_lr_scale=0.1):
    """Optimizer parameter groups.

    For the transfer model the pretrained backbone trains at lr * 0.1 and the
    new fc layer at the full lr. The scratch CNN uses one lr for everything.
    """
    if model_name != "resnet50":
        return [{"params": model.parameters(), "lr": lr}]

    head = list(model.fc.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return [
        {"params": backbone, "lr": lr * backbone_lr_scale},
        {"params": head, "lr": lr},
    ]


def build_model(name):
    """Create a model by name: "scratch" or "resnet50"."""
    if name == "scratch":
        return ScratchCNN()
    if name == "resnet50":
        return build_resnet50()
    raise ValueError(f"Unknown model name: {name}")


def count_parameters(model):
    """Number of trainable parameters (reported for both models)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
