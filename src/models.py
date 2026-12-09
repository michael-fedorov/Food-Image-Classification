"""Model definitions: a CNN trained from scratch and a transfer-learning model."""

import torch.nn as nn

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


def count_parameters(model):
    """Number of trainable parameters (reported for both models)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
