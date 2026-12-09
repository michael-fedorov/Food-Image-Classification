# Food-101 Image Classification (CECS 456)

Classifying food images from a 20-class subset of Food-101. The project compares
a small CNN trained from scratch against a transfer-learning model (a pretrained
ResNet fine-tuned on the same data), using the same train/validation/test split
for both.

Work in progress. Setup, training and evaluation instructions will be added as
the code is written.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
