# Food-101 Image Classification (CECS 456)

Classifying food images from a 20-class subset of Food-101. The project compares
a CNN trained from scratch with a transfer-learning model (ImageNet-pretrained
ResNet-50, fine-tuned), using the same train/validation/test split for both.

## Selected classes

The 20 classes were picked to include groups that look alike, so the error
analysis has meaningful confusions to study:

| Group | Classes |
|---|---|
| Red meat / pork | steak, filet_mignon, prime_rib, pork_chop, baby_back_ribs |
| Soups | pho, ramen, miso_soup |
| Breakfast | pancakes, waffles, french_toast |
| Desserts | cheesecake, chocolate_cake, tiramisu |
| Raw fish | sushi, sashimi |
| Distinct | pizza, hamburger, french_fries, caesar_salad |

## Data split

| Split | Source | Images per class | Total |
|---|---|---|---|
| Train | official Food-101 train list, minus validation | 638 | 12,760 |
| Validation | 15% of the official train list (stratified, seed 42) | 112 | 2,240 |
| Test | official Food-101 test list | 250 | 5,000 |

The split is saved to `data/split_20class.json` and used by every script, so
both models are trained and tested on exactly the same images. Augmentation is
applied on the fly during training only, so no augmented copies cross splits.

## Setup

Python 3.10+ is required. On a Mac the Apple GPU (MPS) is used automatically;
CUDA or CPU are used otherwise.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Get the data

```bash
python prepare_data.py
```

This downloads Food-101 (about 5 GB) through `torchvision.datasets.Food101`
into `data/`, then writes the split file and prints the per-class counts.

If the download fails on macOS with `CERTIFICATE_VERIFY_FAILED`, Python cannot
find its root certificates. Either run the `Install Certificates.command` that
ships with the python.org installer, or point Python at certifi's bundle:

```bash
pip install certifi
export SSL_CERT_FILE=$(python -m certifi)
```

The same dataset is also on Kaggle ("Food-101", kmader/food41). If you use that
copy, put its `images/` and `meta/` folders inside `data/food-101/` and run
`prepare_data.py` as above (it skips the download when the files are there).

To check that everything is wired up before a long run (about a minute):

```bash
python smoke_test.py
```

## 2. Train

```bash
python train.py --model scratch
python train.py --model resnet50
```

| Setting | Scratch CNN | ResNet-50 |
|---|---|---|
| Epochs | 40 | 12 |
| Optimizer | AdamW, cosine LR decay | AdamW, cosine LR decay |
| Learning rate | 1e-3 | 1e-3 for the new head, 1e-4 for the pretrained backbone |
| Weight decay | 5e-4 | 1e-4 |
| Batch size | 32 | 32 |
| Loss | cross-entropy, label smoothing 0.1 | same |

The best checkpoint by validation accuracy is saved to `checkpoints/`, and
the per-epoch history to `outputs/<model>_history.json`. `--epochs`, `--lr`,
`--batch-size` and `--workers` override the defaults.

## 3. Evaluate and analyze

```bash
python evaluate.py --model scratch
python evaluate.py --model resnet50
python plot_curves.py
python analyze_errors.py --model scratch
python analyze_errors.py --model resnet50
```

Outputs in `outputs/`:

* `<model>_metrics.json`: test accuracy, macro-F1, per-class precision/recall/F1 and the confusion matrix
* `<model>_confusion_matrix.png`: row-normalized confusion matrix
* `learning_curves.png`: training and validation loss/accuracy for both models
* `<model>_errors.png` and `<model>_correct.png`: example wrong and right predictions
* the most-confused class pairs are printed by `analyze_errors.py`

## Results

Test set (5,000 images), from one run of the settings above on an Apple M5 Pro:

| Model | Parameters | Test accuracy | Test macro-F1 |
|---|---|---|---|
| Scratch CNN | 4.7M | 80.2% | 0.799 |
| ResNet-50 (transfer) | 23.5M | 89.6% | 0.896 |

Numbers can shift slightly between runs and hardware because GPU kernels are
not fully deterministic.

## Project layout

```
prepare_data.py     download Food-101 and build the fixed split
train.py            train one model
evaluate.py         test-set metrics and confusion matrix
plot_curves.py      learning curves of both models
analyze_errors.py   most-confused pairs and example grids
smoke_test.py       quick pipeline check
src/config.py       classes, paths and shared settings
src/data.py         dataset, transforms and data loaders
src/models.py       scratch CNN and ResNet-50
src/engine.py       training and inference loops
```

## References

* L. Bossard, M. Guillaumin and L. Van Gool, "Food-101: Mining Discriminative
  Components with Random Forests," ECCV 2014. Dataset:
  https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/
  (Kaggle mirror: https://www.kaggle.com/datasets/kmader/food41)
* K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image
  Recognition," CVPR 2016.
* Pretrained ResNet-50 weights (`IMAGENET1K_V2`) and the Food-101 loader from
  torchvision: https://pytorch.org/vision/stable/models.html
* PyTorch: https://pytorch.org
