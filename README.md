# Trash Classifier

Real-time trash classifier for the final project of the subject "Visión de Máquinas" at UNAL university.
A camera captures one object at a time, a CNN classifies it into one of 12 material
classes, and the interface tells the user which bin (caneca) it belongs in.

We compare five transfer-learning architectures (ResNet-50, ResNet-18,
EfficientNet-B0, MobileNetV3-Large, MobileNetV3-Small) on accuracy **and** CPU latency.

**Final model: MobileNetV3-Small** (run `runs/mobilenet_v3_small_20261201_184135`). We chose it
because the bin should later run on embedded hardware: it has 1.5M parameters and needs 3.3 ms
per image on one CPU thread, at 98.9% bin accuracy on val. All results and the reasoning are in
[docs/results.md](docs/results.md).

## 1. Setup environment

```bash
conda create -n trash python=3.12 -y
conda activate trash
pip install -r requirements.txt
```

On Linux, the default `torch` wheel includes CUDA. Check that the GPU is visible:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## 2. Download the dataset

```bash
python src/scripts/download_kaggle.py
```

Downloads [Garbage Classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)
(12 classes, 15,515 images) with `kagglehub` and creates the link
`data/ -> ~/.cache/kagglehub/...`. If the cached folder is empty, the script
downloads it again.

> **Careful:** `data/` is a symlink. Deleting files inside it deletes the real
> files in the cache.

## 3. Train / val / test splits

The splits are already committed in `splits/`. **Use these files, don't create your own split**,
so that all results are comparable. Only regenerate them if the dataset changes:

```bash
python src/scripts/make_splits.py
```

- Stratified 70 / 15 / 15, seed 42.
- Exact duplicates (same MD5) are reduced to one copy (16 removed), so no image is
  in both train and test.
- Images that appear with two different labels are dropped (6 removed).
- All removed files and the reason are listed in `splits/removed.csv`.
- Paths in the CSVs are relative to `data/garbage_classification/`. On Kaggle/Colab
  only the root folder changes.

| Class | train | val | test |
|---|---:|---:|---:|
| battery | 661 | 142 | 142 |
| biological | 689 | 148 | 148 |
| brown-glass | 425 | 91 | 91 |
| cardboard | 624 | 134 | 133 |
| clothes | 3727 | 799 | 798 |
| green-glass | 430 | 92 | 92 |
| metal | 538 | 115 | 115 |
| paper | 735 | 157 | 158 |
| plastic | 604 | 129 | 130 |
| shoes | 1384 | 296 | 297 |
| trash | 488 | 105 | 104 |
| white-glass | 540 | 116 | 116 |
| **Total** | **10,845** | **2,324** | **2,324** |

The data is strongly imbalanced: `clothes` has about 9 times as many images as
`brown-glass`. We therefore use a class-weighted loss and report macro F1, not
only accuracy.

**Rule:** all decisions (model choice, hyperparameters, thresholds) are made on
`val`. `test` is evaluated **once**, at the end.

## 4. Class-to-bin mapping

The model predicts one of the 12 classes; a fixed lookup table turns that into a
bin. The table is used both for the **bin accuracy** metric and for the demo
interface, so everyone must use this one.

Based on the Colombian color code, Resolución 2184 de 2019 (white = recyclable,
green = organic, black = non-recyclable):

| Bin | Classes | Reason |
|---|---|---|
| ⚪ **Blanco** (recyclable) | plastic, paper, cardboard, metal, white-glass, green-glass, brown-glass | Standard recyclable materials. All glass colors go to the same bin, so confusing them is not a bin error. |
| ⚪ **Blanco** (recyclable) | clothes, shoes | Textiles can be reused or recycled. Putting them in the white bin keeps them out of landfill (black). |
| 🟢 **Verde** (organic) | biological | Food and organic waste. |
| ⚫ **Negro** (non-recyclable) | trash | Mixed, non-recyclable items. |
| 🔴 **Peligro** (posconsumo) | battery | Batteries go in no ordinary bin, only in special collection points. Handled as a separate warning in the interface. |

Known limitation: the white bin assumes that paper and cardboard are clean and
dry. If they are dirty, they belong in the black bin, and the model can't see the
difference.

## 5. Training

All five architectures use the same protocol: ImageNet-pretrained weights,
the same augmentation, class-weighted cross-entropy, AdamW (backbone lr 1e-4,
head lr 1e-3), cosine schedule, 15 epochs, batch size 64. The best epoch is chosen by **val macro F1**.

```bash
python src/scripts/train.py --arch mobilenet_v3_small

# all five, one after another
for a in mobilenet_v3_small mobilenet_v3_large efficientnet_b0 resnet18 resnet50; do
    python src/scripts/train.py --arch $a
done
```

Each run writes `runs/<arch>_<timestamp>/`:

- `config.json`: all settings
- `history.csv`: metrics per epoch
- `val_metrics.json`: summary of the best epoch
- `best.pt`: model weights (not in git)

Quick test that everything runs: `--epochs 1 --max-batches 5`.
On Kaggle/Colab: `--data-root <path to garbage_classification>`.

Shared code lives in `src/garbage/` (`bins.py` for classes and the bin mapping,
`data.py` for the dataset and transforms, `models.py` for the architectures).

## Project structure

```
proyecto_final/
├── data/              # symlink to the kagglehub cache (not in git)
├── splits/            # fixed train/val/test CSVs (in git)
├── src/garbage/       # shared code: bins, data, models
├── src/scripts/       # download_kaggle.py, make_splits.py, train.py, evaluate.py, benchmark_cpu.py, gradcam.py
├── runs/              # training outputs
├── notebooks/
├── report/            # LaTeX report
├── requirements.txt
└── environment.yml
```

