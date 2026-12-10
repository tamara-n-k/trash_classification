"""Evaluate a trained run: per-class report, confusion matrices, bin errors.

Uses the val split by default. Use --split test ONLY for the final evaluation.

Usage:
    python src/scripts/evaluate.py runs/mobilenet_v3_small_20261201_184135

Output (in the run directory): eval_<split>/ with report.txt, per_class.csv,
confusion_classes.png, confusion_bins.png, predictions.csv, bin_errors.csv, metrics.json
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from garbage.bins import BINS, CLASS_IDX_TO_BIN_IDX, CLASSES  # noqa: E402
from garbage.data import GarbageDataset, eval_transform  # noqa: E402
from garbage.models import build_model  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "garbage_classification")
    p.add_argument("--splits", type=Path, default=PROJECT_ROOT / "splits")
    return p.parse_args()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, confs = [], []
    for x, _ in loader:
        probs = model(x.to(device)).softmax(1)
        c, p = probs.max(1)
        preds += p.tolist()
        confs += c.tolist()
    return np.array(preds), np.array(confs)


def plot_confusion(y_true, y_pred, labels, path, title):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    fig, ax = plt.subplots(figsize=(1 + 0.75 * len(labels),) * 2)
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False,
                                                            xticks_rotation=45)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    if args.split == "test":
        print("WARNING: evaluating on TEST. Do this only once, for the final model(s).")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.run_dir / "best.pt", map_location=device)
    model = build_model(ckpt["arch"], len(CLASSES), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])

    ds = GarbageDataset(args.splits / f"{args.split}.csv", args.data_root, eval_transform())
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers)
    y_true = np.array(ds.targets)
    y_pred, conf = predict(model, dl, device)

    to_bin = np.array(CLASS_IDX_TO_BIN_IDX)
    b_true, b_pred = to_bin[y_true], to_bin[y_pred]

    out = args.run_dir / f"eval_{args.split}"
    out.mkdir(exist_ok=True)

    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=3)
    (out / "report.txt").write_text(report)
    pd.DataFrame(classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True)) \
        .T.loc[CLASSES].to_csv(out / "per_class.csv")

    plot_confusion(y_true, y_pred, CLASSES, out / "confusion_classes.png",
                   f"{ckpt['arch']} - {args.split} - 12 classes")
    plot_confusion(b_true, b_pred, BINS, out / "confusion_bins.png",
                   f"{ckpt['arch']} - {args.split} - 4 bins")

    # All predictions (for error analysis and choosing a confidence threshold)
    pd.DataFrame({
        "path": ds.df["path"].values,
        "true": [CLASSES[i] for i in y_true],
        "pred": [CLASSES[i] for i in y_pred],
        "true_bin": [BINS[i] for i in b_true],
        "pred_bin": [BINS[i] for i in b_pred],
        "confidence": conf.round(4),
    }).to_csv(out / "predictions.csv", index=False)

    # Every mistake that sends the object to the wrong bin
    wrong_bin = b_true != b_pred
    pd.DataFrame({
        "path": ds.df["path"][wrong_bin].values,
        "true": [CLASSES[i] for i in y_true[wrong_bin]],
        "pred": [CLASSES[i] for i in y_pred[wrong_bin]],
        "true_bin": [BINS[i] for i in b_true[wrong_bin]],
        "pred_bin": [BINS[i] for i in b_pred[wrong_bin]],
        "confidence": conf[wrong_bin].round(3),
    }).sort_values("confidence", ascending=False).to_csv(out / "bin_errors.csv", index=False)

    metrics = {
        "arch": ckpt["arch"],
        "split": args.split,
        "epoch": ckpt["epoch"],
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "bin_acc": float((b_true == b_pred).mean()),
        "n_class_errors": int((y_true != y_pred).sum()),
        "n_bin_errors": int(wrong_bin.sum()),
        "n_images": len(y_true),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(report)
    print(json.dumps(metrics, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
