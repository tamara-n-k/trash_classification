"""Train one architecture with the shared protocol and keep the best model on val.

Same augmentation, loss (class-weighted cross-entropy), optimizer and epochs for
every architecture, so the results are comparable. The best epoch is chosen by
val macro F1. The test set is NOT used here.

Usage:
    python src/scripts/train.py --arch mobilenet_v3_large
    python src/scripts/train.py --arch resnet50 --epochs 15 --batch-size 64
    # Kaggle/Colab: point --data-root at the dataset folder there

Output: runs/<arch>_<timestamp>/ with config.json, history.csv, best.pt, val_metrics.json
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from garbage.bins import CLASS_IDX_TO_BIN_IDX, CLASSES  # noqa: E402
from garbage.data import GarbageDataset, class_weights, eval_transform, train_transform  # noqa: E402
from garbage.models import ARCHITECTURES, build_model, count_parameters, head_parameters  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", required=True, choices=ARCHITECTURES)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4, help="learning rate of the pretrained backbone")
    p.add_argument("--head-lr", type=float, default=1e-3, help="learning rate of the new head")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--no-class-weights", action="store_true", help="plain cross-entropy (for an ablation)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "garbage_classification")
    p.add_argument("--splits", type=Path, default=PROJECT_ROOT / "splits")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "runs")
    p.add_argument("--max-batches", type=int, default=None, help="debug: stop each epoch after N batches")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def bin_accuracy(y_true, y_pred) -> float:
    m = np.array(CLASS_IDX_TO_BIN_IDX)
    return float((m[np.asarray(y_true)] == m[np.asarray(y_pred)]).mean())


def run_epoch(model, loader, criterion, device, optimizer=None, max_batches=None):
    """One pass over the loader. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, n, y_true, y_pred = 0.0, 0, [], []

    with torch.set_grad_enabled(training):
        for i, (x, y) in enumerate(tqdm(loader, leave=False, desc="train" if training else "val")):
            if max_batches is not None and i >= max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            n += len(y)
            y_true += y.tolist()
            y_pred += logits.argmax(1).tolist()

    return {
        "loss": total_loss / n,
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "bin_acc": bin_accuracy(y_true, y_pred),
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = args.out / f"{args.arch}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    # Data
    train_ds = GarbageDataset(args.splits / "train.csv", args.data_root, train_transform())
    val_ds = GarbageDataset(args.splits / "val.csv", args.data_root, eval_transform())
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                     persistent_workers=args.workers > 0)
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True,
                          generator=torch.Generator().manual_seed(args.seed), **loader_kw)
    val_dl = DataLoader(val_ds, shuffle=False, **loader_kw)

    # Model, loss, optimizer
    model = build_model(args.arch, len(CLASSES)).to(device)
    head_ids = {id(p) for p in head_parameters(model, args.arch)}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    head = [p for p in model.parameters() if id(p) in head_ids]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": args.lr}, {"params": head, "lr": args.head_lr}],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    weights = None if args.no_class_weights else class_weights(train_ds.targets).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    n_params = count_parameters(model)
    print(f"{args.arch}: {n_params / 1e6:.1f}M parameters | device: {device} | "
          f"train {len(train_ds)} / val {len(val_ds)} images | run dir: {run_dir}")

    # Training loop
    history, best_f1, start = [], -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_dl, criterion, device, optimizer, args.max_batches)
        va = run_epoch(model, val_dl, criterion, device, max_batches=args.max_batches)
        scheduler.step()

        row = {"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()},
               **{f"val_{k}": v for k, v in va.items()}}
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        improved = va["macro_f1"] > best_f1
        if improved:
            best_f1 = va["macro_f1"]
            torch.save({"arch": args.arch, "classes": CLASSES, "state_dict": model.state_dict(),
                        "epoch": epoch, "val": va}, run_dir / "best.pt")
        print(f"epoch {epoch:2d}/{args.epochs} | train loss {tr['loss']:.3f} acc {tr['acc']:.3f} | "
              f"val loss {va['loss']:.3f} acc {va['acc']:.3f} F1 {va['macro_f1']:.3f} "
              f"bin {va['bin_acc']:.3f}{'  *best*' if improved else ''}")

    # Summary of the best epoch (on val)
    best = max(history, key=lambda r: r["val_macro_f1"])
    summary = {
        "arch": args.arch,
        "parameters": n_params,
        "best_epoch": best["epoch"],
        "val_acc": best["val_acc"],
        "val_macro_f1": best["val_macro_f1"],
        "val_bin_acc": best["val_bin_acc"],
        "train_minutes": round((time.time() - start) / 60, 1),
    }
    (run_dir / "val_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
