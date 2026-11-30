"""Create fixed, stratified train/val/test splits (70/15/15) for the garbage dataset.

- Exact duplicate images (same MD5) are reduced to one copy, so the same image
  can never appear in both train and test.
- Images that appear with two different labels are dropped entirely.
- Paths in the CSVs are relative to the dataset root, so the same CSVs work on
  every machine (local, Kaggle, Colab) as long as you pass the right root.

Output: splits/{train,val,test}.csv and splits/removed.csv
Usage:  python src/scripts/make_splits.py
"""

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data" / "garbage_classification"
OUT_DIR = PROJECT_ROOT / "splits"


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    rows = [
        {"path": p.relative_to(DATA_ROOT).as_posix(), "label": p.parent.name, "md5": md5(p)}
        for p in sorted(DATA_ROOT.glob("*/*.jpg"))
    ]
    df = pd.DataFrame(rows)
    print(f"Found {len(df)} images in {df['label'].nunique()} classes")

    # Drop images whose identical copies carry different labels
    labels_per_hash = df.groupby("md5")["label"].nunique()
    conflicting = labels_per_hash[labels_per_hash > 1].index
    removed_conflict = df[df["md5"].isin(conflicting)].assign(reason="conflicting labels")
    df = df[~df["md5"].isin(conflicting)]

    # Keep one copy of each exact duplicate
    dup_mask = df.duplicated("md5", keep="first")
    removed_dup = df[dup_mask].assign(reason="exact duplicate")
    df = df[~dup_mask]

    removed = pd.concat([removed_conflict, removed_dup])
    print(f"Removed {len(removed_conflict)} images with conflicting labels, "
          f"{len(removed_dup)} exact duplicates -> {len(df)} images left")

    # 70 / 15 / 15, stratified by class
    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=SEED)

    OUT_DIR.mkdir(exist_ok=True)
    for name, split in [("train", train), ("val", val), ("test", test)]:
        split.sort_values("path")[["path", "label"]].to_csv(OUT_DIR / f"{name}.csv", index=False)
    removed[["path", "label", "reason"]].to_csv(OUT_DIR / "removed.csv", index=False)

    summary = pd.DataFrame({
        "train": train["label"].value_counts(),
        "val": val["label"].value_counts(),
        "test": test["label"].value_counts(),
    }).sort_index()
    summary.loc["TOTAL"] = summary.sum()
    print(summary.to_string())
    print(f"\nSaved splits to {OUT_DIR}")


if __name__ == "__main__":
    main()
