"""Dataset and transforms. Same preprocessing for all architectures."""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .bins import CLASSES

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_transform() -> T.Compose:
    return T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform() -> T.Compose:
    return T.Compose([
        T.Resize(int(IMG_SIZE * 256 / 224)),
        T.CenterCrop(IMG_SIZE),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class GarbageDataset(Dataset):
    """Reads a split CSV (columns: path, label); paths are relative to data_root."""

    def __init__(self, csv_path: Path, data_root: Path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.data_root = Path(data_root)
        self.transform = transform
        self.targets = [CLASSES.index(lbl) for lbl in self.df["label"]]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i):
        img = Image.open(self.data_root / self.df["path"].iloc[i]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.targets[i]


def class_weights(targets: list[int], num_classes: int = len(CLASSES)) -> torch.Tensor:
    """Inverse-frequency weights, normalized so a balanced dataset gives all 1.0."""
    counts = torch.bincount(torch.tensor(targets), minlength=num_classes).float()
    return counts.sum() / (num_classes * counts)
