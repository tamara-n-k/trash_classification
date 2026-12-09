"""The architectures we compare, all ImageNet-pretrained from torchvision."""

import torch.nn as nn
from torchvision import models

ARCHITECTURES = ["resnet50", "resnet18", "efficientnet_b0", "mobilenet_v3_large", "mobilenet_v3_small"]


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Load a pretrained backbone and replace its last layer with a new 12-class head."""
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {name!r}, choose from {ARCHITECTURES}")
    model = models.get_model(name, weights="DEFAULT" if pretrained else None)

    if name.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:  # efficientnet / mobilenet: last element of model.classifier is the Linear layer
        old = model.classifier[-1]
        model.classifier[-1] = nn.Linear(old.in_features, num_classes)
    return model


def head_parameters(model: nn.Module, name: str):
    """Parameters of the new classification head (trained with a higher learning rate)."""
    return model.fc.parameters() if name.startswith("resnet") else model.classifier[-1].parameters()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
