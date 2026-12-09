"""Grad-CAM: which part of the image the model looks at for its prediction.

Shows each image (as the model sees it: resized + center crop 224x224) and below it the
Grad-CAM heatmap for the predicted class. Red = regions that pushed the model most toward
that class.

Usage:
    python src/scripts/gradcam.py runs/mobilenet_v3_small_20261201_184135 \
        paper/paper842.jpg battery/battery781.jpg battery/battery102.jpg \
        --out report/figures/gradcam.png

Image paths are relative to data/garbage_classification/.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms as T

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from garbage.bins import CLASSES  # noqa: E402
from garbage.data import IMG_SIZE, eval_transform  # noqa: E402
from garbage.models import build_model  # noqa: E402


def target_layer(model, arch: str):
    """Last convolutional block: the deepest layer that still has a spatial map."""
    if arch.startswith("resnet"):
        return model.layer4[-1]
    return model.features[-1]  # efficientnet / mobilenet


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("images", nargs="+")
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "garbage_classification")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "report" / "figures" / "gradcam.png")
    args = p.parse_args()

    ckpt = torch.load(args.run_dir / "best.pt", map_location="cpu")
    arch = ckpt["arch"]
    model = build_model(arch, len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tf = eval_transform()
    # same geometry as eval_transform, without normalization, for display
    crop = T.Compose([T.Resize(int(IMG_SIZE * 256 / 224)), T.CenterCrop(IMG_SIZE)])
    cam = GradCAM(model=model, target_layers=[target_layer(model, arch)])

    n = len(args.images)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 7.6), dpi=200)
    axes = np.array(axes).reshape(2, n)
    for i, rel in enumerate(args.images):
        img = Image.open(args.data_root / rel).convert("RGB")
        x = tf(img).unsqueeze(0)
        with torch.no_grad():
            probs = model(x).softmax(1)[0]
        conf, idx = probs.max(0)
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(idx))])[0]
        rgb = np.asarray(crop(img), dtype=np.float32) / 255.0
        overlay = show_cam_on_image(rgb, heat, use_rgb=True)

        true = rel.split("/")[0]
        pred = CLASSES[int(idx)]
        ok = pred == true
        axes[0, i].imshow(rgb)
        axes[1, i].imshow(overlay)
        axes[0, i].set_title(f"Real: {true}", fontsize=12)
        axes[1, i].set_title(f"Predicho: {pred} ({conf:.0%})", fontsize=12,
                             color="#1f5014" if ok else "#b3261e", fontweight="bold")
        print(f"{rel}: true={true} pred={pred} conf={conf:.4f}")
    for a in axes.ravel():
        a.axis("off")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, transparent=True)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
