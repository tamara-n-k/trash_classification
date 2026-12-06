"""Preprocesamiento de imágenes del mundo real y regla opcional de descarte seguro.

Convierte archivos de imagen (JPG/PNG/WEBP de cámara/celular) o frames BGR de OpenCV
al tensor normalizado (1, 3, 224, 224) en RGB usado durante el entrenamiento, sin
modificar ningún archivo base en src/garbage/.
"""

import sys
from pathlib import Path
from typing import Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from garbage.bins import CLASS_TO_BIN, CLASSES  # noqa: E402
from garbage.data import eval_transform  # noqa: E402

CONFIDENCE_THRESHOLD = 0.75
SAFE_FALLBACK_BIN = "negro"
_TRANSFORM = eval_transform()


def preprocess_pil(image: Image.Image, add_batch_dim: bool = True) -> torch.Tensor:
    """Corrige orientación EXIF, fuerza RGB y aplica resize + center crop + normalización."""
    image = ImageOps.exif_transpose(image)
    if image.mode != "RGB":
        image = image.convert("RGB")
    tensor = _TRANSFORM(image)  # (3, 224, 224)
    return tensor.unsqueeze(0) if add_batch_dim else tensor


def load_and_preprocess(image_path: Union[str, Path], add_batch_dim: bool = True) -> torch.Tensor:
    """Lee una imagen desde disco y la transforma al tensor listo para inferencia."""
    with Image.open(image_path) as img:
        return preprocess_pil(img, add_batch_dim=add_batch_dim)


def preprocess_bgr_frame(frame_bgr: np.ndarray, add_batch_dim: bool = True) -> torch.Tensor:
    """Convierte un frame NumPy en formato BGR (OpenCV) al tensor RGB de la red."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Se esperaba un frame BGR con dimensiones (H, W, 3).")
    frame_rgb = frame_bgr[:, :, ::-1].copy()
    pil_img = Image.fromarray(frame_rgb, mode="RGB")
    return preprocess_pil(pil_img, add_batch_dim=add_batch_dim)


@torch.no_grad()
def predict_with_safe_fallback(
    model: nn.Module,
    tensor: torch.Tensor,
    threshold: float = CONFIDENCE_THRESHOLD,
    fallback_bin: str = SAFE_FALLBACK_BIN,
) -> dict:
    """Ejecuta inferencia aplicando descarte seguro a caneca negra si confidence < threshold."""
    probs = model(tensor).softmax(dim=1)
    conf, pred_idx = probs.max(dim=1)
    conf_val = float(conf.item())
    pred_class = CLASSES[int(pred_idx.item())]
    raw_bin = CLASS_TO_BIN[pred_class]
    is_confident = conf_val >= threshold
    final_bin = raw_bin if is_confident else fallback_bin

    return {
        "pred_class": pred_class,
        "confidence": conf_val,
        "raw_bin": raw_bin,
        "final_bin": final_bin,
        "fallback_triggered": not is_confident,
    }
