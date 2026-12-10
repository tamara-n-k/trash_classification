import sys
from pathlib import Path

import gradio as gr
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from garbage.bins import BINS, CLASS_IDX_TO_BIN_IDX, CLASSES
from garbage.data import eval_transform
from garbage.models import build_model

torch.set_num_threads(2)  # lo más rápido según results.md
UMBRAL = 0.75

CKPT = PROJECT_ROOT / "runs" / "mobilenet_v3_small_20261201_184135" / "best.pt"  # modelo final
ckpt = torch.load(CKPT, map_location="cpu")
modelo = build_model(ckpt["arch"], len(CLASSES), pretrained=False)
modelo.load_state_dict(ckpt["state_dict"])
modelo.eval()

transform = eval_transform()

@torch.inference_mode()
def clasificar(imagen):
    if imagen is None:
        return "Sube una imagen", {}
    x = transform(imagen.convert("RGB")).unsqueeze(0)
    probs = modelo(x).softmax(1)[0]
    conf, idx = probs.max(0)
    idx = int(idx)
    clase = CLASSES[idx]
    caneca = BINS[CLASS_IDX_TO_BIN_IDX[idx]]
    if conf < UMBRAL:
        veredicto = f"No estoy seguro ({conf:.0%})"
    else:
        veredicto = f"Caneca {caneca.upper()}  ·  {clase} ({conf:.0%})"
    return veredicto, {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}

gr.Interface(
    fn=clasificar,
    inputs=gr.Image(type="pil", sources=["upload", "webcam"]),
    outputs=[gr.Textbox(label="Resultado"),
             gr.Label(num_top_classes=5, label="Probabilidades")],
    title="Clasificador de residuos",
).launch()