"""Evalúa el modelo entrenado sobre fotografías reales en test_images/photos/.

Compara la asignación directa del modelo contra la política de descarte seguro
(confidence < 0.75 -> caneca 'negro' / no aprovechables).

Uso:
    python preprocessing/evaluate_real.py
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from garbage.bins import BINS, CLASS_IDX_TO_BIN_IDX, CLASSES  # noqa: E402
from garbage.models import build_model  # noqa: E402
from preprocessing.pipeline import (  # noqa: E402
    CONFIDENCE_THRESHOLD,
    SAFE_FALLBACK_BIN,
    load_and_preprocess,
    predict_with_safe_fallback,
)

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
NORMALIZED_TO_CLASS = {c.replace("-", "").lower(): c for c in CLASSES}


def infer_label_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = re.sub(r"[^a-zA-Z]", "", stem).lower()
    if cleaned not in NORMALIZED_TO_CLASS:
        raise ValueError(
            f"No se pudo mapear el archivo '{filename}' (clave='{cleaned}') a ninguna clase válida: {CLASSES}"
        )
    return NORMALIZED_TO_CLASS[cleaned]


def build_labels_df(images_dir: Path) -> pd.DataFrame:
    files = sorted(
        f.name for f in images_dir.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTS
    )
    if not files:
        raise FileNotFoundError(f"No se encontraron imágenes en {images_dir}")
    rows = [{"filename": fname, "label": infer_label_from_filename(fname)} for fname in files]
    return pd.DataFrame(rows)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "mobilenet_v3_large_20261130_200646",
    )
    p.add_argument("--images-dir", type=Path, default=PROJECT_ROOT / "test_images" / "photos")
    p.add_argument("--labels-csv", type=Path, default=PROJECT_ROOT / "test_images" / "labels.csv")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "test_images" / "results")
    p.add_argument("--threshold", type=float, default=CONFIDENCE_THRESHOLD)
    return p.parse_args()


def plot_confusion(y_true, y_pred, labels, path, title):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    fig, ax = plt.subplots(figsize=(1 + 0.75 * len(labels),) * 2)
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def main():
    args = parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = build_labels_df(args.images_dir)
    df.to_csv(args.labels_csv, index=False)

    ckpt = torch.load(args.run_dir / "best.pt", map_location=device)
    model = build_model(ckpt["arch"], len(CLASSES), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    y_true, y_pred, confs, raw_bins, final_bins, fallbacks = [], [], [], [], [], []
    for _, row in df.iterrows():
        img_path = args.images_dir / row["filename"]
        tensor = load_and_preprocess(img_path, add_batch_dim=True).to(device)
        res = predict_with_safe_fallback(model, tensor, threshold=args.threshold)
        y_true.append(CLASSES.index(row["label"]))
        y_pred.append(CLASSES.index(res["pred_class"]))
        confs.append(res["confidence"])
        raw_bins.append(res["raw_bin"])
        final_bins.append(res["final_bin"])
        fallbacks.append(res["fallback_triggered"])

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    confs = np.array(confs)

    to_bin = np.array(CLASS_IDX_TO_BIN_IDX)
    b_true = to_bin[y_true]
    b_raw = np.array([BINS.index(b) for b in raw_bins])
    b_safe = np.array([BINS.index(b) for b in final_bins])

    args.out_dir.mkdir(parents=True, exist_ok=True)

    present_class_ids = sorted(set(y_true.tolist()))
    present_class_names = [CLASSES[i] for i in present_class_ids]

    report = classification_report(
        y_true, y_pred, labels=present_class_ids, target_names=present_class_names, digits=3, zero_division=0
    )
    (args.out_dir / "report.txt").write_text(report)

    plot_confusion(
        y_true, y_pred, CLASSES, args.out_dir / "confusion_classes.png",
        f"{ckpt['arch']} - Real Photos ({len(df)} imgs) - 12 classes"
    )
    plot_confusion(
        b_true, b_raw, BINS, args.out_dir / "confusion_bins_raw.png",
        f"{ckpt['arch']} - Real Photos - Bins (Sin filtro)"
    )
    plot_confusion(
        b_true, b_safe, BINS, args.out_dir / "confusion_bins_safe.png",
        f"{ckpt['arch']} - Real Photos - Bins (Descarte seguro < {args.threshold})"
    )

    results_df = pd.DataFrame({
        "filename": df["filename"],
        "true_class": [CLASSES[i] for i in y_true],
        "pred_class": [CLASSES[i] for i in y_pred],
        "true_bin": [BINS[i] for i in b_true],
        "raw_bin": raw_bins,
        "safe_bin": final_bins,
        "confidence": np.round(confs, 4),
        "fallback_used": fallbacks,
        "correct_raw_bin": b_true == b_raw,
        "correct_safe_bin": b_true == b_safe,
    })
    results_df.to_csv(args.out_dir / "predictions.csv", index=False)

    # Contaminación = enviar algo que NO es negro hacia blanco o verde
    raw_contamination = int(((b_raw != BINS.index("negro")) & (b_true != b_raw)).sum())
    safe_contamination = int(((b_safe != BINS.index("negro")) & (b_true != b_safe)).sum())

    metrics = {
        "arch": ckpt["arch"],
        "n_images": len(y_true),
        "evaluated_classes": present_class_names,
        "omitted_classes": sorted(set(CLASSES) - set(present_class_names)),
        "acc_classes": float(accuracy_score(y_true, y_pred)),
        "macro_f1_evaluated_classes": float(
            f1_score(y_true, y_pred, labels=present_class_ids, average="macro", zero_division=0)
        ),
        "bin_acc_raw": float((b_true == b_raw).mean()),
        "bin_errors_raw": int((b_true != b_raw).sum()),
        "contamination_errors_raw": raw_contamination,
        "confidence_threshold": args.threshold,
        "safe_fallback_bin": SAFE_FALLBACK_BIN,
        "fallback_count": int(sum(fallbacks)),
        "bin_acc_with_safe_fallback": float((b_true == b_safe).mean()),
        "bin_errors_with_safe_fallback": int((b_true != b_safe).sum()),
        "contamination_errors_with_safe_fallback": safe_contamination,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("\n=== MÉTRICAS GENERALES (RAW vs. DESCARTE SEGURO) ===")
    print(json.dumps(metrics, indent=2))
    print("\n=== DETALLE POR IMAGEN ===")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
