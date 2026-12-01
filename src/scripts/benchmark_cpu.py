"""Measure CPU inference latency of the trained models (batch size 1, like the live demo).

Uses the latest run of each architecture in runs/ (or the run dirs you pass).
Only the forward pass is timed (no image loading / preprocessing), after a warm-up.
Close other heavy programs (and don't train at the same time) for stable numbers.

Usage:
    python src/scripts/benchmark_cpu.py
    python src/scripts/benchmark_cpu.py --threads 1          # rough proxy for a weak embedded CPU
    python src/scripts/benchmark_cpu.py runs/resnet18_2026...  # specific runs

Output: printed table + runs/latency_cpu_<threads>threads.csv
"""

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from garbage.bins import CLASSES  # noqa: E402
from garbage.data import IMG_SIZE  # noqa: E402
from garbage.models import ARCHITECTURES, build_model, count_parameters  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="*", type=Path, help="default: latest run per architecture")
    p.add_argument("--threads", type=int, default=None, help="CPU threads (default: PyTorch default)")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--runs", type=Path, default=PROJECT_ROOT / "runs")
    return p.parse_args()


def latest_runs(runs_root: Path) -> list[Path]:
    found = []
    for arch in ARCHITECTURES:
        candidates = sorted(d for d in runs_root.glob(f"{arch}_*") if (d / "best.pt").exists())
        if candidates:
            found.append(candidates[-1])  # names end in a timestamp, so the last one is the newest
        else:
            print(f"(no finished run for {arch}, skipping)")
    return found


@torch.inference_mode()
def benchmark(model, warmup: int, iters: int) -> np.ndarray:
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000)
    return np.array(times)


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    threads = torch.get_num_threads()
    print(f"CPU: {platform.processor() or platform.machine()} | torch {torch.__version__} | "
          f"{threads} threads | {args.iters} iterations, batch size 1, {IMG_SIZE}x{IMG_SIZE}\n")

    rows = []
    for run_dir in args.run_dirs or latest_runs(args.runs):
        ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
        model = build_model(ckpt["arch"], len(CLASSES), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        t = benchmark(model, args.warmup, args.iters)
        rows.append({
            "arch": ckpt["arch"],
            "params_M": round(count_parameters(model) / 1e6, 1),
            "median_ms": round(float(np.median(t)), 1),
            "mean_ms": round(float(t.mean()), 1),
            "p95_ms": round(float(np.percentile(t, 95)), 1),
            "fps": round(1000 / float(np.median(t)), 1),
            "threads": threads,
            "run": run_dir.name,
        })
        print(f"{ckpt['arch']:20s} median {rows[-1]['median_ms']:6.1f} ms  ({rows[-1]['fps']} FPS)")

    df = pd.DataFrame(rows)
    out = args.runs / f"latency_cpu_{threads}threads.csv"
    df.to_csv(out, index=False)
    print("\n" + df.to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
