"""Collect the val results of all evaluated runs and summarize them per architecture.

Reads runs/*/eval_val/metrics.json and runs/*/config.json. For architectures with
several seeds it reports mean ± standard deviation.

Usage:
    python src/scripts/summarize_runs.py

Output: printed tables + runs/summary_runs.csv (one row per run)
        and runs/summary_by_arch.csv (mean/std per architecture)
"""

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS = PROJECT_ROOT / "runs"
METRICS = ["acc", "macro_f1", "bin_acc", "n_class_errors", "n_bin_errors"]


def main():
    rows = []
    for metrics_file in sorted(RUNS.glob("*/eval_val/metrics.json")):
        run_dir = metrics_file.parents[1]
        m = json.loads(metrics_file.read_text())
        cfg = json.loads((run_dir / "config.json").read_text())
        rows.append({"arch": m["arch"], "seed": cfg["seed"], "best_epoch": m["epoch"],
                     **{k: m[k] for k in METRICS}, "run": run_dir.name})

    runs = pd.DataFrame(rows).sort_values(["arch", "seed"])
    runs.to_csv(RUNS / "summary_runs.csv", index=False)
    print("Per run:\n" + runs.to_string(index=False, float_format="%.4f") + "\n")

    by_arch = runs.groupby("arch")[METRICS].agg(["mean", "std", "min", "max"])
    by_arch.insert(0, ("n_seeds", ""), runs.groupby("arch").size())
    by_arch.to_csv(RUNS / "summary_by_arch.csv")

    print("Per architecture (mean ± std over seeds):")
    for arch, g in runs.groupby("arch"):
        parts = []
        for k in METRICS:
            mean, std = g[k].mean(), g[k].std()
            fmt = "{:.1f}" if k.startswith("n_") else "{:.4f}"
            parts.append(f"{k} {fmt.format(mean)}" + (f" ± {fmt.format(std)}" if len(g) > 1 else ""))
        print(f"  {arch:20s} (n={len(g)})  " + " | ".join(parts))


if __name__ == "__main__":
    main()
