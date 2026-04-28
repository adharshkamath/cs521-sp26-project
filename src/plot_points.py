import csv
import json
import os
import argparse

import matplotlib.pyplot as plt
import numpy as np


def _get_col_names(dataset_log: dict) -> list[str]:
    """Infer column names from the first config dict in dataset_log (matches dataset.data column order)."""
    for iter_data in dataset_log.values():
        for key in ("safety_candidate_cex_configs", "maximality_candidate_cex_configs"):
            configs = iter_data.get(key, {})
            if configs:
                return list(next(iter(configs.values()))[0].keys())
    return []


def _read_dataset(data_path: str, col_names: list[str]) -> tuple[dict, dict]:
    true_pts  = {v: [] for v in col_names}
    false_pts = {v: [] for v in col_names}
    with open(data_path) as f:
        for row in csv.reader(f):
            label = row[-1].strip().lower() == "true"
            bucket = true_pts if label else false_pts
            for v, val in zip(col_names, row):
                bucket[v].append(float(val))
    return true_pts, false_pts


def plot_dataset(expt_dir: str, out_dir: str = None):
    expt_dir = os.path.abspath(expt_dir)

    with open(os.path.join(expt_dir, "dataset_log.json")) as f:
        dataset_log = json.load(f)

    col_names = _get_col_names(dataset_log)
    if not col_names:
        print("No configs found in dataset_log.json")
        return

    true_pts, false_pts = _read_dataset(os.path.join(expt_dir, "dataset.data"), col_names)

    if out_dir is None:
        out_dir = os.path.join(expt_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)

    n_true  = len(true_pts[col_names[0]])
    n_false = len(false_pts[col_names[0]])
    title_base = f"{os.path.basename(expt_dir)}  —  {n_true} True, {n_false} False  ({n_true + n_false} total)"

    rng = np.random.default_rng(0)

    for var in col_names:
        fig, ax = plt.subplots(figsize=(10, 2))
        for vals, color, label in [
            (false_pts[var], "tab:red",  "False"),
            (true_pts[var],  "tab:green", "True"),
        ]:
            if vals:
                jitter = rng.uniform(-0.3, 0.3, len(vals))
                ax.scatter(vals, jitter, c=color, label=label, alpha=0.5, s=8, linewidths=0)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.set_xlabel(var)
        ax.set_yticks([])
        ax.legend(fontsize=8, markerscale=2, loc="upper right")
        ax.set_title(title_base, fontsize=9)
        fig.tight_layout()

        out_path = os.path.join(out_dir, f"{var}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Saved {out_path}")

    pairs_dir = os.path.join(out_dir, "pairs")
    os.makedirs(pairs_dir, exist_ok=True)

    for vx, vy in ((a, b) for i, a in enumerate(col_names) for b in col_names[i + 1:]):
        fig, ax = plt.subplots(figsize=(5, 5))
        for pts, color, label in [
            (false_pts, "tab:red",   "False"),
            (true_pts,  "tab:green", "True"),
        ]:
            ax.scatter(pts[vx], pts[vy], c=color, label=label, alpha=0.4, s=8, linewidths=0)
        ax.set_xlabel(vx)
        ax.set_ylabel(vy)
        ax.legend(fontsize=8, markerscale=2)
        ax.set_title(title_base, fontsize=8)
        fig.tight_layout()

        out_path = os.path.join(pairs_dir, f"{vx}_vs_{vy}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot explored config space from dataset.data (one file per feature)."
    )
    parser.add_argument("expt_dir", help="Path to the experiment directory")
    parser.add_argument("-o", "--output-dir", help="Directory to write plots into (default: <expt_dir>/plots)")
    args = parser.parse_args()

    plot_dataset(args.expt_dir, args.output_dir)
