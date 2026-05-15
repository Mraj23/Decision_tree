"""Stacked variance-partitioning bar chart by ROI.

Reads `results/variance_partition.json` and writes
`results/variance_partition.png`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    results = Path(args.results)
    data = json.loads((results / "variance_partition.json").read_text())

    rois = list(data.keys())
    families = sorted(
        {k.replace("unique_", "") for vals in data.values() for k in vals if k.startswith("unique_")}
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottoms = np.zeros(len(rois))
    width = 0.6
    x = np.arange(len(rois))

    colors = plt.get_cmap("tab10").colors
    for i, fam in enumerate(families):
        vals = np.array([data[roi].get(f"unique_{fam}", 0.0) for roi in rois])
        ax.bar(x, vals, width, bottom=bottoms, color=colors[i % len(colors)], label=fam)
        bottoms = bottoms + vals

    # LRM residual on top
    residuals = np.array([max(0.0, data[roi].get("lrm_residual", 0.0)) for roi in rois])
    if residuals.sum() > 0:
        ax.bar(x, residuals, width, bottom=bottoms, color="lightgray", label="lrm_residual")

    ax.set_xticks(x)
    ax.set_xticklabels(rois)
    ax.set_ylabel("unique held-out $R^2$")
    ax.set_title("Variance partitioning of BOLD by game-state feature family")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = results / "variance_partition.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
