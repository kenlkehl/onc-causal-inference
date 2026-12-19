"""Plot the paired error changes. Requires matplotlib in addition to the analysis stack."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .run import SEEDS

COLUMNS = [
    ("binary", "Binary", "risk percentage points"),
    ("continuous", "Continuous", "noise SD"),
    ("rmst", "RMST", "percentage points of horizon"),
]
ROWS = [
    ("cate", "Patient effect RMSE"),
    ("average", "Study mean RMSE"),
    ("within", "Within-study RMSE"),
]
NAMES = {
    "factor_mse": "MSE losses",
    "factor_head": "Adjusted means",
    "factor_bayes": "Bayesian pairs",
    "all-base": "All three vs baseline",
    "unscaled-base": "Unscaled MSE vs baseline",
}


def make(root, path):
    frame = pd.read_csv(root / "paired.csv", keep_default_na=False)
    frame = frame[
        (frame.split == "fresh") & (frame.panel == "clinical") & (frame.group == "all")
    ]
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": "#152943",
            "axes.unicode_minus": True,
            "axes.edgecolor": "none",
            "xtick.color": "#43536b",
            "ytick.color": "#233b53",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    fig, axs = plt.subplots(3, 3, figsize=(13.2, 8.65))
    fig.subplots_adjust(
        top=0.82, bottom=0.104, left=0.21, right=0.975, wspace=0.19, hspace=0.47
    )
    fig.text(
        0.029,
        0.955,
        "Does each change reduce error on incomplete records?",
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.029,
        0.914,
        "Paired changes in RMSE across 24 new synthetic populations. Points to the left of zero favor the change.",
        fontsize=11.7,
        color="#34506a",
    )
    pooled = "#115E73"
    single = "#c8632b"
    for c, (ot, name, unit) in enumerate(COLUMNS):
        for r, (metric, label) in enumerate(ROWS):
            ax = axs[r, c]
            selected = (
                frame[(frame.ot == ot) & (frame.metric == metric)]
                .set_index("contrast")
                .loc[list(NAMES)]
            )
            per = selected[["d" + str(seed) for seed in SEEDS]].to_numpy(dtype=float)
            val, lo, hi = (
                selected[["difference", "lower", "upper"]].to_numpy(dtype=float).T
            )
            y = np.arange(len(val))[::-1]
            ax.set_ylim(-0.55, y[0] + 0.55)
            ax.axhspan(-0.55, 1.5, facecolor="#eef4f7", zorder=0)
            ax.axvline(0, color="#6a7d91", lw=1.15, zorder=1)
            ax.set_axisbelow(True)
            ax.xaxis.grid(True, color="#d8e0e8", lw=0.6)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.hlines(y, lo, hi, color=pooled, lw=1.7, zorder=3)
            ax.scatter(
                val, y, s=42, c=pooled, zorder=5, edgecolors="white", linewidths=0.8
            )
            for j in range(per.shape[1]):
                ax.scatter(per[:, j], y - 0.23, s=13, c=single, zorder=6, lw=0)
            low = min(lo.min(), per.min(), 0.0)
            high = max(hi.max(), per.max(), 0.0)
            span = high - low
            ax.set_xlim(low - 0.1 * span, high + 0.1 * span)
            ax.set_yticks(
                y, list(NAMES.values()) if c == 0 else [""] * len(y), fontsize=10.7
            )
            ax.tick_params(axis="x", labelsize=9.3)
            if c == 0:
                ax.text(
                    -0.692,
                    1.065,
                    label,
                    transform=ax.transAxes,
                    fontweight="bold",
                    fontsize=12,
                    va="bottom",
                )
            if r == 0:
                ax.set_title(
                    name + "  ·  " + unit, fontsize=10.5, fontweight="bold", pad=12
                )
    labels = [
        Line2D(
            [0],
            [0],
            marker="o",
            ms=6,
            color=pooled,
            lw=1.8,
            label="Pooled change and 95% population interval",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            ms=4,
            color=single,
            lw=0,
            label="Three training sequences",
        ),
    ]
    fig.legend(
        handles=labels,
        loc="lower left",
        bbox_to_anchor=(0.024, 0.035),
        ncol=2,
        frameon=False,
        fontsize=10.3,
    )
    fig.text(
        0.034,
        0.018,
        "The first three rows in each panel average over all settings of the other two factors. Intervals condition on the fitted models.",
        fontsize=9.4,
        color="#40566d",
    )
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("analysis", type=Path)
    p.add_argument("file", type=Path)
    args = p.parse_args()
    make(args.analysis, args.file)
