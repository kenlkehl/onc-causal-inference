"""Prediction information limits for an unknown pair of independent fair signs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from .analyze import write
from .oracle_mlp import envelope, tables


def compute():
    out = []
    for n in sorted(
        set(np.rint(np.geomspace(400, 50000, 110)).astype(int)) | {2048, 5000, 20000}
    ):
        for p in (32, 500, 5000):
            for d in (0.036, 0.08, 0.12):
                lower, upper = envelope(int(n), p, d)
                out.append(
                    {
                        "n": int(n),
                        "p": p,
                        "d": d,
                        "lower": 100 * lower,
                        "upper": 100 * upper,
                    }
                )
        tables.cache_clear()
    return out


def make(dest, rows):
    ink = "#162d48"
    muted = "#415970"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "none",
            "axes.labelcolor": ink,
            "ytick.color": muted,
            "xtick.color": muted,
            "text.color": ink,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
        }
    )
    fig, axs = plt.subplots(1, 3, figsize=(13, 5.85), sharey=True)
    fig.subplots_adjust(left=0.069, right=0.98, bottom=0.255, top=0.696, wspace=0.119)
    fig.text(
        0.031,
        0.917,
        "Which interactions are learnable from one study?",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.031,
        0.861,
        "Reduction in expected squared treatment-effect error versus predicting zero. Higher is better.",
        fontsize=12,
        color=muted,
    )
    curves = [
        (0.12, "#00796F", "±12 points"),
        (0.08, "#4056A1", "±8 points"),
        (0.036, "#BF4D14", "±3.6 points"),
    ]
    for index, (ax, p) in enumerate(zip(axs, (32, 500, 5000), strict=True)):
        ax.set_title(
            f"{p:,} predictors", fontsize=13, weight="bold", pad=12, loc="left"
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4eaf1")
        ax.set_xscale("log")
        ax.set_ylim(-3, 103)
        ax.set_xlim(400, 50000)
        ax.set_xticks(
            [500, 2000, 5000, 20000, 50000], labels=["500", "2k", "5k", "20k", "50k"]
        )
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
        for d, c, _ in curves:
            points = [r for r in rows if r["p"] == p and r["d"] == d]
            n, lo, hi = np.asarray(
                [[r[k] for k in ("n", "lower", "upper")] for r in points]
            ).T
            ax.fill_between(n, lo, hi, color=c, alpha=0.145, lw=0)
            ax.plot(n, lo, color=c, lw=2.1)
            ax.plot(n, hi, color=c, lw=1.5, ls=(0, (3, 2)))
        if p == 500:
            ax.set_xlabel("Patients in the study", fontsize=11, labelpad=10)
    handles = [Patch(facecolor=c, label=s) for _, c, s in curves] + [
        Line2D([0], [0], color=ink, lw=2.1, label="Attainable by a simple estimator"),
        Line2D(
            [0],
            [0],
            color=ink,
            lw=1.6,
            ls=(0, (3, 2)),
            label="Upper bound for any estimator",
        ),
    ]
    fig.legend(
        handles=handles,
        ncol=5,
        loc="center left",
        bbox_to_anchor=(0.021, 0.799),
        frameon=False,
        fontsize=10.5,
        columnspacing=1.7,
        handlelength=1.7,
    )
    fig.text(
        0.031,
        0.098,
        "Shaded bands bracket the best possible performance. Each band uses a known effect magnitude and an unknown sign and pair.",
        fontsize=10.5,
    )
    fig.text(
        0.031,
        0.046,
        "Randomized binary outcome with equal allocation probability, independent binary predictors and constant marginal outcome risk of 50%.",
        fontsize=10.5,
        color=muted,
    )
    fig.savefig(dest, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("plot", type=Path)
    args = parser.parse_args()
    rows = compute()
    write(args.csv, rows)
    make(args.plot, rows)
