"""Query-by-modifier enrichment heatmaps, one PNG per bank x cohort (all-query banks).

Reads query_modifier_enrichment.csv and query_modifier_assignment.csv written by
``reevaluate.py combine``. Color is log2 E on a diverging blue (depleted) / gray (E = 1,
random retrieval) / red (enriched) scale clipped at E = 1/4 and 4. Outlined cells are the
one-to-one matched pairs, labelled with their E.

Needs matplotlib (not an OCI dependency); any Python >= 3.9 with pandas and matplotlib works:
    /usr/local/bin/python3 plot_heatmaps.py --out-dir artifacts/method10_metric_reevaluation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

BANKS = ["Q0", "lasso_max", "lasso_lme_0.05", "l0_max", "l0_lme_0.05", "m10_production"]
TITLES = {"Q0": "Q0 (untrained start)", "lasso_max": "DINA + LASSO, Max (all 5 queries)",
          "lasso_lme_0.05": "DINA + LASSO, LME 0.05 (all 5 queries)", "l0_max": "DINA, lambda = 0, Max",
          "l0_lme_0.05": "DINA, lambda = 0, LME 0.05", "m10_production": "Production Method 10 (repeat-0 pairing)"}
CMAP = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#b8292a"])
NORM = Normalize(vmin=-2, vmax=2)
TEXT, MUTED = "#191919", "#666666"


def colorbar(fig, axes, label="enrichment E = P@50 / prevalence"):
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=axes, shrink=0.6, pad=0.02)
    bar.set_ticks([-2, -1, 0, 1, 2])
    bar.set_ticklabels(["<=0.25", "0.5", "1 (random)", "2", ">=4"])
    bar.set_label(label, color=TEXT)
    bar.outline.set_visible(False)


def panel(ax, matrix, matched, xlabels, ylabels, annotate_size=6):
    ax.imshow(np.log2(np.clip(matrix, 1 / 4, 4)), cmap=CMAP, norm=NORM, aspect="auto")
    for (r, c), value in matched.items():
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=TEXT, linewidth=1.4))
        ax.text(c, r, f"{value:.1f}", ha="center", va="center", fontsize=annotate_size, color=TEXT)
    ax.set_xticks(range(len(xlabels)), xlabels, fontsize=6, rotation=45, ha="right", color=MUTED)
    ax.set_yticks(range(len(ylabels)), ylabels, fontsize=6, color=MUTED)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def five_modifier(cohort, bank, enr, assign, out):
    mods = list(enr.modifier.drop_duplicates())
    runs = enr[["outer_fold", "repeat"]].drop_duplicates().sort_values(["outer_fold", "repeat"])
    folds, repeats = sorted(runs.outer_fold.unique()), sorted(runs.repeat.unique())
    fig, axes = plt.subplots(len(folds), len(repeats), figsize=(2.1 * len(repeats) + 1.4, 2.0 * len(folds) + 0.8),
                             squeeze=False, layout="constrained")
    for i, fold in enumerate(folds):
        for j, rep in enumerate(repeats):
            ax = axes[i, j]
            g = enr[(enr.outer_fold == fold) & (enr.repeat == rep)]
            if g.empty:
                ax.axis("off")
                continue
            m = g.pivot(index="query_id", columns="modifier", values="enrichment")[mods]
            a = assign[(assign.outer_fold == fold) & (assign.repeat == rep) & assign.matched]
            matched = {(list(m.index).index(int(r.matched_query_id)), mods.index(r.modifier)): r.matched_enrichment
                       for r in a.itertuples()}
            panel(ax, m.to_numpy(), matched, mods if i == len(folds) - 1 else [""] * len(mods),
                  [f"q{k}" for k in m.index] if j == 0 else [""] * len(m))
            ax.set_title(f"fold {fold}, repeat {rep}" if len(repeats) > 1 else f"fold {fold}", fontsize=7, color=TEXT)
    fig.suptitle(f"{cohort}: {TITLES[bank]} - query x modifier enrichment (outlined = matched)",
                 fontsize=9, color=TEXT)
    colorbar(fig, axes)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def single_modifier(cohort, bank, enr, assign, out):
    runs = enr[["outer_fold", "repeat"]].drop_duplicates().sort_values(["outer_fold", "repeat"])
    rows, labels, matched = [], [], {}
    for r, run in enumerate(runs.itertuples()):
        g = enr[(enr.outer_fold == run.outer_fold) & (enr.repeat == run.repeat)].sort_values("query_id")
        rows.append(g.enrichment.to_numpy())
        labels.append(f"fold {run.outer_fold} rep {run.repeat}")
        a = assign[(assign.outer_fold == run.outer_fold) & (assign.repeat == run.repeat) & assign.matched]
        for x in a.itertuples():
            matched[(r, int(x.matched_query_id))] = x.matched_enrichment
    fig, ax = plt.subplots(figsize=(5.2, 0.22 * len(rows) + 1.4), layout="constrained")
    panel(ax, np.vstack(rows), matched, [f"q{k}" for k in range(len(rows[0]))], labels, annotate_size=6)
    ax.set_title(f"{cohort}: {TITLES[bank]}\nPD-L1 enrichment per query (outlined = best-of-five match)",
                 fontsize=8, color=TEXT)
    colorbar(fig, ax, label="E = P@50 / prevalence")
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    enr = pd.read_csv(out / "query_modifier_enrichment.csv")
    assign = pd.read_csv(out / "query_modifier_assignment.csv")
    (out / "heatmaps").mkdir(exist_ok=True)
    for cohort in enr.cohort.unique():
        for bank in BANKS:
            e = enr[(enr.cohort == cohort) & (enr.bank == bank) & (enr.variant == "all")]
            a = assign[(assign.cohort == cohort) & (assign.bank == bank) & (assign.variant == "all")]
            if e.empty:
                continue
            path = out / "heatmaps" / f"heatmap_{cohort}_{bank}.png"
            (five_modifier if e.modifier.nunique() > 1 else single_modifier)(cohort, bank, e, a, path)
            print(path)


if __name__ == "__main__":
    main()
