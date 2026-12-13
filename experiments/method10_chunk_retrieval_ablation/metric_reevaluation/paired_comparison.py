"""Paired differences B - Q0 on identical outer folds and repeats (descriptive).

Reads bank_summary.csv (``reevaluate.py combine``) and writes paired_vs_q0.csv. The interval
is a t-interval over the five outer-fold means of the paired differences (repeats averaged
within fold; 4 df). The folds share training patients, so it is descriptive, not a test.
Production Method 10 is paired with repeat 0 only (5 pairs).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["matched_macro_enrichment", "n_enriched_modifiers", "assigned_macro_ap", "oracle_macro_best_ap",
           "balanced_matched_macro_enrichment", "pooled_macro_enrichment"]
COMPARISONS = [("lasso_max", "all"), ("lasso_lme_0.05", "all"), ("lasso_max", "selected"),
               ("lasso_lme_0.05", "selected"), ("l0_max", "all"), ("l0_lme_0.05", "all"), ("m10_production", "all")]


def rows(bank: pd.DataFrame) -> list:
    out = []
    for cohort, cb in bank.groupby("cohort", sort=False):
        q0 = cb[(cb.bank == "Q0") & (cb.variant == "all")].set_index(["outer_fold", "repeat"])
        for name, variant in COMPARISONS:
            b = cb[(cb.bank == name) & (cb.variant == variant)].set_index(["outer_fold", "repeat"])
            both = b.index.intersection(q0.index)
            for metric in METRICS:
                d = (b.loc[both, metric] - q0.loc[both, metric]).dropna()
                if not len(d):
                    continue
                means = d.groupby(level="outer_fold").mean()
                half = (stats.t.ppf(0.975, len(means) - 1) * means.std(ddof=1) / np.sqrt(len(means))
                        if len(means) > 1 else np.nan)
                out.append({"cohort": cohort, "comparison": f"{name}/{variant} - Q0", "metric": metric,
                            "pairs": len(d), "mean_q0": float(q0.loc[d.index, metric].mean()),
                            "mean_b": float(b.loc[d.index, metric].mean()), "mean_diff": float(d.mean()),
                            "fold_ci_low": float(means.mean() - half), "fold_ci_high": float(means.mean() + half)})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    frame = pd.DataFrame(rows(pd.read_csv(out / "bank_summary.csv")))
    frame.to_csv(out / "paired_vs_q0.csv", index=False)
    show = ["matched_macro_enrichment", "assigned_macro_ap", "pooled_macro_enrichment"]
    for cohort, g in frame.groupby("cohort", sort=False):
        print(f"\n### {cohort}: B - Q0, same fold and repeat (fold-level 95% t-interval)\n")
        print("| comparison | pairs | " + " | ".join(show) + " |")
        print("|---|---|" + "---|" * len(show))
        for comp, gc in g.groupby("comparison", sort=False):
            cells = []
            for m in show:
                r = gc[gc.metric == m].iloc[0]
                cells.append(f"{r.mean_diff:+.3f} [{r.fold_ci_low:+.3f}, {r.fold_ci_high:+.3f}]")
            print(f"| {comp} | {int(gc.pairs.max())} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
