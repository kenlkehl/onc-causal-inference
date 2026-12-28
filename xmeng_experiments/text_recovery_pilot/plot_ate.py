"""ATE by method and text condition: python plot_ate.py OUT/evaluation/estimates.csv figure.png"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

table = pd.read_csv(sys.argv[1])
BLUE, INK, SOFT, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"
ROWS = [("oracle", "unadjusted", "Unadjusted"), ("text", "qwen_frozen", "Frozen Qwen3-1.7B"), ("text", "qwen_lora", "LoRA Qwen3-1.7B"),
        ("text", "explicit_discovered", "Discovered concepts, extracted"),
        ("text", "explicit_discovered_winsorized", "  same, numbers clipped (post hoc)"), ("text", "explicit_supplied", "Supplied concepts, extracted"),
        ("oracle", "true_values", "True values"), ("oracle", "true_nuisances", "True nuisances")]
panels = [("T1_128", "Labeled fields (T1)"), ("T2_128", "Clinical prose (T2)")]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT})
figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), sharey=True, sharex=True, facecolor="white")
for axis, (condition, title) in zip(axes, panels):
    axis.axvline(0.20, color=INK, linewidth=1.2, zorder=1)
    axis.axvline(0.36, color=SOFT, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    for position, (kind, method, _) in enumerate(ROWS):
        rows = table[(table.condition == ("oracle" if kind == "oracle" else condition)) & (table.method == method)]
        color, y = (BLUE if kind == "text" else SOFT), len(ROWS) - 1 - position
        axis.scatter(rows.estimate, [y] * len(rows), s=26, color=color, alpha=0.35, linewidth=0, zorder=2)
        axis.scatter([rows.estimate.mean()], [y], s=90, color=color, edgecolor="white", linewidth=2, zorder=3)
        axis.text(0.452, y, f"{rows.estimate.mean():.3f}", ha="right", va="center", color=INK)
    axis.set_title(title, loc="left", fontsize=11, color=INK, pad=22)
    axis.text(0.20, len(ROWS) - 0.42, "true ATE 0.20", ha="center", va="bottom", color=INK, fontsize=9)
    axis.text(0.36, len(ROWS) - 0.42, "confounded 0.36", ha="center", va="bottom", color=SOFT, fontsize=9)
    axis.set_yticks(range(len(ROWS)), [label for *_, label in ROWS][::-1])
    axis.set_ylim(-0.6, len(ROWS) - 0.45)
    axis.set_xlim(0.10, 0.455)
    axis.set_xticks([0.1, 0.2, 0.3, 0.4])
    axis.tick_params(length=0, colors=SOFT)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.set_xlabel("Estimated risk difference")
    for spine in axis.spines.values():
        spine.set_visible(False)
for label in axes[0].get_yticklabels():
    label.set_color(INK)
figure.text(0.01, 0.005, "Large dot: mean of five seeds; small dots: seeds. Gray rows do not use the text and repeat across panels.",
            color=SOFT, fontsize=8.5)
figure.tight_layout(rect=(0, 0.035, 1, 1))
figure.savefig(sys.argv[2], dpi=170)
