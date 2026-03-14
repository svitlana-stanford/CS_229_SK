"""Generate publication-quality ablation bar chart from ablation_results.json."""

import json
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

# --- Load data ---
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(script_dir)  # supervised/

with open(os.path.join(base_dir, "results/xgb/enriched/ablation/ablation_results.json")) as f:
    data = json.load(f)

groups = data["groups"]
# Sort by auc_drop descending
groups.sort(key=lambda x: x["auc_drop"], reverse=True)

labels = []
for g in groups:
    name = g["group"].replace("_", " ").title()
    labels.append(f"{name} ({g['n_features']})")
drops = [g["auc_drop"] for g in groups]

# --- Style ---
mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
})

fig, ax = plt.subplots(figsize=(4.5, 3.2))

colors = ["#2166ac" if d > 0 else "#b2182b" for d in drops]
bars = ax.barh(range(len(labels)), drops, color=colors, height=0.7, edgecolor="white", linewidth=0.3)

ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=7.5)
ax.invert_yaxis()

ax.set_xlabel(r"$\Delta$ ROC AUC", fontsize=9)
ax.axvline(0, color="black", linewidth=0.5, zorder=0)

# Annotate values — place negative labels on the right side of the zero line
for i, (bar, drop) in enumerate(zip(bars, drops)):
    x = bar.get_width()
    if x >= 0:
        ax.text(x + 0.0001, i, f"{drop:.4f}", va="center", ha="left", fontsize=6.5, color="#333333")
    else:
        # Place negative annotations to the right of zero to avoid y-label overlap
        ax.text(0.0001, i, f"{drop:.4f}", va="center", ha="left", fontsize=6.5, color="#b2182b")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

out = os.path.join(base_dir, "../../final_report/CS229_Final_Report/figures/ablation_bar.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print(f"Saved to {out}")
plt.close()
