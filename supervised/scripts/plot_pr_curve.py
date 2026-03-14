"""Generate publication-quality PR curves for all supervised models.

Produces one separate figure per model, saved to the figures directory.

Loads PR curve data from:
- curves_test.npz (XGBoost models — precision/recall arrays from sklearn)
- pr_curve.json   (Logistic baseline — pre-computed from sampled test data)

Usage:
    conda run -n final_project python supervised/scripts/plot_pr_curve.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
sns.set_theme(style="whitegrid", context="talk")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)  # supervised/
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(
    BASE_DIR, "../../final_report/CS229_Final_Report/figures"
)
os.makedirs(FIGURES_DIR, exist_ok=True)

MODELS = {
    "Logistic (baseline)": {"subdir": "logistic/baseline/train", "filename": "pr_curve_logistic_baseline.png"},
    "XGBoost (baseline)":  {"subdir": "xgb/baseline/train",     "filename": "pr_curve_xgb_baseline.png"},
    "XGBoost (tuned)":     {"subdir": "xgb/tuned/train",        "filename": "pr_curve_xgb_tuned.png"},
    "XGBoost (pruned)":    {"subdir": "xgb/pruned/train",       "filename": "pr_curve_xgb_pruned.png"},
}


def load_pr_data(subdir):
    """Load precision/recall arrays and PR-AUC from npz or json."""
    npz_path = os.path.join(RESULTS_DIR, subdir, "curves_test.npz")
    json_path = os.path.join(RESULTS_DIR, subdir, "pr_curve.json")
    metrics_path = os.path.join(RESULTS_DIR, subdir, "metrics.json")

    metrics_pr_auc = None
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
        metrics_pr_auc = metrics.get("test", {}).get("pr_auc")

    if os.path.exists(npz_path):
        data = np.load(npz_path)
        prec, rec = data["precision"], data["recall"]
        step = max(1, len(prec) // 500)
        prec, rec = prec[::step], rec[::step]
        return rec, prec, metrics_pr_auc

    if os.path.exists(json_path):
        with open(json_path) as f:
            data = json.load(f)
        pr_auc = metrics_pr_auc if metrics_pr_auc is not None else data["pr_auc"]
        return np.array(data["recall"]), np.array(data["precision"]), pr_auc

    return None, None, None


for label, cfg in MODELS.items():
    rec, prec, pr_auc = load_pr_data(cfg["subdir"])
    if rec is None:
        print(f"SKIP {label}: no curve data found")
        continue

    # Anchor at (0, 1) so curve starts from the y-axis
    rec = np.concatenate([[0.0], rec])
    prec = np.concatenate([[1.0], prec])
    order = np.argsort(rec)
    rec, prec = rec[order], prec[order]

    plt.figure(figsize=(8, 6), dpi=300)

    plt.plot(rec, prec, linewidth=2.8, color="blue",
             label=f"{label} (AUC = {pr_auc:.4f})")
    plt.fill_between(rec, prec, color="blue", alpha=0.2)

    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="upper right")

    sns.despine()
    plt.tight_layout()

    out_path = os.path.join(FIGURES_DIR, cfg["filename"])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"OK   {label}: PR-AUC = {pr_auc:.4f} -> {cfg['filename']}")

print(f"\nAll figures saved to {FIGURES_DIR}")
