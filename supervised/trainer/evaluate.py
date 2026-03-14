"""Evaluation metrics, threshold analysis, and plotting.

Provides functions for:
- Standard classification metrics (ROC AUC, PR AUC, F1, etc.)
- Threshold sweep and operating point selection
- Multi-model comparison plots (ROC, PR curves)
- Feature importance and ablation analysis
- LaTeX-ready results tables
"""

import gc
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve,
    precision_score, recall_score, f1_score,
    confusion_matrix, balanced_accuracy_score,
)
from sklearn.pipeline import Pipeline as SkPipeline

logger = logging.getLogger(__name__)


def _safe_makedirs(path):
    """Create parent directories for a save path, skipping GCS URIs and bare filenames."""
    if path.startswith("gs://"):
        return
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_prob, threshold=0.5):
    """Compute standard binary classification metrics.

    Args:
        y_true: Ground truth labels (0/1).
        y_prob: Predicted probabilities for the positive class.
        threshold: Decision threshold for binary predictions.

    Returns:
        Dict of metric name -> value.
    """
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "threshold": float(threshold),
        "n_total": int(len(y_true)),
        "n_positive": int((y_true == 1).sum()),
        "n_predicted_positive": int(y_pred.sum()),
    }

    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    return metrics


# ---------------------------------------------------------------------------
# Threshold analysis
# ---------------------------------------------------------------------------

def threshold_analysis(y_true, y_prob, n_points=200):
    """Sweep thresholds and compute precision/recall/F1 at each.

    Args:
        y_true: Ground truth labels.
        y_prob: Predicted probabilities.
        n_points: Number of threshold points to evaluate.

    Returns:
        pd.DataFrame with columns: threshold, precision, recall, f1, n_predicted.
    """
    thresholds = np.linspace(0.01, 0.99, n_points)
    rows = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        rows.append({
            "threshold": t,
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "n_predicted": int(y_pred.sum()),
        })
    return pd.DataFrame(rows)


def find_optimal_threshold(y_true, y_prob, criterion="f1", _df=None):
    """Find the threshold maximizing a given criterion.

    Args:
        criterion: One of "f1", "f2", "precision_at_recall_90".
        _df: Pre-computed threshold_analysis DataFrame (avoids redundant sweeps).

    Returns:
        (best_threshold, best_value)
    """
    df = _df if _df is not None else threshold_analysis(y_true, y_prob)

    if criterion == "f1":
        idx = df["f1"].idxmax()
        return float(df.loc[idx, "threshold"]), float(df.loc[idx, "f1"])

    elif criterion == "f2":
        beta = 2
        p = df["precision"].values
        r = df["recall"].values
        f2 = (1 + beta**2) * p * r / (beta**2 * p + r + 1e-10)
        idx = np.argmax(f2)
        return float(df.loc[idx, "threshold"]), float(f2[idx])

    elif criterion == "precision_at_recall_90":
        mask = df["recall"] >= 0.90
        if mask.any():
            sub = df[mask]
            idx = sub["precision"].idxmax()
            return float(sub.loc[idx, "threshold"]), float(sub.loc[idx, "precision"])
        return float(df.loc[df["recall"].idxmax(), "threshold"]), 0.0

    else:
        raise ValueError(f"Unknown criterion: {criterion}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_roc_pr(results_dict, save_path=None):
    """Plot ROC and Precision-Recall curves for multiple models.

    Args:
        results_dict: {model_name: (y_true, y_prob)}
        save_path: If provided, save figure to this path.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for name, (y_true, y_prob) in results_dict.items():
        # ROC
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = roc_auc_score(y_true, y_prob)
        ax1.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.4f})")

        # PR
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ap_val = average_precision_score(y_true, y_prob)
        ax2.plot(rec, prec, label=f"{name} (AP={ap_val:.4f})")

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(True, alpha=0.3)

    baseline_rate = None
    for y_true, _ in results_dict.values():
        baseline_rate = (y_true == 1).mean()
        break
    if baseline_rate is not None:
        ax2.axhline(y=baseline_rate, color="k", linestyle="--", alpha=0.3, label="Baseline")

    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        _safe_makedirs(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved plot to %s", save_path)
    plt.close(fig)


def plot_threshold_tradeoff(y_true, y_prob, save_path=None):
    """Plot precision, recall, and F1 vs. threshold.

    Args:
        y_true: Ground truth labels.
        y_prob: Predicted probabilities.
        save_path: If provided, save figure.
    """
    df = threshold_analysis(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["threshold"], df["precision"], label="Precision", linewidth=2)
    ax.plot(df["threshold"], df["recall"], label="Recall", linewidth=2)
    ax.plot(df["threshold"], df["f1"], label="F1", linewidth=2, linestyle="--")

    idx = df["f1"].idxmax()
    best_t, best_f1 = float(df.loc[idx, "threshold"]), float(df.loc[idx, "f1"])
    ax.axvline(x=best_t, color="gray", linestyle=":", alpha=0.7,
               label=f"Best F1={best_f1:.3f} @ t={best_t:.3f}")

    ax.set_xlim(0, 1)
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold vs. Precision / Recall / F1")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        _safe_makedirs(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved plot to %s", save_path)
    plt.close(fig)


def save_curve_data(y_true, y_prob, save_path):
    """Save precision-recall and ROC curve arrays as .npz for later plotting.

    Args:
        y_true: Ground truth labels (0/1).
        y_prob: Predicted probabilities for the positive class.
        save_path: Path to write .npz file (local only; caller handles GCS upload).
    """
    prec, rec, pr_thresh = precision_recall_curve(y_true, y_prob)
    fpr, tpr, roc_thresh = roc_curve(y_true, y_prob)
    _safe_makedirs(save_path)
    np.savez_compressed(
        save_path,
        precision=prec.astype(np.float32),
        recall=rec.astype(np.float32),
        pr_thresholds=pr_thresh.astype(np.float32),
        fpr=fpr.astype(np.float32),
        tpr=tpr.astype(np.float32),
        roc_thresholds=roc_thresh.astype(np.float32),
    )
    logger.info("Saved curve data to %s", save_path)


def feature_importance(model, feature_names, save_path=None, top_n=20):
    """Plot feature importance for XGBoost or logistic regression.

    Args:
        model: Trained model (XGBClassifier or Pipeline with LogisticRegression).
        feature_names: List of feature names.
        save_path: If provided, save figure.
        top_n: Number of top features to display.

    Returns:
        pd.DataFrame with feature importance values.
    """
    if isinstance(model, SkPipeline):
        # logistic regression coefficients (use transformed feature names)
        clf = model.named_steps["clf"]
        importance = np.abs(clf.coef_[0])
        preprocessor = model.named_steps["preprocessor"]
        feature_names = preprocessor.get_feature_names_out()
        imp_type = "Absolute Coefficient"
    else:
        # XGBoost gain importance
        importance = model.feature_importances_
        imp_type = "Gain"

    imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance,
    }).sort_values("importance", ascending=False)

    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.3)))
    top = imp_df.head(top_n)
    ax.barh(range(len(top)), top["importance"].values, color="steelblue")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"].values, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(imp_type)
    ax.set_title(f"Top {top_n} Feature Importance ({imp_type})")
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    if save_path:
        _safe_makedirs(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved plot to %s", save_path)
    plt.close(fig)

    return imp_df


def feature_ablation(make_model_fn, X_train, y_train, X_val, y_val,
                     feature_groups):
    """Measure per-feature-group AUC contribution via drop-one ablation.

    For each group, trains a model without that group's features and measures
    the drop in ROC AUC compared to the full-feature model.

    Args:
        make_model_fn: Callable() -> configured model estimator.
        X_train, y_train: Training data.
        X_val, y_val: Validation data.
        feature_groups: Dict of {group_name: [column_names]}.

    Returns:
        pd.DataFrame with columns: group, full_auc, ablated_auc, auc_drop.
    """
    # full model baseline
    model = make_model_fn()
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_val)[:, 1]
    full_auc = roc_auc_score(y_val, y_prob)
    del model, y_prob
    gc.collect()

    results = []
    for group_name, group_cols in feature_groups.items():
        cols_to_drop = [c for c in group_cols if c in X_train.columns]
        if not cols_to_drop:
            continue

        X_train_abl = X_train.drop(columns=cols_to_drop)
        X_val_abl = X_val.drop(columns=cols_to_drop)
        model = make_model_fn()
        model.fit(X_train_abl, y_train)
        y_prob = model.predict_proba(X_val_abl)[:, 1]
        ablated_auc = roc_auc_score(y_val, y_prob)

        results.append({
            "group": group_name,
            "n_features": len(cols_to_drop),
            "full_auc": full_auc,
            "ablated_auc": ablated_auc,
            "auc_drop": full_auc - ablated_auc,
        })

        # Free model and copies to prevent memory accumulation across 13 groups
        del model, X_train_abl, X_val_abl, y_prob
        gc.collect()

    return pd.DataFrame(results).sort_values("auc_drop", ascending=False)


