"""Main CLI entry point for supervised learning experiments.

Runs in both Colab (downsampled) and Vertex AI (full scale).
Supports: single training, hyperparameter tuning,
feature ablation, and threshold/operating point analysis.

Usage:
    python -m trainer.task --experiment train \
        --model_type xgb --feature_set baseline \
        --train_table project.dataset.table_train \
        --val_table project.dataset.table_val \
        --test_table project.dataset.table_test \
        --results_dir ./results
"""

import argparse
import gc
import json
import logging
import os
import time

import joblib
import numpy as np
from google.cloud import storage
from sklearn.model_selection import RandomizedSearchCV

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

from trainer.data import (
    load_from_bq, select_features, temporal_split, temporal_cv_splits,
    FEATURE_GROUPS_ENRICHED,
)
from trainer.models import (
    make_model, auto_scale_pos_weight, load_config, XGB_PARAM_GRID,
)
from trainer.evaluate import (
    compute_metrics, threshold_analysis, find_optimal_threshold,
    plot_threshold_tradeoff, feature_importance, feature_ablation,
    save_curve_data,
)


# ---------------------------------------------------------------------------
# Result saving (local or GCS)
# ---------------------------------------------------------------------------

def _output_path(name, results_dir):
    """Return local write path: bare filename for GCS, joined path for local."""
    if results_dir.startswith("gs://"):
        return name
    return os.path.join(results_dir, name)


def _upload_if_gcs(local_path, results_dir):
    """Upload a local file to GCS if results_dir is a GCS URI."""
    if not results_dir.startswith("gs://"):
        return
    path_without_scheme = results_dir[len("gs://"):]
    bucket_name = path_without_scheme.split("/")[0]
    blob_prefix = "/".join(path_without_scheme.split("/")[1:]).rstrip("/")
    fname = os.path.basename(local_path)

    gcs_client = storage.Client()
    bucket = gcs_client.bucket(bucket_name)
    bucket.blob(f"{blob_prefix}/{fname}").upload_from_filename(local_path)
    logger.info("Uploaded %s to %s/%s", fname, results_dir, fname)


def save_json(data, name, results_dir):
    """Save a dict as JSON, locally and optionally to GCS."""
    if not results_dir.startswith("gs://"):
        os.makedirs(results_dir, exist_ok=True)
    local_path = _output_path(name, results_dir)
    with open(local_path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    _upload_if_gcs(local_path, results_dir)
    logger.info("Saved %s", local_path)

def run_train(X_train, y_train, X_val, y_val, X_test, y_test,
              model_type, config_overrides, results_dir, feature_names):
    """Train a single model, evaluate on val and test, save results."""
    spw = auto_scale_pos_weight(y_train)
    logger.info("Auto scale_pos_weight: %.2f", spw)
    model = make_model(model_type, scale_pos_weight=spw,
                       feature_columns=feature_names, **config_overrides)

    logger.info("Training %s on %d rows, %d features...", model_type, len(X_train), len(feature_names))
    t0 = time.time()
    if model_type == "xgb":
        model.set_params(early_stopping_rounds=50)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)
    else:
        model.fit(X_train, y_train)
    train_time = time.time() - t0
    logger.info("Training completed in %.1f min", train_time / 60)

    val_prob = model.predict_proba(X_val)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    val_metrics = compute_metrics(y_val, val_prob)
    test_metrics = compute_metrics(y_test, test_prob)

    results = {
        "model_type": model_type,
        "config": config_overrides,
        "n_features": len(feature_names),
        "features": feature_names,
        "train_rows": len(X_train),
        "val_rows": len(X_val),
        "test_rows": len(X_test),
        "train_time_s": round(train_time, 1),
        "scale_pos_weight": round(spw, 4),
        "val": val_metrics,
        "test": test_metrics,
    }

    logger.info("Validation: ROC AUC=%.4f, PR AUC=%.4f, F1=%.4f",
                val_metrics['roc_auc'], val_metrics['pr_auc'], val_metrics['f1'])
    logger.info("Test:       ROC AUC=%.4f, PR AUC=%.4f, F1=%.4f",
                test_metrics['roc_auc'], test_metrics['pr_auc'], test_metrics['f1'])

    save_json(results, "metrics.json", results_dir)

    model_path = _output_path("model.joblib", results_dir)
    joblib.dump(model, model_path)
    _upload_if_gcs(model_path, results_dir)
    logger.info("Saved model to %s", model_path)

    fi_path = _output_path("feature_importance.png", results_dir)
    feature_importance(model, feature_names, save_path=fi_path)
    _upload_if_gcs(fi_path, results_dir)

    # Save PR/ROC curve data for later multi-model comparison plots
    for split_name, y_t, y_p in [("val", y_val, val_prob), ("test", y_test, test_prob)]:
        curve_path = _output_path(f"curves_{split_name}.npz", results_dir)
        save_curve_data(y_t, y_p, curve_path)
        _upload_if_gcs(curve_path, results_dir)

    return model, results


def run_tuning(X, y, timestamps, feature_set, results_dir,
               n_iter=30, seed=42, cv_folds=3):
    """Randomized hyperparameter search with temporal CV.

    Uses expanding-window temporal CV (default 3 folds) for more robust
    hyperparameter evaluation. n_estimators is capped at 500 for tuning
    speed; the final run_train applies early stopping to find the true
    optimal round count.
    """
    spw = auto_scale_pos_weight(y)

    cv_splits = list(temporal_cv_splits(timestamps, n_folds=cv_folds))

    base_model = make_model("xgb", scale_pos_weight=spw, n_estimators=500)

    logger.info("Running randomized search: %d iterations, %d folds...", n_iter, cv_folds)
    search = RandomizedSearchCV(
        base_model,
        XGB_PARAM_GRID,
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv_splits,
        random_state=seed,
        n_jobs=1,  # XGBoost uses n_jobs=-1 internally
        verbose=3,
        refit=False,
        return_train_score=True,
    )

    search.fit(X, y)

    best_params = search.best_params_
    best_score = search.best_score_

    # serialize numpy types for JSON compatibility
    best_params_clean = {k: v.item() if hasattr(v, 'item') else v
                         for k, v in best_params.items()}

    logger.info("Best PR AUC: %.4f", best_score)
    logger.info("Best params: %s", best_params_clean)

    # serialize full cv_results_ (convert numpy types for JSON)
    cv_results_clean = {}
    for key, values in search.cv_results_.items():
        if key == "params":
            cv_results_clean[key] = [
                {k: v.item() if hasattr(v, 'item') else v for k, v in d.items()}
                for d in values
            ]
        else:
            cv_results_clean[key] = [
                v.item() if hasattr(v, 'item') else v for v in values
            ]

    results = {
        "best_params": best_params_clean,
        "best_pr_auc": round(float(best_score), 4),
        "n_iter": n_iter,
        "n_splits": cv_folds,
        "scoring": "average_precision (PR AUC)",
        "cv_results": cv_results_clean,
    }

    save_json(results, "tuning_results.json", results_dir)

    # save as a reusable config for run_train
    tuned_config = {
        "model_type": "xgb",
        "feature_set": feature_set,
        **best_params_clean,
    }
    save_json(tuned_config, "xgb_tuned.json", results_dir)

    return None, results


def run_ablation(X_train, y_train, X_val, y_val, model_type,
                 config_overrides, results_dir, feature_names):
    """Feature group ablation study using pre-split train/val."""
    spw = auto_scale_pos_weight(y_train)

    def make_model_fn():
        return make_model(model_type, scale_pos_weight=spw,
                          feature_columns=feature_names, **config_overrides)

    logger.info("Running feature ablation across %d groups (train=%d, val=%d)...",
                len(FEATURE_GROUPS_ENRICHED), len(X_train), len(X_val))

    ablation_df = feature_ablation(make_model_fn, X_train, y_train,
                                   X_val, y_val, FEATURE_GROUPS_ENRICHED)

    logger.info("Ablation Results:\n%s", ablation_df.to_string(index=False))

    results = {
        "model_type": model_type,
        "groups": ablation_df.to_dict(orient="records"),
    }
    save_json(results, "ablation_results.json", results_dir)
    return ablation_df


def run_threshold(X_train, y_train, X_test, y_test,
                  model_type, config_overrides, results_dir, feature_names):
    """Operating point / threshold analysis."""
    spw = auto_scale_pos_weight(y_train)
    model = make_model(model_type, scale_pos_weight=spw,
                       feature_columns=feature_names, **config_overrides)
    model.fit(X_train, y_train)

    # Free training data — only predictions on test are needed from here
    del X_train, y_train
    gc.collect()
    logger.info("Freed training data after model.fit()")

    y_prob = model.predict_proba(X_test)[:, 1]

    # Free test features — only y_test and y_prob are needed for threshold analysis
    del X_test, model
    gc.collect()

    ta_df = threshold_analysis(y_test, y_prob)
    t_f1, v_f1 = find_optimal_threshold(y_test, y_prob, "f1", _df=ta_df)
    t_f2, v_f2 = find_optimal_threshold(y_test, y_prob, "f2", _df=ta_df)
    t_pr90, v_pr90 = find_optimal_threshold(y_test, y_prob, "precision_at_recall_90", _df=ta_df)

    results = {
        "optimal_f1": {"threshold": t_f1, "f1": v_f1},
        "optimal_f2": {"threshold": t_f2, "f2": v_f2},
        "precision_at_recall_90": {"threshold": t_pr90, "precision": v_pr90},
        "threshold_sweep": ta_df.to_dict(orient="records"),
    }

    logger.info("Optimal F1=%.4f at threshold=%.3f", v_f1, t_f1)
    logger.info("Optimal F2=%.4f at threshold=%.3f", v_f2, t_f2)
    logger.info("Precision at 90%% recall: %.4f at threshold=%.3f", v_pr90, t_pr90)

    save_json(results, "threshold_results.json", results_dir)

    fig_path = _output_path("threshold_tradeoff.png", results_dir)
    plot_threshold_tradeoff(y_test, y_prob, save_path=fig_path)
    _upload_if_gcs(fig_path, results_dir)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Supervised learning experiments for ETH anomaly detection"
    )
    parser.add_argument("--experiment", required=True,
                        choices=["train", "tuning", "ablation", "threshold"],
                        help="Experiment to run")
    parser.add_argument("--model_type", default="xgb", choices=["logistic", "xgb"],
                        help="Model type")
    parser.add_argument("--feature_set", default="baseline", choices=["baseline", "enriched", "pruned"],
                        help="Feature set to use")
    parser.add_argument("--config", default=None,
                        help="Path to JSON config with hyperparameter overrides")
    parser.add_argument("--train_table", required=True, nargs="+",
                        help="BQ table(s) for training data")
    parser.add_argument("--val_table", default=None,
                        help="BQ table for validation (required for train/threshold)")
    parser.add_argument("--test_table", default=None,
                        help="BQ table for test (required for train/threshold)")
    parser.add_argument("--project_id", default="project-86010ad2-aca7-4880-9f2",
                        help="GCP project ID")
    parser.add_argument("--results_dir", default="./results",
                        help="Directory or GCS URI for outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subsample_frac", type=float, default=1.0,
                        help="Fraction of data to use for tuning (e.g. 0.5)")
    parser.add_argument("--n_iter", type=int, default=30,
                        help="Number of random search iterations (tuning only)")
    parser.add_argument("--cv_folds", type=int, default=3,
                        help="Number of temporal CV folds per iteration (tuning only)")
    args = parser.parse_args()

    np.random.seed(args.seed)

    config_overrides = {}
    if args.config:
        config_overrides = load_config(args.config)
        # strip non-hyperparameter keys
        for key in ["model_type", "feature_set"]:
            config_overrides.pop(key, None)

    results_dir = args.results_dir
    if not results_dir.startswith("gs://"):
        os.makedirs(results_dir, exist_ok=True)

    run_config = {
        "experiment": args.experiment,
        "model_type": args.model_type,
        "feature_set": args.feature_set,
        "config_overrides": config_overrides,
        "train_tables": args.train_table,
        "val_table": args.val_table,
        "test_table": args.test_table,
        "seed": args.seed,
    }
    save_json(run_config, "config.json", results_dir)

    # --- experiments that need pre-split tables ---
    if args.experiment in ("train", "threshold", "ablation"):
        if args.val_table and args.test_table:
            logger.info("Loading training data...")
            X_train, y_train, _ = load_from_bq(
                args.train_table, args.project_id)
            logger.info("Loading validation data...")
            X_val, y_val, _ = load_from_bq(
                [args.val_table], args.project_id)
            logger.info("Loading test data...")
            X_test, y_test, _ = load_from_bq(
                [args.test_table], args.project_id)
        else:
            # single table — split temporally
            logger.info("Loading data (single table, will split temporally)...")
            X_all, y_all, ts_all = load_from_bq(
                args.train_table, args.project_id)
            train_idx, val_idx, test_idx = temporal_split(ts_all)
            X_train, y_train = X_all.iloc[train_idx], y_all.iloc[train_idx]
            X_val, y_val = X_all.iloc[val_idx], y_all.iloc[val_idx]
            X_test, y_test = X_all.iloc[test_idx], y_all.iloc[test_idx]
            logger.info("Temporal split: train<=Jan20, val=Jan21-26, test=Jan27-31")

        X_train = select_features(X_train, args.feature_set)
        X_val = select_features(X_val, args.feature_set)
        X_test = select_features(X_test, args.feature_set)
        feature_names = list(X_train.columns)

        logger.info("Dataset: train=%d, val=%d, test=%d", len(X_train), len(X_val), len(X_test))
        logger.info("Features (%s): %d", args.feature_set, len(feature_names))

        if args.experiment == "train":
            run_train(X_train, y_train, X_val, y_val, X_test, y_test,
                      args.model_type, config_overrides, results_dir, feature_names)
        elif args.experiment == "threshold":
            # Free val data — threshold only needs train + test
            del X_val, y_val
            gc.collect()
            run_threshold(X_train, y_train, X_test, y_test,
                          args.model_type, config_overrides, results_dir, feature_names)
        elif args.experiment == "ablation":
            # Free test data — ablation only needs train + val
            del X_test, y_test
            gc.collect()
            run_ablation(X_train, y_train, X_val, y_val,
                         args.model_type, config_overrides, results_dir, feature_names)

    # --- tuning uses single temporal split ---
    elif args.experiment == "tuning":
        logger.info("Loading data for tuning...")
        X, y, timestamps = load_from_bq(
            args.train_table, args.project_id)

        if args.subsample_frac < 1.0:
            from sklearn.model_selection import train_test_split
            n_before = len(X)
            X, _, y, _, timestamps, _ = train_test_split(
                X, y, timestamps,
                train_size=args.subsample_frac,
                stratify=y,
                random_state=args.seed,
            )
            logger.info("Subsampled %.0f%%: %d -> %d rows",
                        args.subsample_frac * 100, n_before, len(X))

        X = select_features(X, args.feature_set)
        feature_names = list(X.columns)

        logger.info("Dataset: %d rows, %d features (%s)", len(X), len(feature_names), args.feature_set)

        run_tuning(X, y, timestamps, args.feature_set, results_dir,
                   n_iter=args.n_iter, seed=args.seed, cv_folds=args.cv_folds)

    logger.info("Done.")


if __name__ == "__main__":
    main()
