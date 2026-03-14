"""Model factory functions and hyperparameter grids.

Provides configured estimators for logistic regression and XGBoost.
All models use the same interface: fit(X, y) and predict_proba(X).
"""

import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
import xgboost as xgb


# ---------------------------------------------------------------------------
# Hyperparameter search space for XGBoost tuning
# ---------------------------------------------------------------------------

XGB_PARAM_GRID = {
    "max_depth": [8, 10, 12, 14, 16],
    "min_child_weight": [10, 20, 30, 40],
    "learning_rate": [0.05, 0.1, 0.15, 0.2],
    "subsample": [0.8, 0.9, 0.95, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9],
    "gamma": [0, 0.3, 0.5, 1.0],
    "reg_lambda": [3, 5, 7, 10],
    "reg_alpha": [0.5, 1, 1.5, 3],
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def auto_scale_pos_weight(y_train):
    """Compute neg/pos ratio for class-imbalanced binary classification."""
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    return neg / pos if pos > 0 else 1.0


def load_config(config_path):
    """Load JSON config from local path or GCS URI."""
    if config_path.startswith("gs://"):
        from google.cloud import storage as _storage
        parts = config_path[len("gs://"):].split("/", 1)
        bucket_name, blob_path = parts[0], parts[1]
        client = _storage.Client()
        blob = client.bucket(bucket_name).blob(blob_path)
        return json.loads(blob.download_as_text())

    with open(config_path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------

CATEGORICAL_FEATURES = ["action_family_id", "transaction_type", "day_of_week", "hour_of_day"]


def make_model(model_type, scale_pos_weight=1.0, feature_columns=None, **overrides):
    """Create a configured model estimator.

    Args:
        model_type: "logistic" or "xgb".
        scale_pos_weight: Class weight ratio (from auto_scale_pos_weight).
        feature_columns: Feature column names (required for logistic).
        **overrides: Hyperparameter overrides from config JSON.
    """
    if model_type == "logistic":
        return _make_logistic(feature_columns=feature_columns, **overrides)
    elif model_type == "xgb":
        return _make_xgb(scale_pos_weight, **overrides)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def _make_logistic(feature_columns=None, **overrides):
    """Logistic regression with StandardScaler (numeric) + OneHotEncoder (categorical).

    Sparse throughout for memory efficiency on 36M rows.
    """
    params = dict(
        class_weight="balanced",  # auto-reweight for 98.7%/1.3% imbalance
        C=0.3,                    # stronger regularization for anomaly detection
        max_iter=1000,
        tol=1e-3,
        solver="saga",
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    params.update(overrides)

    if feature_columns is None:
        raise ValueError("feature_columns is required for logistic pipeline")
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in feature_columns]
    num_cols = [c for c in feature_columns if c not in CATEGORICAL_FEATURES]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(with_mean=False, copy=False), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32), cat_cols),
    ], sparse_threshold=1.0)  # keep sparse to reduce memory on 36M rows

    return Pipeline([
        ("preprocessor", preprocessor),
        ("clf", LogisticRegression(**params)),
    ])


def _make_xgb(scale_pos_weight, **overrides):
    """XGBoost classifier with conservative defaults (overridden by config)."""
    params = dict(
        n_estimators=1500,
        max_depth=6,
        learning_rate=0.05,
        min_child_weight=10,
        gamma=1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1,
        reg_alpha=0.1,
        tree_method="hist",
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        verbosity=1,
    )
    params.update(overrides)
    return xgb.XGBClassifier(**params)
