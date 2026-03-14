"""Data loading, temporal splits, and time-aware cross-validation.

All data lives in BigQuery. This module handles:
- Reading feature tables from BQ
- Separating metadata from features
- Chronological train/val/test splits
- Expanding-window temporal CV for robust evaluation
"""

import logging
import numpy as np
import pandas as pd
import pyarrow as pa
from google.cloud import bigquery
from sklearn.model_selection import TimeSeriesSplit

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metadata columns (excluded from features)
# ---------------------------------------------------------------------------
METADATA_COLS = {
    "tx_hash", "from_address", "observed_timestamp",
    "label_final", "label_source_final",
}

# ---------------------------------------------------------------------------
# Feature sets (matching SQL output schemas)
# ---------------------------------------------------------------------------

# 12 raw initiation-time features from model_features_final_jan_2024  (Stage 3.03)
# BQ table has 13 columns; method_id_hash excluded here (high-cardinality FARM_FINGERPRINT).
# LAG-derived features (nonce_gap, nonce_velocity, seconds_since_last_tx) live
# in FEATURES_ENRICHED only.
FEATURES_BASELINE = [
    "value_eth",
    "input_len",
    "gas",
    "gas_price",
    "max_fee_per_gas",
    "max_priority_fee_per_gas",
    "is_contract_creation",
    "transaction_type",
    # "method_id_hash",  # removed: high-cardinality FARM_FINGERPRINT,
    "method_id_count",
    "nonce",
    "hour_of_day",
    "day_of_week",
]

# Enriched feature set from model_features_v2_jan_2024 (Stage 3.04)
# Self-contained list: includes baseline features where needed,
# drops value_eth (replaced by log_value_eth), drops method_id_count
# (replaced by log_method_id_count).
FEATURES_ENRICHED = [
    # -- baseline intent features
    # "value_eth",  # replaced by log_value_eth below
    "input_len",
    "gas",
    "gas_price",
    "max_fee_per_gas",
    "max_priority_fee_per_gas",
    "is_contract_creation",
    "has_calldata",
    "recipient_is_contract",
    "transaction_type",
    # "method_id_count",  # replaced by log_method_id_count below
    "log_method_id_count",
    "action_family_id",
    "nonce",
    "hour_of_day",
    "day_of_week",
    # -- LAG-derived nonce & temporal (3)
    "nonce_gap",
    "nonce_velocity",
    "seconds_since_last_tx",
    # -- behavioral change (10)
    # "prev_method_id_hash",  # removed: same high-cardinality issue as method_id_hash
    "prev_value_eth",
    "prev_gas_price",
    "prev_max_priority_fee_per_gas",
    "value_change_prev",
    "value_ratio_prev",
    "gas_price_change_prev",
    "gas_price_ratio_prev",
    "priority_fee_change_prev",
    "priority_fee_ratio_prev",
    "method_id_change",
    # -- gas strategy (5)
    "priority_fee_ratio",
    "gas_price_to_max_fee_ratio",
    "base_fee_estimate",
    "log_gas_price",
    "log_max_fee_per_gas",
    # -- value behavior (2)
    "log_value_eth",
    "is_zero_value",
    # -- activity intensity (3)
    "tx_frequency",
    "log_seconds_since_last_tx",
    "burst_indicator",
    # -- rolling behavioral stats (7)
    "avg_value_last_5",
    "std_value_last_5",
    "avg_gas_price_last_5",
    "std_gas_price_last_5",
    "avg_nonce_gap_last_5",
    "avg_value_last_10",
    "std_value_last_10",
    # -- interaction features (4)
    "gas_total",
    "log_gas_total",
    "value_per_gas",
    "priority_fee_ratio_to_max",
    # -- historical baselines (2)
    "sender_tx_count_total_so_far",
    "sender_method_count_so_far",
    # -- destination familiarity (4)
    "to_seen_before",
    "to_seen_count_log",
    "to_recency_log",
    "to_is_top_dest_for_wallet",
    # -- approval intent + spender familiarity (5)
    "is_approval_intent",
    "is_nft_approval_intent",
    "spender_seen_before",
    "spender_seen_count_log",
    "spender_recency_log",
    # -- approval magnitude (2)
    "is_unlimited_approval",
    "allowance_log_approx",
    # -- wallet-relative gas baseline (2)
    "gas_price_wallet_zscore_last20",
    "gas_price_wallet_ratio_last20",
    # -- destination diversity (3)
    "sender_unique_dests_so_far",
    "new_dest_rate_last_10",
    "dest_concentration",
]

# Semantic feature groups for ablation (enriched features grouped by category)
FEATURE_GROUPS_ENRICHED = {
    "baseline_intent": [
        "input_len", "gas", "gas_price", "max_fee_per_gas",
        "max_priority_fee_per_gas", "is_contract_creation",
        "has_calldata", "recipient_is_contract", "transaction_type",
        "log_method_id_count", "action_family_id",
    ],
    "nonce": ["nonce", "nonce_gap", "nonce_velocity"],
    "temporal_activity": [
        "hour_of_day", "day_of_week", "seconds_since_last_tx",
        "tx_frequency", "log_seconds_since_last_tx", "burst_indicator",
    ],
    "behavioral_change": [
        "prev_value_eth", "prev_gas_price", "prev_max_priority_fee_per_gas",
        "value_change_prev", "value_ratio_prev",
        "gas_price_change_prev", "gas_price_ratio_prev",
        "priority_fee_change_prev", "priority_fee_ratio_prev", "method_id_change",
    ],
    "gas_strategy": [
        "priority_fee_ratio", "gas_price_to_max_fee_ratio", "base_fee_estimate",
        "log_gas_price", "log_max_fee_per_gas",
    ],
    "value_behavior": ["log_value_eth", "is_zero_value"],
    "rolling_stats": [
        "avg_value_last_5", "std_value_last_5", "avg_gas_price_last_5",
        "std_gas_price_last_5", "avg_nonce_gap_last_5",
        "avg_value_last_10", "std_value_last_10",
    ],
    "interaction": ["gas_total", "log_gas_total", "value_per_gas", "priority_fee_ratio_to_max"],
    "historical_baselines": ["sender_tx_count_total_so_far", "sender_method_count_so_far"],
    "destination_familiarity": [
        "to_seen_before", "to_seen_count_log", "to_recency_log", "to_is_top_dest_for_wallet",
    ],
    "approval_intent": [
        "is_approval_intent", "is_nft_approval_intent",
        "spender_seen_before", "spender_seen_count_log", "spender_recency_log",
    ],
    "approval_magnitude": ["is_unlimited_approval", "allowance_log_approx"],
    "wallet_gas_baseline": ["gas_price_wallet_zscore_last20", "gas_price_wallet_ratio_last20"],
    "destination_diversity": ["sender_unique_dests_so_far", "new_dest_rate_last_10", "dest_concentration"],
}

# Pruned enriched set: drops 4 groups (25 features) identified by ablation as
# harmful or negligible on 66-feature tuned model (max_depth=16).
# Derived from FEATURES_ENRICHED; does NOT modify the original list.
FEATURES_PRUNED = [f for f in FEATURES_ENRICHED if f not in {
    # historical_baselines — HURTS (AUC +0.00056 when removed)
    "sender_tx_count_total_so_far",
    "sender_method_count_so_far",
    # baseline_intent — HURTS (AUC +0.00022 when removed)
    "input_len", "gas", "gas_price", "max_fee_per_gas",
    "max_priority_fee_per_gas", "is_contract_creation",
    "has_calldata", "recipient_is_contract", "transaction_type",
    "log_method_id_count", "action_family_id",
    # approval_magnitude — HURTS (AUC +0.00014 when removed)
    "is_unlimited_approval",
    "allowance_log_approx",
    # behavioral_change — negligible (AUC drop 0.00015 for 10 features)
    "prev_value_eth", "prev_gas_price", "prev_max_priority_fee_per_gas",
    "value_change_prev", "value_ratio_prev",
    "gas_price_change_prev", "gas_price_ratio_prev",
    "priority_fee_change_prev", "priority_fee_ratio_prev", "method_id_change",
}]

FEATURE_SETS = {
    "baseline": FEATURES_BASELINE,
    "enriched": FEATURES_ENRICHED,
    "pruned": FEATURES_PRUNED,
}

# Default temporal split boundaries (matching GRU pipeline)
DEFAULT_TRAIN_END = pd.Timestamp("2024-01-20 23:59:59", tz="UTC")
DEFAULT_VAL_END = pd.Timestamp("2024-01-26 23:59:59", tz="UTC")


# ---------------------------------------------------------------------------
# BigQuery loading
# ---------------------------------------------------------------------------

def load_from_bq(table_names, project_id):
    """Read one or more BQ feature tables and return (X, y, timestamps).

    Uses Arrow-native loading to avoid BQ NUMERIC → Python Decimal overhead.
    Decimal and floating-point columns are cast to float32 in Arrow;
    integer columns stay as int64 (values like gas exceed float32 precision).

    Args:
        table_names: List of fully-qualified BQ table names.
        project_id: GCP project ID (required, never inferred).

    Returns:
        X: pd.DataFrame of feature columns (float32/int64).
        y: pd.Series of labels (int8).
        timestamps: pd.Series of observed_timestamp (UTC).
    """
    client = bigquery.Client(project=project_id)
    tables = []
    for table in table_names:
        query = f"SELECT * FROM `{table}`"
        tables.append(client.query(query).to_arrow(create_bqstorage_client=True))

    arrow_table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    del tables

    # extract metadata columns in Arrow (no Decimal overhead for these)
    timestamps = pd.to_datetime(
        arrow_table.column("observed_timestamp").to_pandas(), utc=True, errors="coerce"
    )
    y = arrow_table.column("label_final").to_pandas().astype(np.int8)

    # select only feature columns
    feature_col_names = [c for c in arrow_table.column_names if c not in METADATA_COLS]
    feature_table = arrow_table.select(feature_col_names)
    del arrow_table

    # cast decimal and floating columns to float32 in Arrow;
    # integer columns stay as-is (safe from Decimal overhead, and some
    # values like gas exceed float32's exact integer range of 16.7M)
    new_fields = []
    for field in feature_table.schema:
        if pa.types.is_decimal(field.type) or pa.types.is_floating(field.type):
            new_fields.append(field.with_type(pa.float32()))
        else:
            new_fields.append(field)
    feature_table = feature_table.cast(pa.schema(new_fields))

    X = feature_table.to_pandas()
    del feature_table

    X = X.fillna(0)

    # sanity check: all feature columns should be numeric after Arrow cast
    non_numeric = X.select_dtypes(exclude=["number"]).columns.tolist()
    if non_numeric:
        logger.warning("Non-numeric feature columns detected: %s", non_numeric)

    logger.info("X memory: %.2f GB", X.memory_usage(deep=True).sum() / 1e9)

    return X, y, timestamps


def select_features(X, feature_set):
    """Subset X to only the named feature set columns.

    Args:
        X: Full feature DataFrame.
        feature_set: Key into FEATURE_SETS ("baseline", "enriched", or "pruned").

    Returns:
        X subset with only the requested columns.
    """
    cols = FEATURE_SETS[feature_set]
    available = [c for c in cols if c in X.columns]
    missing = set(cols) - set(available)
    if missing:
        logger.warning("%d features missing from table: %s", len(missing), sorted(missing))
    return X[available]


# ---------------------------------------------------------------------------
# Temporal splits
# ---------------------------------------------------------------------------

def temporal_split(timestamps):
    """Single chronological train/val/test split.

    Uses fixed boundaries: train<=Jan 20, val=Jan 21-26, test=Jan 27-31.

    Args:
        timestamps: pd.Series of UTC timestamps.

    Returns:
        (train_idx, val_idx, test_idx) as numpy arrays of integer indices.
    """
    train_idx = np.where(timestamps <= DEFAULT_TRAIN_END)[0]
    val_idx = np.where((timestamps > DEFAULT_TRAIN_END) & (timestamps <= DEFAULT_VAL_END))[0]
    test_idx = np.where(timestamps > DEFAULT_VAL_END)[0]

    return train_idx, val_idx, test_idx


def temporal_cv_splits(timestamps, n_folds=3):
    """Expanding-window CV using sklearn TimeSeriesSplit.

    Splits by row count (data must be sorted by time). Folds have
    equal-sized validation sets but unequal time spans.

    Args:
        timestamps: pd.Series of UTC timestamps (used only for sorting).
        n_folds: Number of CV folds.

    Yields:
        (train_idx, val_idx) numpy arrays per fold.
    """
    sort_order = np.argsort(timestamps.values)
    tscv = TimeSeriesSplit(n_splits=n_folds)

    for train_pos, val_pos in tscv.split(sort_order):
        yield sort_order[train_pos], sort_order[val_pos]
