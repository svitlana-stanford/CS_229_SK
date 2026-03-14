"""Local DuckDB materialization + numpy array export.

Reads GRU-ready Parquet files (exported by SQL pipeline), builds a normalized
DuckDB database (wallet mapping, sorting, eligibility), then exports per-split
numpy arrays ready for training with train.py.

Most feature engineering (+1 shifts, temporal split)
is handled upstream in SQL (01_gru_slim_features.sql). This script does:
  1. Materialize: parquet → wallet_map → tx_mat_base → tx_mat_sorted
     (also derives method_usage_count_log, is_method_new_for_wallet,
      and log_sender_unique_dests during DuckDB ingestion)
  2. Compute stats: continuous feature mean/std, top-K method mapping
  3. Export: per-split disc.npy, cont.npy, offsets, eligible targets, tail pools

Usage:
    python materialize_export.py --parquet_dir ./parquet_all --export_dir ./export
    python materialize_export.py --parquet_dir ./parquet_all --export_dir ./export --top_k 3000
    python materialize_export.py --remap_only --export_dir ./export --top_k 3000
"""

import argparse
import json
import logging
import math
import os
import shutil
import time
from typing import Dict, Tuple

log = logging.getLogger(__name__)

import duckdb
import numpy as np

from model import (
    ALL_CONT_COLS,
    BINARY_COLS,
    DISC_COLS,
    N_DISCRETE_FEATURES,
    N_NUMERIC_FEATURES,
    N_STANDARDIZED,
    STD_COLS,
)


def _save_method_map(path: str, method_map: Dict[int, int]) -> None:
    """Persist method_map dict as JSON (int64 keys serialized as strings)."""
    with open(path, "w") as f:
        json.dump({str(k): v for k, v in method_map.items()}, f)


def _load_method_map(path: str) -> Dict[int, int]:
    """Load method_map dict from JSON."""
    with open(path) as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


# tx_mat_sorted contains 5 bookkeeping columns plus the model feature columns.
# Keep this derived from model constants so feature-count changes stay in sync.
EXPECTED_COLS = 5 + N_DISCRETE_FEATURES + N_NUMERIC_FEATURES
# Minimum prior transactions required for a row to be an eligible training target
MIN_HISTORY = 2


# =========================
# DuckDB Materialization
# =========================

def _repair_rn_gaps(con: duckdb.DuckDBPyConnection, t0: float) -> None:
    """Check cached tx_mat_sorted for rn gaps and fix if found."""
    gap_count = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT wallet_id, rn,
                   ROW_NUMBER() OVER (PARTITION BY wallet_id ORDER BY rn) AS expected_rn
            FROM tx_mat_sorted
        ) WHERE rn != expected_rn
    """).fetchone()[0]
    if gap_count == 0:
        log.info("rn gap check passed (no gaps in cached tx_mat_sorted).")
        return
    log.warning("Found %s rows with rn gaps in cached tx_mat_sorted. Repairing...",
                f"{gap_count:,}")
    con.execute("""
        CREATE TABLE _tx_repaired AS
        SELECT * REPLACE (
            CAST(ROW_NUMBER() OVER (
                PARTITION BY wallet_id ORDER BY rn
            ) AS INTEGER) AS rn
        )
        FROM tx_mat_sorted;
    """)
    con.execute("DROP TABLE tx_mat_sorted;")
    con.execute("ALTER TABLE _tx_repaired RENAME TO tx_mat_sorted;")
    log.info("  rn repair complete (%.1fs)", time.time() - t0)


def materialize(con: duckdb.DuckDBPyConnection, parquet_glob: str,
                heavy_sender_threshold: int = 0) -> None:
    """Run the 6-step materialization pipeline (idempotent).

    Steps:
      1. wallet_map: assign integer IDs to unique from_address values
      2. tx_mat_base: join transactions with wallet_map, add rn column
      3. rename tx_mat_base → tx_mat_sorted (sort deferred to per-split export)
      4. wallet_bounds: per-wallet row count and split boundaries
      5. eligible tables: rows with enough history to be training targets
      6. wallets tables: wallets with at least one eligible target

    Args:
      heavy_sender_threshold: if > 0, exclude wallets with >= this many
          train-split transactions from eligible_train (val/test unaffected).
    """
    existing = con.execute("""
        SELECT table_name FROM information_schema.tables
        WHERE table_name = 'tx_mat_sorted'
    """).fetchone()

    skip_build = False
    if existing:
        rc = con.execute("SELECT COUNT(*) FROM tx_mat_sorted").fetchone()[0]
        nc = len(con.execute("DESCRIBE tx_mat_sorted").fetchall())
        if rc > 0 and nc == EXPECTED_COLS:
            log.info("tx_mat_sorted already exists: %s rows, %d cols. Skipping steps 1-4.", f"{rc:,}", nc)
            skip_build = True
        else:
            log.info("tx_mat_sorted exists but incomplete (rows=%d, cols=%d). Rebuilding.", rc, nc)

    t0 = time.time()

    if not skip_build:
        _build_tables(con, parquet_glob, t0)
    else:
        _repair_rn_gaps(con, t0)

    # Steps 5-6 always run (may change with heavy_sender_threshold)
    _build_eligible(con, heavy_sender_threshold, t0)


def _build_tables(con: duckdb.DuckDBPyConnection, parquet_glob: str, t0: float) -> None:
    """Steps 1-4: Build wallet_map, tx_mat_sorted, wallet_bounds."""
    # Step 1: wallet_map
    log.info("Step 1/6: Building wallet_map...")
    con.execute("DROP TABLE IF EXISTS wallet_map;")
    con.execute(f"""
        CREATE TABLE wallet_map AS
        SELECT
            from_address,
            CAST(ROW_NUMBER() OVER (ORDER BY from_address) AS INTEGER) AS wallet_id
        FROM (
            SELECT DISTINCT from_address
            FROM read_parquet('{parquet_glob}')
            WHERE from_address IS NOT NULL
        );
    """)
    n_wallets = con.execute("SELECT COUNT(*) FROM wallet_map").fetchone()[0]
    log.info("  wallet_map: %s wallets (%.1fs)", f"{n_wallets:,}", time.time()-t0)

    # Step 2: tx_mat_base
    # Uses SQL-computed wallet_seq_index as rn and split column directly.
    log.info("Step 2/6: Building tx_mat_base...")
    con.execute("DROP TABLE IF EXISTS tx_mat_base;")

    # Build disc column casts
    # method_bucket_id stays as BIGINT (int64 from ABS(FARM_FINGERPRINT));
    # other disc cols are small integers cast to INTEGER.
    disc_casts = ", ".join(
        f"CAST(t.{c} AS BIGINT) AS {c}" if c == "method_bucket_id"
        else f"CAST(t.{c} AS INTEGER) AS {c}"
        for c in DISC_COLS
    )
    # Build cont column casts (standardized continuous + binary, all as DOUBLE)
    # Two features are derived from sender_method_count_so_far (not in parquet directly):
    #   method_usage_count_log = LN(1 + sender_method_count_so_far)
    #   is_method_new_for_wallet = 1 if sender_method_count_so_far == 0 else 0
    cont_casts_parts = []
    for c in ALL_CONT_COLS:
        if c == "method_usage_count_log":
            cont_casts_parts.append(
                "CAST(LN(1 + COALESCE(t.sender_method_count_so_far, 0)) AS DOUBLE) AS method_usage_count_log"
            )
        elif c == "log_sender_tx_count":
            cont_casts_parts.append(
                "CAST(LN(1 + COALESCE(t.sender_tx_count_total_so_far, 0)) AS DOUBLE) AS log_sender_tx_count"
            )
        elif c == "log_sender_unique_dests":
            cont_casts_parts.append(
                "CAST(LN(1 + COALESCE(t.sender_unique_dests_so_far, 0)) AS DOUBLE) AS log_sender_unique_dests"
            )
        elif c == "is_method_new_for_wallet":
            cont_casts_parts.append(
                "CAST(CASE WHEN COALESCE(t.sender_method_count_so_far, 0) = 0 "
                "THEN 1 ELSE 0 END AS DOUBLE) AS is_method_new_for_wallet"
            )
        else:
            cont_casts_parts.append(f"CAST(t.{c} AS DOUBLE) AS {c}")
    cont_casts = ", ".join(cont_casts_parts)

    con.execute(f"""
        CREATE TABLE tx_mat_base AS
        SELECT
            wm.wallet_id,
            CAST(t.wallet_seq_index AS INTEGER) AS rn,
            CAST(t.split AS INTEGER) AS split,
            t.observed_timestamp,
            CAST(t.nonce AS BIGINT) AS nonce,
            {disc_casts},
            {cont_casts}
        FROM read_parquet('{parquet_glob}') t
        JOIN wallet_map wm ON t.from_address = wm.from_address
        WHERE t.from_address IS NOT NULL
          AND t.observed_timestamp IS NOT NULL
          AND t.wallet_seq_index IS NOT NULL;
    """)
    n_base = con.execute("SELECT COUNT(*) FROM tx_mat_base").fetchone()[0]
    log.info("  tx_mat_base: %s rows (%.1fs)", f"{n_base:,}", time.time()-t0)

    # Step 3: Build tx_mat_sorted with guaranteed-consecutive rn per wallet.
    # Re-number rn via ROW_NUMBER to close gaps caused by upstream filtering
    # or duplicate parquet files, preserving the original ordering.
    log.info("Step 3/6: Building tx_mat_sorted (re-numbering rn)...")
    con.execute("DROP TABLE IF EXISTS tx_mat_sorted;")
    con.execute("""
        CREATE TABLE tx_mat_sorted AS
        SELECT * REPLACE (
            CAST(ROW_NUMBER() OVER (
                PARTITION BY wallet_id ORDER BY rn
            ) AS INTEGER) AS rn
        )
        FROM tx_mat_base;
    """)
    con.execute("DROP TABLE IF EXISTS tx_mat_base;")
    n_sorted = con.execute("SELECT COUNT(*) FROM tx_mat_sorted").fetchone()[0]
    log.info("  tx_mat_sorted: %s rows (%.1fs)", f"{n_sorted:,}", time.time()-t0)

    # Step 4: wallet_bounds
    log.info("Step 4/6: Building wallet_bounds...")
    con.execute("DROP TABLE IF EXISTS wallet_bounds;")
    con.execute("""
        CREATE TABLE wallet_bounds AS
        SELECT wallet_id, split,
               MIN(rn) AS min_rn, MAX(rn) AS max_rn, COUNT(*) AS n_tx
        FROM tx_mat_sorted
        GROUP BY wallet_id, split;
    """)

    log.info("Steps 1-4 complete in %.1fs", time.time()-t0)


def _build_eligible(con: duckdb.DuckDBPyConnection,
                    heavy_sender_threshold: int, t0: float) -> None:
    """Steps 5-6: Build eligible and wallets tables.

    If heavy_sender_threshold > 0, wallets with >= that many train-split
    transactions are excluded from eligible_train (val/test unaffected).
    Only train-split (split=0) rows are counted to avoid data leakage from
    future val/test transactions.
    """
    # Step 5: eligible tables
    log.info("Step 5/6: Building eligible tables...")
    for tbl in ["eligible_train", "eligible_val", "eligible_test"]:
        con.execute(f"DROP TABLE IF EXISTS {tbl};")

    # Identify heavy senders if threshold is set
    heavy_filter = ""
    if heavy_sender_threshold > 0:
        con.execute("DROP TABLE IF EXISTS _heavy_senders;")
        con.execute(f"""
            CREATE TEMP TABLE _heavy_senders AS
            SELECT wallet_id, COUNT(*) AS n_tx
            FROM tx_mat_sorted
            WHERE split = 0
            GROUP BY wallet_id
            HAVING n_tx >= {heavy_sender_threshold};
        """)
        n_heavy = con.execute("SELECT COUNT(*) FROM _heavy_senders").fetchone()[0]
        n_heavy_tx = con.execute(
            "SELECT COALESCE(SUM(n_tx), 0) FROM _heavy_senders"
        ).fetchone()[0]
        total_train_wallets = con.execute(
            "SELECT COUNT(DISTINCT wallet_id) FROM tx_mat_sorted WHERE split = 0"
        ).fetchone()[0]
        log.info("  Heavy senders (>=%d train-split tx): %d wallets "
                 "(%d train tx excluded, %.2f%% of train wallets)",
                 heavy_sender_threshold, n_heavy, n_heavy_tx,
                 n_heavy / total_train_wallets * 100 if total_train_wallets > 0 else 0)
        heavy_filter = " AND wallet_id NOT IN (SELECT wallet_id FROM _heavy_senders)"

    con.execute(f"""
        CREATE TABLE eligible_train AS
        SELECT wallet_id, rn AS target_rn
        FROM tx_mat_sorted
        WHERE split = 0 AND rn > {MIN_HISTORY}{heavy_filter};
    """)
    con.execute(f"""
        CREATE TABLE eligible_val AS
        SELECT wallet_id, rn AS target_rn
        FROM tx_mat_sorted WHERE split = 1 AND rn > {MIN_HISTORY};
    """)
    con.execute(f"""
        CREATE TABLE eligible_test AS
        SELECT wallet_id, rn AS target_rn
        FROM tx_mat_sorted WHERE split = 2 AND rn > {MIN_HISTORY};
    """)
    for s in ["train", "val", "test"]:
        n = con.execute(f"SELECT COUNT(*) FROM eligible_{s}").fetchone()[0]
        log.info("  eligible_%s: %s", s, f"{n:,}")

    # Step 6: wallets tables
    log.info("Step 6/6: Building wallets tables...")
    for s in ["train", "val", "test"]:
        con.execute(f"DROP TABLE IF EXISTS wallets_{s};")
        con.execute(f"""
            CREATE TABLE wallets_{s} AS
            SELECT wallet_id, COUNT(*) AS n_targets
            FROM eligible_{s}
            GROUP BY wallet_id HAVING COUNT(*) > 0;
        """)

    log.info("Eligible tables complete in %.1fs", time.time()-t0)


# =========================
# Top-K Method Mapping
# =========================

class MethodRemapper:
    """Precomputed vectorized method ID remapper for remap_method_vocab.

    Sorts keys/vals once at construction; reuses them across calls.
    Only needed for remap_method_vocab (K-change without full re-export).
    During normal export, remapping is done in DuckDB via LEFT JOIN.
    """
    def __init__(self, method_map: Dict[int, int], oov_id: int):
        sorted_items = sorted(method_map.items())
        self.keys = np.array([k for k, _ in sorted_items], dtype=np.int64)
        self.vals = np.array([v for _, v in sorted_items], dtype=np.int32)
        self.oov_id = oov_id

    def remap(self, raw_ids: np.ndarray) -> np.ndarray:
        idx = np.clip(np.searchsorted(self.keys, raw_ids), 0, len(self.keys) - 1)
        return np.where(self.keys[idx] == raw_ids, self.vals[idx], self.oov_id).astype(np.int32)


def build_topk_mapping(
    con: duckdb.DuckDBPyConnection, K: int
) -> Tuple[np.ndarray, Dict[int, int], np.ndarray]:
    """Build Top-K + OOV mapping for method vocabulary compression.

    Maps the most frequent K method_bucket_id values to compact IDs 1..K,
    and all remaining methods to a single OOV bucket (K+1). Class 0 is
    reserved for padding.

    Also creates a DuckDB table `method_vocab` so export_split can remap
    via LEFT JOIN instead of Python-side remapping.

    Returns:
        topk_ids: (K,) int64 array of original method_bucket_id values
        method_map: dict mapping raw method_bucket_id → compact_id (int64 keys)
        compact_freq: (K+2,) float64 frequency counts per compact class
    """
    rows = con.execute("""
        SELECT method_bucket_id, COUNT(*) AS cnt
        FROM tx_mat_sorted WHERE split = 0
        GROUP BY method_bucket_id
        ORDER BY cnt DESC
    """).fetchall()

    topk_ids = np.array([r[0] for r in rows[:K]], dtype=np.int64)
    oov_id = K + 1
    n_classes = K + 2

    # Build dict mapping: raw method_bucket_id → compact ID
    method_map = {0: 0}  # padding stays padding
    for i, mid in enumerate(topk_ids):
        method_map[int(mid)] = i + 1

    # Create DuckDB lookup table for JOIN-based remapping in export_split
    con.execute("DROP TABLE IF EXISTS method_vocab")
    con.execute("CREATE TABLE method_vocab (raw_id BIGINT, compact_id INTEGER)")
    values = [(int(k), int(v)) for k, v in method_map.items()]
    con.executemany("INSERT INTO method_vocab VALUES (?, ?)", values)
    log.info("  method_vocab table: %d entries (K=%d, OOV=%d)", len(values), K, oov_id)

    # Compute compact frequencies
    compact_freq = np.zeros(n_classes, dtype=np.float64)
    for raw_id, cnt in rows:
        cid = method_map.get(int(raw_id), oov_id)
        compact_freq[cid] += cnt

    return topk_ids, method_map, compact_freq


def build_tail_mask(compact_freq: np.ndarray, K: int) -> np.ndarray:
    """Identify tail (rare) classes: bottom 10% of top-K by frequency.

    Returns a boolean mask of shape (K+2,) where True = tail class.
    Used for tail-targeted sampling during training to improve rare-class recall.
    """
    n_classes = K + 2
    freq_topk = compact_freq[1:K+1]
    thr = np.percentile(freq_topk, 10)
    mask = np.zeros(n_classes, dtype=bool)
    mask[1:K+1] = freq_topk <= thr
    log.info("  Tail classes: %d (threshold=%.0f)", mask.sum(), thr)
    return mask


# =========================
# Continuous Stats
# =========================

def compute_cont_stats(
    con: duckdb.DuckDBPyConnection,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-column mean and std from train split for standardization.

    Returns (mean, std) as float32 arrays of shape (len(ALL_CONT_COLS),).
    - First N_STANDARDIZED columns: actual train-split mean/std.
    - Binary columns: forced to mean=0, std=1 (pass-through, no normalization).
    Columns with near-zero or NaN std default to 1.0 to avoid division-by-zero.
    """
    # Compute stats only for standardized continuous columns
    cols = ", ".join(
        [f"AVG({c}) AS mean_{c}, STDDEV_SAMP({c}) AS std_{c}" for c in STD_COLS]
    )
    row = con.execute(
        f"SELECT {cols} FROM tx_mat_sorted WHERE split = 0"
    ).fetchone()

    means, stds = [], []
    for i in range(0, len(row), 2):
        m = float(row[i]) if row[i] is not None and not math.isnan(float(row[i])) else 0.0
        s = float(row[i+1]) if row[i+1] is not None and float(row[i+1]) > 1e-12 and not math.isnan(float(row[i+1])) else 1.0
        means.append(m)
        stds.append(s)

    # Binary features: mean=0, std=1 (no normalization)
    for _ in BINARY_COLS:
        means.append(0.0)
        stds.append(1.0)

    return np.array(means, dtype=np.float32), np.array(stds, dtype=np.float32)


# =========================
# Per-Split Export
# =========================

def export_split(
    con: duckdb.DuckDBPyConnection,
    split_id: int,
    split_name: str,
    export_dir: str,
    tail_mask: np.ndarray,
    K: int,
) -> np.ndarray:
    """Export one split's data as numpy arrays for training.

    For val (split=1) and test (split=2), prior-split rows are included so
    that the GRU has the wallet's full history as context. Train rows appear
    before val rows for each wallet, giving the model the same temporal
    context it would have at inference time. Eligible prediction targets are
    still restricted to the target split only (via eligible_{split} tables).

    Produces in {export_dir}/{split_name}/:
      - disc.npy: (N, 5) uint16 discrete features (method already remapped)
      - cont.npy: (N, 29) float32 numeric features (18 standardized + 11 binary)
      - offsets.npy: (n_wallets+1,) int64 prefix sums for wallet boundaries
      - eligible.npy: (n_eligible, 2) int32 [wallet_idx, local_offset] pairs
      - eligible_wallet_offsets.npy: (n_wallets+1,) int32 prefix sums per wallet
      - method_raw.npy: (N,) int64 original method IDs before remapping
      - tail_pool.npy / head_pool.npy: (train only) indices into eligible array

    Returns the remapped disc array for downstream cat_maxima computation.
    """
    out_dir = os.path.join(export_dir, split_name)
    os.makedirs(out_dir, exist_ok=True)

    # Skip if already exported (resume after partial failure)
    disc_path = os.path.join(out_dir, "disc.npy")
    cont_path = os.path.join(out_dir, "cont.npy")
    if os.path.exists(disc_path) and os.path.exists(cont_path):
        log.info("--- Skipping %s (split=%d): already exported ---", split_name, split_id)
        return np.load(disc_path, mmap_mode="r")

    t0 = time.time()
    oov_id = K + 1
    cont_cols_sql = ", ".join(f"t.{c}" for c in ALL_CONT_COLS)
    # Disc cols: method_bucket_id remapped via JOIN, others from t directly
    other_disc = [c for c in DISC_COLS if c != "method_bucket_id"]
    other_disc_sql = ", ".join(f"t.{c}" for c in other_disc)

    log.info("--- Exporting %s (split=%d) ---", split_name, split_id)
    if split_id > 0:
        log.info("  Including prior-split rows as context (split <= %d)", split_id)

    # Fetch rows for this split, sorted by wallet_id, rn.
    # For val/test, include prior-split rows so wallets have full history as
    # context. Train: only split=0. Val: split<=1. Test: split<=2.
    # Eligible targets are still restricted to the target split only.
    if split_id == 0:
        split_filter = "t.split = 0"
    else:
        split_filter = f"t.split <= {split_id}"

    # method_bucket_id is remapped to compact IDs via LEFT JOIN to method_vocab.
    # Unmatched methods (not in top-K) get OOV ID.
    log.info("  Querying %s rows from DuckDB (filter: %s, sorting by wallet_id, rn)...",
             split_name, split_filter)
    data = con.execute(f"""
        SELECT t.wallet_id, t.rn,
               COALESCE(mv.compact_id, {oov_id}) AS method_bucket_id,
               {other_disc_sql},
               t.method_bucket_id AS method_bucket_id_raw,
               {cont_cols_sql}
        FROM tx_mat_sorted t
        LEFT JOIN method_vocab mv ON t.method_bucket_id = mv.raw_id
        WHERE {split_filter}
        ORDER BY t.wallet_id, t.rn
    """).fetchnumpy()
    log.info("  Query complete (%.1fs)", time.time() - t0)

    wallet_ids = data["wallet_id"].astype(np.int64)
    rn_vals = data["rn"].astype(np.int32)
    N = len(wallet_ids)
    log.info("  Rows: %s", f"{N:,}")

    # Build disc array (uint16) — method_bucket_id already remapped by DuckDB JOIN
    log.info("  Building disc/cont arrays...")
    disc_parts = []
    for c in DISC_COLS:
        disc_parts.append(data[c].astype(np.uint16))
    disc = np.stack(disc_parts, axis=1)

    # Build cont array (float32): standardized continuous + binary features
    cont = np.stack(
        [data[c].astype(np.float32) for c in ALL_CONT_COLS], axis=1
    )

    # method_raw: original method_bucket_id as int64 (before remapping)
    method_raw = data["method_bucket_id_raw"].astype(np.int64)

    log.info("  disc %s, cont %s (%.1fs)", disc.shape, cont.shape, time.time() - t0)

    # Build wallet offsets from wallet_id boundaries
    unique_wids, first_idx, counts = np.unique(
        wallet_ids, return_index=True, return_counts=True
    )
    n_wallets = len(unique_wids)

    # Verify: first_idx should be sorted (they are, since data is sorted by wallet_id)
    assert np.all(first_idx[:-1] < first_idx[1:]), "wallet_ids not contiguous"

    offsets = np.zeros(n_wallets + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    assert offsets[-1] == N, f"offsets[-1]={offsets[-1]} != N={N}"

    # Validate rn is consecutive (no gaps) per wallet within this export.
    # For val/test, prior-split rows are included, so rn starts at 1 for
    # most wallets (their full history is present). For train-only wallets
    # appearing in val/test, rn also starts at 1.
    for i in range(min(n_wallets, 1000)):  # spot-check first 1000 wallets
        s, e = offsets[i], offsets[i+1]
        actual_rn = rn_vals[s:e]
        expected_rn = np.arange(actual_rn[0], actual_rn[0] + (e - s), dtype=np.int32)
        assert np.array_equal(actual_rn, expected_rn), (
            f"Wallet idx={i} (id={unique_wids[i]}): rn not consecutive. "
            f"Expected {actual_rn[0]}..{actual_rn[0]+e-s-1}, "
            f"got {actual_rn[:5]}...{actual_rn[-5:]}"
        )
    # Full validation: check rn has no gaps (diff == 1 within each wallet)
    if N > 1:
        rn_diff = np.diff(rn_vals)
        # Diffs at wallet boundaries can be anything; within-wallet diffs must be 1
        boundary_mask = np.zeros(N - 1, dtype=bool)
        boundary_mask[first_idx[1:] - 1] = True
        within_diffs = rn_diff[~boundary_mask]
        bad = np.sum(within_diffs != 1)
        assert bad == 0, f"rn has {bad} non-consecutive gaps within wallets"
    log.info("  rn validation passed (%s wallets)", f"{n_wallets:,}")

    # Validate discrete feature ranges: all embedded categoricals, min >= 1 (0 = padding)
    # Skip method_bucket_id (already remapped to compact IDs)
    for j, col_name in enumerate(DISC_COLS):
        if col_name == "method_bucket_id":
            continue  # compact IDs assigned by DuckDB JOIN
        col_min = int(disc[:, j].min())
        col_max = int(disc[:, j].max())
        assert col_min >= 1, f"{col_name}: min={col_min}, expected >= 1 (padding-safe)"
        log.info("  %s: min=%d, max=%d", col_name, col_min, col_max)

    # Build wallet_id → wallet_idx dense lookup (may allocate large array if
    # wallet IDs are sparse, but this is acceptable for a one-time export step)
    wid_to_idx = np.full(unique_wids.max() + 1, -1, dtype=np.int32)
    wid_to_idx[unique_wids] = np.arange(n_wallets, dtype=np.int32)

    # Build eligible array
    elig_data = con.execute(f"""
        SELECT wallet_id, target_rn
        FROM eligible_{split_name}
        ORDER BY wallet_id, target_rn
    """).fetchnumpy()

    elig_wids = elig_data["wallet_id"].astype(np.int64)
    elig_rns = elig_data["target_rn"].astype(np.int32)
    n_elig = len(elig_wids)
    log.info("  Eligible targets: %s", f"{n_elig:,}")

    # Map wallet_id → wallet_idx, target_rn → target_local_offset (0-based)
    elig_wallet_idx = wid_to_idx[elig_wids]
    assert np.all(elig_wallet_idx >= 0), "Some eligible wallet_ids not found in split"

    # rn is global per-wallet, so subtract each wallet's starting rn in this split
    # to get 0-based local offset within the split's slice
    wallet_start_rn = rn_vals[offsets[:-1]]  # first rn per wallet in this split
    elig_local_offset = elig_rns - wallet_start_rn[elig_wallet_idx]

    # Validate offsets are within wallet bounds
    wallet_lengths = offsets[elig_wallet_idx + 1] - offsets[elig_wallet_idx]
    assert np.all(elig_local_offset < wallet_lengths), (
        "Some eligible target_local_offsets exceed wallet length"
    )
    assert np.all(elig_local_offset >= 0), "Negative target_local_offset"

    eligible = np.stack([elig_wallet_idx, elig_local_offset], axis=1).astype(np.int32)

    # Build eligible_wallet_offsets (prefix-sum per wallet)
    elig_w_counts = np.zeros(n_wallets, dtype=np.int32)
    np.add.at(elig_w_counts, elig_wallet_idx, 1)
    elig_w_offsets = np.zeros(n_wallets + 1, dtype=np.int32)
    elig_w_offsets[1:] = np.cumsum(elig_w_counts)
    assert elig_w_offsets[-1] == n_elig

    # Save arrays (can be slow if writing to Google Drive)
    log.info("  Saving arrays to %s ...", out_dir)
    t_save = time.time()
    np.save(os.path.join(out_dir, "offsets.npy"), offsets)
    np.save(os.path.join(out_dir, "disc.npy"), disc)
    log.info("    disc.npy saved (%.1fs)", time.time() - t_save)
    np.save(os.path.join(out_dir, "cont.npy"), cont)
    log.info("    cont.npy saved (%.1fs)", time.time() - t_save)
    np.save(os.path.join(out_dir, "method_raw.npy"), method_raw)
    np.save(os.path.join(out_dir, "eligible.npy"), eligible)
    np.save(os.path.join(out_dir, "eligible_wallet_offsets.npy"), elig_w_offsets)
    log.info("    All arrays saved (%.1fs)", time.time() - t_save)

    # Build tail_pool / head_pool for train (disc[:,0] already has compact IDs)
    if split_name == "train" and tail_mask is not None:
        global_target_idx = offsets[eligible[:, 0]] + eligible[:, 1]
        target_method_compact = disc[global_target_idx, 0]
        is_tail = tail_mask[target_method_compact]
        tail_pool = np.where(is_tail)[0].astype(np.int32)
        head_pool = np.where(~is_tail)[0].astype(np.int32)
        np.save(os.path.join(out_dir, "tail_pool.npy"), tail_pool)
        np.save(os.path.join(out_dir, "head_pool.npy"), head_pool)
        log.info("  Tail pool: %s (%.2f%%)", f"{len(tail_pool):,}", len(tail_pool)/n_elig*100)
        log.info("  Head pool: %s", f"{len(head_pool):,}")

    log.info("  Saved to %s (%.1fs)", out_dir, time.time()-t0)
    return disc


# =========================
# Remap Method Vocab (K change)
# =========================

def remap_method_vocab(export_dir: str, new_K: int, duckdb_path: str) -> None:
    """Remap method vocabulary to a new K without full re-export.

    This is much faster than a full export: only re-computes the top-K mapping,
    updates disc[:,0] in each split, and recomputes tail/head pools for training.
    Requires the DuckDB file to still have tx_mat_sorted for frequency computation.
    """
    log.info("=== Remapping method vocab to K=%d ===", new_K)
    con = duckdb.connect(duckdb_path)

    topk_ids, method_map, compact_freq = build_topk_mapping(con, new_K)
    tail_mask = build_tail_mask(compact_freq, new_K)
    con.close()

    oov_id = new_K + 1
    remapper = MethodRemapper(method_map, oov_id)

    stats_dir = os.path.join(export_dir, "stats")
    _save_method_map(os.path.join(stats_dir, "method_map.json"), method_map)
    np.save(os.path.join(stats_dir, "topk_methods.npy"), topk_ids)
    np.save(os.path.join(stats_dir, "compact_freq.npy"), compact_freq)
    np.save(os.path.join(stats_dir, "tail_topk_mask.npy"), tail_mask)

    for split_name in ["train", "val", "test"]:
        split_dir = os.path.join(export_dir, split_name)
        method_raw = np.load(os.path.join(split_dir, "method_raw.npy"))
        disc = np.load(os.path.join(split_dir, "disc.npy"))

        disc[:, 0] = remapper.remap(method_raw).astype(np.uint16)
        np.save(os.path.join(split_dir, "disc.npy"), disc)
        log.info("  Remapped %s disc[:,0]", split_name)

        if split_name == "train":
            offsets = np.load(os.path.join(split_dir, "offsets.npy"))
            eligible = np.load(os.path.join(split_dir, "eligible.npy"))
            global_target_idx = offsets[eligible[:, 0]] + eligible[:, 1]
            target_compact = disc[global_target_idx, 0]
            is_tail = tail_mask[target_compact]
            np.save(os.path.join(split_dir, "tail_pool.npy"),
                    np.where(is_tail)[0].astype(np.int32))
            np.save(os.path.join(split_dir, "head_pool.npy"),
                    np.where(~is_tail)[0].astype(np.int32))
            log.info("  Recomputed tail/head pools: %s tail, %s head",
                     f"{is_tail.sum():,}", f"{(~is_tail).sum():,}")

    log.info("Remap complete.")


# =========================
# Main
# =========================

def main():
    parser = argparse.ArgumentParser(description="Materialize DuckDB + export numpy arrays")
    parser.add_argument("--parquet_dir", type=str, default="./parquet_all")
    parser.add_argument("--export_dir", type=str, default="./export")
    parser.add_argument("--duckdb_path", type=str, default="./tx_cache.duckdb")
    parser.add_argument("--top_k", type=int, default=2000)
    parser.add_argument("--memory_limit", type=str, default="4GB")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--remap_only", action="store_true",
                        help="Only remap method vocab (change K) without full re-export")
    parser.add_argument("--local_staging", type=str, default=None,
                        help="Write to this local dir first, then copy to export_dir (faster for Drive)")
    parser.add_argument("--heavy_sender_threshold", type=int, default=0,
                        help="Exclude wallets with >= N train-split tx from training (0=disabled)")
    args = parser.parse_args()

    if args.remap_only:
        remap_method_vocab(args.export_dir, args.top_k, args.duckdb_path)
        return

    parquet_glob = os.path.join(args.parquet_dir, "*.parquet")
    final_export_dir = args.export_dir
    if args.local_staging:
        work_dir = args.local_staging
        log.info("Local staging enabled: writing to %s, will copy to %s",
                 work_dir, final_export_dir)
    else:
        work_dir = args.export_dir
    os.makedirs(work_dir, exist_ok=True)

    # Connect to DuckDB
    con = duckdb.connect(args.duckdb_path)
    con.execute(f"PRAGMA memory_limit='{args.memory_limit}';")
    con.execute(f"PRAGMA threads={args.threads};")
    tmp_dir = os.path.join(os.path.dirname(args.duckdb_path), "duckdb_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    con.execute(f"PRAGMA temp_directory='{tmp_dir}';")
    con.execute("SET preserve_insertion_order=false;")
    con.execute("SET max_temp_directory_size='50GiB';")
    log.info("DuckDB: memory_limit=%s, threads=%d", args.memory_limit, args.threads)

    # Step 1: Materialize
    materialize(con, parquet_glob, heavy_sender_threshold=args.heavy_sender_threshold)

    # Step 2: Compute stats
    log.info("=== Computing stats ===")
    cont_mean, cont_std = compute_cont_stats(con)
    log.info("  cont_mean: %s", cont_mean)
    log.info("  cont_std: %s", cont_std)

    # Step 3: Top-K mapping
    K = args.top_k
    topk_ids, method_map, compact_freq = build_topk_mapping(con, K)
    oov_frac = compact_freq[K+1] / compact_freq.sum()
    log.info("  Top-K: K=%d, oov_fraction=%.3f", K, oov_frac)
    log.info("  Top-5 cover %.1f%%", compact_freq[1:6].sum()/compact_freq.sum()*100)

    tail_mask = build_tail_mask(compact_freq, K)

    # Step 4: Save stats
    stats_dir = os.path.join(work_dir, "stats")
    os.makedirs(stats_dir, exist_ok=True)
    np.save(os.path.join(stats_dir, "cont_mean.npy"), cont_mean)
    np.save(os.path.join(stats_dir, "cont_std.npy"), cont_std)
    _save_method_map(os.path.join(stats_dir, "method_map.json"), method_map)
    np.save(os.path.join(stats_dir, "topk_methods.npy"), topk_ids)
    np.save(os.path.join(stats_dir, "compact_freq.npy"), compact_freq)
    np.save(os.path.join(stats_dir, "tail_topk_mask.npy"), tail_mask)

    # Step 5: Export per-split arrays
    all_disc = []
    for split_id, split_name in [(0, "train"), (1, "val"), (2, "test")]:
        disc = export_split(con, split_id, split_name, work_dir, tail_mask, K)
        all_disc.append(disc)

    # Step 6: Compute cat_maxima from all exported disc arrays
    combined_disc = np.concatenate(all_disc, axis=0)
    cat_maxima = {}
    for j, col_name in enumerate(DISC_COLS):
        if col_name == "method_bucket_id":
            continue  # method is already compact, not used for cat_maxima
        cat_maxima[f"max_{col_name}"] = int(combined_disc[:, j].max())

    # Use the naming convention the model expects
    cat_maxima_model = {
        "max_txtype": cat_maxima["max_transaction_type"],
        "max_hod": cat_maxima["max_hour_of_day"],
        "max_dow": cat_maxima["max_day_of_week"],
        "max_action_family": cat_maxima["max_action_family_id"],
    }
    with open(os.path.join(stats_dir, "cat_maxima.json"), "w") as f:
        json.dump(cat_maxima_model, f, indent=2)
    log.info("cat_maxima (from exported data): %s", cat_maxima_model)

    del combined_disc, all_disc

    con.close()

    # Copy from local staging to final export dir (e.g. Google Drive)
    if args.local_staging and work_dir != final_export_dir:
        log.info("Copying %s -> %s ...", work_dir, final_export_dir)
        t_copy = time.time()
        if os.path.exists(final_export_dir):
            shutil.rmtree(final_export_dir)
        shutil.copytree(work_dir, final_export_dir)
        log.info("Copy complete (%.1fs)", time.time() - t_copy)

    # Print summary
    log.info("=== Export Summary ===")
    total_bytes = 0
    for root, dirs, files in os.walk(final_export_dir):
        for fname in files:
            fpath = os.path.join(root, fname)
            sz = os.path.getsize(fpath)
            total_bytes += sz
    log.info("Total export size: %.2f GB", total_bytes / 1e9)
    log.info("Export directory: %s", os.path.abspath(final_export_dir))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    main()
