"""Post-training calibration: cadence subscore and wallet-level aggregation.

Utility functions imported by evaluation notebooks. Keeps heavy scoring logic
out of notebook cells.

Functions:
  compute_cadence_subscore  -- per-wallet causal EW z-score of temporal features
  aggregate_wallet_scores   -- per-wallet mean-of-top-N aggregation
"""

import numpy as np

from model import ALL_CONT_COLS

# Default temporal features for cadence subscore.
# These are already in the GRU tx_profile head -- this is a wallet-relative
# cadence subscore, not an independent burst detector. A true second detector
# would need upstream window counts (cnt_5m, cnt_1h, etc.).
CADENCE_FEATURES = ["log_seconds_since_last_tx", "nonce_velocity", "nonce_gap"]


def compute_cadence_subscore(
    cont_mmap,
    offsets,
    eligible,
    feature_names=None,
    ew_alpha=0.05,
    std_floor=0.01,
):
    """Per-wallet causal EW z-score of temporal features.

    Warm-starts EW state from context rows (train/val history in cont_mmap)
    before scoring eligible targets. Captures cadence/rate shifts relative
    to the wallet's own recent behavior.

    Args:
        cont_mmap: Memory-mapped raw (un-standardized) continuous array,
            shape (N_total_rows, N_cont_features). Typically test_ds.cont.
        offsets: Wallet start positions in cont_mmap, shape (n_wallets + 1,).
            Typically test_ds.offsets.
        eligible: Eligible target array, shape (N_eligible, 2) with columns
            (wallet_idx, local_offset). Sorted by (wallet_idx, local_offset).
            Typically test_ds.eligible.
        feature_names: List of feature names from ALL_CONT_COLS to use.
            Defaults to CADENCE_FEATURES.
        ew_alpha: EW decay parameter. Halflife ~ ln(2)/alpha.
        std_floor: Floor applied to EW std (not variance) to prevent
            division by near-zero.

    Returns:
        scores: np.ndarray of shape (N_eligible,), dtype float32.
            Mean absolute z-score across features for each eligible target.
            Zero for targets with < 2 prior observations.
    """
    if feature_names is None:
        feature_names = CADENCE_FEATURES
    feat_indices = [ALL_CONT_COLS.index(f) for f in feature_names]
    n_feat = len(feat_indices)
    N = len(eligible)
    scores = np.zeros(N, dtype=np.float32)

    wallet_ids = eligible[:, 0]
    unique_w, w_starts, w_counts = np.unique(
        wallet_ids, return_index=True, return_counts=True
    )

    # Verify eligible offsets are contiguous within each wallet.
    # If not, we cannot bulk-read eligible features safely.
    for w, elig_start, elig_count in zip(unique_w, w_starts, w_counts):
        if elig_count > 1:
            gaps = np.diff(eligible[elig_start:elig_start + elig_count, 1])
            if not np.all(gaps == 1):
                bad = gaps[gaps != 1]
                raise ValueError(
                    f"Wallet {w}: eligible offsets not contiguous "
                    f"({len(bad)} gaps != 1, first 5: {bad[:5]}). "
                    f"Cannot use contiguous-block optimization."
                )

    for w, elig_start, elig_count in zip(unique_w, w_starts, w_counts):
        wallet_global_start = int(offsets[w])
        first_elig_local = int(eligible[elig_start, 1])

        ew_mean = np.zeros(n_feat, dtype=np.float64)
        ew_var = np.zeros(n_feat, dtype=np.float64)
        n_seen = 0

        # Phase 1: warm-start from context rows (train/val history before
        # first eligible target). Builds a meaningful EW baseline from
        # real wallet history.
        if first_elig_local > 0:
            ctx = np.array(
                cont_mmap[
                    wallet_global_start:wallet_global_start + first_elig_local
                ][:, feat_indices],
                dtype=np.float64,
            )
            for t in range(len(ctx)):
                n_seen += 1
                x = ctx[t]
                if n_seen == 1:
                    ew_mean[:] = x
                else:
                    delta = x - ew_mean
                    ew_mean = (1 - ew_alpha) * ew_mean + ew_alpha * x
                    ew_var = (1 - ew_alpha) * (ew_var + ew_alpha * delta * delta)

        # Phase 2: score eligible targets (contiguous block).
        elig_global_start = wallet_global_start + first_elig_local
        elig_feats = np.array(
            cont_mmap[
                elig_global_start:elig_global_start + elig_count
            ][:, feat_indices],
            dtype=np.float64,
        )
        for t in range(elig_count):
            x = elig_feats[t]

            if n_seen >= 2:
                ew_std = np.maximum(np.sqrt(ew_var), std_floor)
                z = np.abs((x - ew_mean) / ew_std)
                scores[elig_start + t] = float(z.mean())
            # else: score stays 0 (insufficient history)

            # EW update after scoring (causal: score uses state before this tx)
            n_seen += 1
            if n_seen == 1:
                ew_mean[:] = x
                ew_var[:] = 0.0
            else:
                delta = x - ew_mean
                ew_mean = (1 - ew_alpha) * ew_mean + ew_alpha * x
                ew_var = (1 - ew_alpha) * (ew_var + ew_alpha * delta * delta)

    return scores


def aggregate_wallet_scores(scores, eligible, agg_top_n=3):
    """Per-wallet aggregation: mean of top-N scores.

    Uses contiguous slices (eligible is sorted by wallet_idx).

    Args:
        scores: Per-target score array, shape (N_eligible,).
        eligible: Eligible target array, shape (N_eligible, 2).
        agg_top_n: Number of top scores to average per wallet.

    Returns:
        unique_wallet_idxs: np.ndarray of unique wallet indices.
        wallet_agg: np.ndarray of aggregated scores per wallet.
    """
    assert len(scores) == len(eligible), (
        f"scores length {len(scores)} != eligible length {len(eligible)}"
    )
    assert agg_top_n >= 1, f"agg_top_n must be >= 1, got {agg_top_n}"

    wallet_ids = eligible[:, 0]
    unique_w, w_starts, w_counts = np.unique(
        wallet_ids, return_index=True, return_counts=True
    )
    n_wallets = len(unique_w)
    wallet_agg = np.full(n_wallets, -np.inf, dtype=np.float64)

    for i, (start, count) in enumerate(zip(w_starts, w_counts)):
        w_scores = scores[start:start + count]
        if len(w_scores) >= agg_top_n:
            top_n = np.partition(w_scores, -agg_top_n)[-agg_top_n:]
            wallet_agg[i] = top_n.mean()
        elif len(w_scores) > 0:
            wallet_agg[i] = w_scores.mean()

    return unique_w, wallet_agg
