"""Evaluation, temperature calibration, anomaly scoring, and inference.

This module provides:
  - evaluate_with_acc: evaluation loop with action_family accuracy
  - evaluate_action_family_per_class: per-family precision/recall/F1 + confusion summary
  - calibrate_temperatures: grid search for optimal action_family temperature
  - compute_anomaly_components: per-sample anomaly score breakdown (4 heads)
  - compute_marginal_stats / compute_marginal_baseline: population-marginal naive baseline
  - score_transaction: single-transaction inference API

Anomaly composite uses 4 heads with inverse-variance weighting:
  action_family_nll, dest_error, spender_error, tx_profile_error
Each component is z-score normalized by its empirical std, then averaged.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import (
    AF_SEMIBROAD_NAMES,
    AUTHORIZATION_MASK_CONT_IDX,
    ALL_CONT_COLS,
    DISC_COLS,
    N_AF_SEMIBROAD_CLASSES,
    N_STANDARDIZED,
    HEAD_DEST_IDX,
    HEAD_DEST_BIN,
    HEAD_SPENDER_IDX,
    HEAD_SPENDER_BIN,
    HEAD_TX_PROFILE_IDX,
    HEAD_TX_PROFILE_BIN,
    Config,
    GRUBehaviorModel,
    LossComputer,
)


# =========================
# Evaluation
# =========================

@torch.no_grad()
def evaluate_with_acc(
    model: nn.Module,
    loader: DataLoader,
    cfg: Config,
    loss_computer: LossComputer,
    max_batches: int = 0,
) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    """Run evaluation over a DataLoader and compute metrics.

    Args:
        model: trained GRUBehaviorModel
        loader: val or test DataLoader
        cfg: Config with device info
        loss_computer: pre-built LossComputer for multi-task loss
        max_batches: cap evaluation to this many batches (0 = all batches)

    Returns:
        (avg_loss, per_head_losses, diagnostics)
        where diagnostics includes af_acc1.
    """
    model.eval()
    total_loss = 0.0
    n = 0
    head_accum: Dict[str, float] = {}
    af_correct = 0
    af_total = 0

    for i, batch in enumerate(loader):
        if max_batches > 0 and i >= max_batches:
            break
        for k in batch:
            batch[k] = batch[k].to(cfg.device, non_blocking=True)

        out = model(batch["disc"], batch["cont"], batch["length"])
        loss, head_losses = loss_computer(out, batch)

        total_loss += loss.item()
        for hk, hv in head_losses.items():
            head_accum[hk] = head_accum.get(hk, 0.0) + hv
        n += 1

        y_af = batch["y_action_family"]
        af_pred = out["logits_action_family"].argmax(dim=1)
        af_correct += (af_pred == y_af).sum().item()
        af_total += y_af.numel()

    avg_heads = {hk: hv / max(n, 1) for hk, hv in head_accum.items()}

    diag = {
        "af_acc1": af_correct / max(af_total, 1),
    }

    return (
        total_loss / max(n, 1),
        avg_heads,
        diag,
    )


@torch.no_grad()
def evaluate_action_family_per_class(
    model: nn.Module,
    loader: DataLoader,
    cfg: Config,
    head_temperatures: Optional[Dict[str, float]] = None,
    max_batches: int = 0,
    family_names: Optional[Dict[int, str]] = None,
    top_confusions: int = 2,
) -> Tuple[List[Dict[str, object]], np.ndarray, Dict[str, float]]:
    """Compute per-class action-family metrics over an evaluation loader.

    The GRU uses padding-safe +1 shifted action-family IDs, so the returned
    per-class rows include both the shifted class index used by the model and
    the raw taxonomy ID used in SQL/docs.

    Args:
        model: trained GRUBehaviorModel
        loader: evaluation DataLoader (SequentialEvalDataset recommended)
        cfg: Config with device info
        head_temperatures: optional per-head temperatures from calibration
        max_batches: optional cap for quick sampled diagnostics (0 = all batches)
        family_names: optional mapping from raw action_family_id -> readable name
        top_confusions: number of strongest off-diagonal confusion targets to report

    Returns:
        (rows, confusion_matrix, summary)
        rows: list of per-class metric dicts sorted by support descending
        confusion_matrix: (n_classes, n_classes) counts on shifted labels
        summary: overall action-family evaluation summary
    """
    model.eval()
    family_names = family_names or AF_SEMIBROAD_NAMES
    t_action_family = 1.0
    if head_temperatures:
        t_action_family = head_temperatures.get("action_family", 1.0)

    n_classes = model.head_action_family.out_features
    support = np.zeros(n_classes, dtype=np.int64)
    pred_count = np.zeros(n_classes, dtype=np.int64)
    correct = np.zeros(n_classes, dtype=np.int64)
    nll_sum = np.zeros(n_classes, dtype=np.float64)
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    nll_chunks: List[List[np.ndarray]] = [[] for _ in range(n_classes)]

    total = 0
    for i, batch in enumerate(loader):
        if max_batches > 0 and i >= max_batches:
            break
        for k in batch:
            batch[k] = batch[k].to(cfg.device, non_blocking=True)

        out = model(batch["disc"], batch["cont"], batch["length"])
        logits_af = out["logits_action_family"]
        if t_action_family != 1.0:
            logits_af = logits_af / t_action_family

        y_af = batch["y_action_family"].clamp(0, logits_af.shape[-1] - 1)
        pred_af = logits_af.argmax(dim=1)
        af_nll = F.cross_entropy(logits_af, y_af, reduction="none")

        y_np = y_af.cpu().numpy().astype(np.int64, copy=False)
        pred_np = pred_af.cpu().numpy().astype(np.int64, copy=False)
        nll_np = af_nll.cpu().numpy().astype(np.float64, copy=False)

        support += np.bincount(y_np, minlength=n_classes)
        pred_count += np.bincount(pred_np, minlength=n_classes)
        nll_sum += np.bincount(y_np, weights=nll_np, minlength=n_classes)
        confusion += np.bincount(
            y_np * n_classes + pred_np, minlength=n_classes * n_classes
        ).reshape(n_classes, n_classes)

        match = (y_np == pred_np)
        if match.any():
            correct += np.bincount(y_np[match], minlength=n_classes)

        for cls_shifted in np.unique(y_np):
            nll_chunks[int(cls_shifted)].append(nll_np[y_np == cls_shifted])

        total += y_np.size

    rows: List[Dict[str, object]] = []
    for cls_shifted in range(1, n_classes):
        cls_support = int(support[cls_shifted])
        cls_pred = int(pred_count[cls_shifted])
        cls_tp = int(correct[cls_shifted])
        if cls_support == 0 and cls_pred == 0:
            continue

        raw_id = cls_shifted - 1
        precision = cls_tp / cls_pred if cls_pred > 0 else 0.0
        recall = cls_tp / cls_support if cls_support > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        mean_nll = nll_sum[cls_shifted] / cls_support if cls_support > 0 else float("nan")
        if nll_chunks[cls_shifted]:
            cls_nll = np.concatenate(nll_chunks[cls_shifted])
            median_nll = float(np.median(cls_nll))
            p95_nll = float(np.percentile(cls_nll, 95))
        else:
            median_nll = float("nan")
            p95_nll = float("nan")

        off_diag = confusion[cls_shifted].copy()
        off_diag[cls_shifted] = 0
        top_pairs = []
        if top_confusions > 0 and off_diag.sum() > 0:
            top_idx = np.argsort(off_diag)[::-1]
            for pred_shifted in top_idx[:top_confusions]:
                conf_count = int(off_diag[pred_shifted])
                if conf_count <= 0:
                    continue
                pred_raw_id = int(pred_shifted - 1)
                if int(pred_shifted) == 0:
                    pred_name = "padding"
                else:
                    pred_name = family_names.get(
                        pred_raw_id, f"family_{pred_raw_id}"
                    )
                top_pairs.append({
                    "pred_action_family_id": pred_raw_id,
                    "pred_action_family": pred_name,
                    "count": conf_count,
                    "row_pct": conf_count / cls_support if cls_support > 0 else 0.0,
                })

        row: Dict[str, object] = {
            "action_family_id": raw_id,
            "action_family_id_shifted": cls_shifted,
            "action_family": family_names.get(raw_id, f"family_{raw_id}"),
            "support": cls_support,
            "pred_count": cls_pred,
            "support_pct": cls_support / max(total, 1),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "mean_nll": float(mean_nll),
            "median_nll": median_nll,
            "p95_nll": p95_nll,
            "top_confusions": top_pairs,
        }
        rows.append(row)

    rows.sort(key=lambda row: (-int(row["support"]), int(row["action_family_id"])))

    summary = {
        "n_targets": int(total),
        "n_families_seen": int(sum(1 for row in rows if int(row["support"]) > 0)),
        "af_acc1": float(correct.sum() / max(total, 1)),
    }
    return rows, confusion, summary


# =========================
# Temperature Calibration
# =========================

@torch.no_grad()
def calibrate_temperatures(
    model: nn.Module,
    loader: DataLoader,
    cfg: Config,
    max_batches: int = 200,
) -> Dict[str, float]:
    """Grid search for action_family temperature minimizing NLL on val set.

    Only the action_family classification head has a temperature parameter.
    Regression heads (dest, spender, tx_profile) have no temperature.

    Returns:
        Dict mapping head name to best temperature.
    """
    model.eval()
    temps = [0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0]
    nll_sums = {T: 0.0 for T in temps}
    count = 0

    for i, batch in enumerate(loader):
        if max_batches > 0 and i >= max_batches:
            break
        for k in batch:
            batch[k] = batch[k].to(cfg.device, non_blocking=True)
        out = model(batch["disc"], batch["cont"], batch["length"])

        logits = out["logits_action_family"]
        labels = batch["y_action_family"].clamp(0, logits.shape[-1] - 1)
        for T in temps:
            nll_sums[T] += F.cross_entropy(
                logits / T, labels, reduction="sum"
            ).item()
        count += labels.numel()

    best_T = min(nll_sums, key=nll_sums.get)
    print(f"Action-family temperature calibration ({count} samples):")
    for T in temps:
        marker = " <-- best" if T == best_T else ""
        print(f"  T={T:.2f}  NLL={nll_sums[T] / count:.4f}{marker}")

    return {"action_family": best_T}


@torch.no_grad()
def evaluate_and_score(
    model: nn.Module,
    loader: DataLoader,
    cfg: Config,
    loss_computer: LossComputer,
    head_temperatures: Optional[Dict[str, float]] = None,
    max_batches: int = 0,
) -> Tuple[float, Dict[str, float], Dict[str, float], Dict[str, np.ndarray], np.ndarray]:
    """Combined evaluation + anomaly scoring in a single pass.

    Args:
        model: trained GRUBehaviorModel
        loader: test DataLoader (SequentialEvalDataset recommended)
        cfg: Config with device info
        loss_computer: pre-built LossComputer for multi-task loss
        head_temperatures: per-head temperatures (action_family only)
        max_batches: stop after this many batches (0 = all)

    Returns:
        (avg_loss, per_head_losses, diagnostics, all_components, composite)
    """
    t_action_family = 1.0
    if head_temperatures:
        t_action_family = head_temperatures.get("action_family", 1.0)

    model.eval()
    total_loss = 0.0
    n = 0
    head_accum: Dict[str, float] = {}
    af_correct = 0
    af_total = 0

    comp_lists = {k: [] for k in [
        "action_family_nll", "dest_error", "spender_error",
        "tx_profile_error",
    ]}

    for i, batch in enumerate(loader):
        if max_batches > 0 and i >= max_batches:
            break
        for k in batch:
            batch[k] = batch[k].to(cfg.device, non_blocking=True)

        out = model(batch["disc"], batch["cont"], batch["length"])

        loss, head_losses = loss_computer(out, batch)
        total_loss += loss.item()
        for hk, hv in head_losses.items():
            head_accum[hk] = head_accum.get(hk, 0.0) + hv
        n += 1

        y_af = batch["y_action_family"]
        af_pred = out["logits_action_family"].argmax(dim=1)
        af_correct += (af_pred == y_af).sum().item()
        af_total += y_af.numel()

        # --- Anomaly components (4 active heads) ---
        la = out["logits_action_family"]
        if t_action_family != 1.0:
            la = la / t_action_family
        action_family_nll = F.cross_entropy(
            la, batch["y_action_family"].clamp(0, la.shape[-1] - 1), reduction="none"
        )

        y_cont = batch["y_cont"]
        spender_mask = y_cont[:, AUTHORIZATION_MASK_CONT_IDX] > 0.5
        dest_error = _semantic_head_error(
            out["pred_dest"], y_cont, HEAD_DEST_IDX, HEAD_DEST_BIN,
        )
        spender_error = _semantic_head_error(
            out["pred_spender"], y_cont, HEAD_SPENDER_IDX, HEAD_SPENDER_BIN,
            sample_mask=spender_mask,
        )
        tx_profile_error = _semantic_head_error(
            out["pred_tx_profile"], y_cont, HEAD_TX_PROFILE_IDX, HEAD_TX_PROFILE_BIN,
        )

        comp_lists["action_family_nll"].append(action_family_nll.cpu().numpy())
        comp_lists["dest_error"].append(dest_error.cpu().numpy())
        comp_lists["spender_error"].append(spender_error.cpu().numpy())
        comp_lists["tx_profile_error"].append(tx_profile_error.cpu().numpy())

    # --- Aggregate metrics ---
    avg_heads = {hk: hv / max(n, 1) for hk, hv in head_accum.items()}

    diag = {
        "af_acc1": af_correct / max(af_total, 1),
    }

    # --- Aggregate anomaly components (inverse-variance weighting) ---
    all_components = {k: np.concatenate(v) for k, v in comp_lists.items()}
    stds = {k: max(float(all_components[k].std()), 1e-8) for k in all_components}
    composite = np.mean(
        [all_components[k] / stds[k] for k in all_components], axis=0
    )

    return (
        total_loss / max(n, 1),
        avg_heads,
        diag,
        all_components,
        composite,
    )


# =========================
# Anomaly Score Components
# =========================

def _semantic_head_error(
    pred: torch.Tensor,
    y_cont: torch.Tensor,
    idx: List[int],
    bin_pos: List[int],
    sample_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-sample mean error for a semantic head, optionally zero-masked."""
    idx_t = torch.tensor(idx, dtype=torch.long, device=pred.device)
    bin_t = torch.tensor(bin_pos, dtype=torch.long, device=pred.device)
    target = y_cont[:, idx_t]  # (B, head_size)
    n_out = pred.shape[-1]

    is_cont = torch.ones(n_out, dtype=torch.bool, device=pred.device)
    if bin_t.numel() > 0:
        is_cont[bin_t] = False

    errors = torch.zeros(pred.shape[0], device=pred.device)
    n_terms = 0
    if is_cont.any():
        errors = errors + F.smooth_l1_loss(
            pred[:, is_cont], target[:, is_cont], reduction="none"
        ).mean(dim=-1)
        n_terms += 1
    if bin_t.numel() > 0:
        errors = errors + F.binary_cross_entropy_with_logits(
            pred[:, bin_t], target[:, bin_t], reduction="none"
        ).mean(dim=-1)
        n_terms += 1
    errors = errors / max(n_terms, 1)
    if sample_mask is not None:
        mask = sample_mask.to(dtype=torch.bool, device=pred.device)
        return torch.where(mask, errors, torch.zeros_like(errors))
    return errors


def compute_anomaly_components(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    temperature: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Compute per-sample anomaly score components from model outputs.

    Args:
        out: model output dict with logits and predictions
        batch: batch dict with ground-truth labels
        temperature: calibrated temperature for action_family logits

    Returns:
        Dict of (B,) tensors: action_family_nll, dest_error, spender_error,
        tx_profile_error.
    """
    logits_af = out["logits_action_family"]
    if temperature != 1.0:
        logits_af = logits_af / temperature
    action_family_nll = F.cross_entropy(
        logits_af,
        batch["y_action_family"].clamp(0, logits_af.shape[-1] - 1),
        reduction="none",
    )

    y_cont = batch["y_cont"]
    spender_mask = y_cont[:, AUTHORIZATION_MASK_CONT_IDX] > 0.5
    dest_error = _semantic_head_error(
        out["pred_dest"], y_cont, HEAD_DEST_IDX, HEAD_DEST_BIN,
    )
    spender_error = _semantic_head_error(
        out["pred_spender"], y_cont, HEAD_SPENDER_IDX, HEAD_SPENDER_BIN,
        sample_mask=spender_mask,
    )
    tx_profile_error = _semantic_head_error(
        out["pred_tx_profile"], y_cont, HEAD_TX_PROFILE_IDX, HEAD_TX_PROFILE_BIN,
    )

    return {
        "action_family_nll": action_family_nll,
        "dest_error": dest_error,
        "spender_error": spender_error,
        "tx_profile_error": tx_profile_error,
    }


# =========================
# Marginal (Population) Baseline
# =========================

def compute_marginal_stats(
    split_dir: str,
) -> Dict[str, np.ndarray]:
    """Compute population-marginal statistics from training-split eligible targets.

    This provides the "memoryless" baseline: predict every transaction using
    the unconditional class frequency (action_family) or population mean
    (regression), ignoring wallet history entirely.

    Args:
        split_dir: path to training split export (contains disc.npy, cont.npy, etc.)

    Returns:
        Dict with log-probability arrays for action_family and
        population rates for binary features.
    """
    disc = np.load(os.path.join(split_dir, "disc.npy"), mmap_mode="r")
    cont = np.load(os.path.join(split_dir, "cont.npy"), mmap_mode="r")
    eligible = np.load(os.path.join(split_dir, "eligible.npy"))
    offsets = np.load(os.path.join(split_dir, "offsets.npy"))

    target_indices = offsets[eligible[:, 0].astype(np.int64)] + eligible[:, 1].astype(np.int64)
    n_targets = len(target_indices)

    idx_af = DISC_COLS.index("action_family_id")

    n_classes = N_AF_SEMIBROAD_CLASSES + 1  # 0=pad, 1-6 semibroad
    af_counts = np.zeros(n_classes, dtype=np.int64)
    binary_sum = np.zeros(len(ALL_CONT_COLS) - N_STANDARDIZED, dtype=np.float64)

    chunk = 200_000
    for start in range(0, n_targets, chunk):
        end = min(start + chunk, n_targets)
        idx = target_indices[start:end]
        sort_order = np.argsort(idx)
        idx_sorted = idx[sort_order]

        d = np.array(disc[idx_sorted], dtype=np.int64)
        c = np.array(cont[idx_sorted], dtype=np.float32)

        af_counts += np.bincount(d[:, idx_af], minlength=n_classes)[:n_classes]

        binary_sum += c[:, N_STANDARDIZED:].sum(axis=0).astype(np.float64)

    eps = 1e-10
    af_lp = np.log(af_counts / af_counts.sum() + eps).astype(np.float32)

    binary_rates = (binary_sum / n_targets).astype(np.float32)

    print(f"Marginal stats from {n_targets:,} training targets:")
    print(f"  top-3 action families: {np.argsort(-af_counts)[:3]} "
          f"(rates: {af_counts[np.argsort(-af_counts)[:3]] / af_counts.sum()})")

    return {
        "af_log_probs": af_lp,
        "binary_rates": binary_rates,
        "n_targets": n_targets,
    }


def compute_marginal_baseline(
    loader: DataLoader,
    marginal_stats: Dict[str, np.ndarray],
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Score test data against population marginals (no model, no history).

    Uses the same 4-head inverse-variance composite as evaluate_and_score.

    Args:
        loader: test DataLoader (same one used for GRU evaluation)
        marginal_stats: output of compute_marginal_stats()

    Returns:
        (all_components, composite) in the same format as evaluate_and_score.
    """
    af_lp = marginal_stats["af_log_probs"]
    binary_rates = marginal_stats["binary_rates"]

    def _build_head_pred(head_idx, head_bin, batch_size):
        n_out = len(head_idx)
        pred = torch.zeros(batch_size, n_out)
        for j, col_idx in enumerate(head_idx):
            if j in head_bin:
                bin_offset = col_idx - N_STANDARDIZED
                rate = float(np.clip(binary_rates[bin_offset], 1e-6, 1 - 1e-6))
                pred[:, j] = np.log(rate / (1 - rate))
        return pred

    comp_lists: Dict[str, List[np.ndarray]] = {k: [] for k in [
        "action_family_nll", "dest_error", "spender_error",
        "tx_profile_error",
    ]}

    for batch in loader:
        B = batch["y_action_family"].shape[0]

        y_af = batch["y_action_family"].numpy()
        comp_lists["action_family_nll"].append(
            -af_lp[np.clip(y_af, 0, len(af_lp) - 1)]
        )

        y_cont = batch["y_cont"]
        spender_mask = y_cont[:, AUTHORIZATION_MASK_CONT_IDX] > 0.5
        for head_name, head_idx, head_bin, head_mask in [
            ("dest_error", HEAD_DEST_IDX, HEAD_DEST_BIN, None),
            ("spender_error", HEAD_SPENDER_IDX, HEAD_SPENDER_BIN, spender_mask),
            ("tx_profile_error", HEAD_TX_PROFILE_IDX, HEAD_TX_PROFILE_BIN, None),
        ]:
            fake_pred = _build_head_pred(head_idx, head_bin, B)
            error = _semantic_head_error(
                fake_pred, y_cont, head_idx, head_bin, sample_mask=head_mask
            )
            comp_lists[head_name].append(error.numpy())

    all_components = {k: np.concatenate(v) for k, v in comp_lists.items()}
    stds = {k: max(float(all_components[k].std()), 1e-8) for k in all_components}
    composite = np.mean(
        [all_components[k] / stds[k] for k in all_components], axis=0
    )

    return all_components, composite


# =========================
# Inference API
# =========================

@torch.no_grad()
def score_transaction(
    model: nn.Module,
    history_disc: np.ndarray,
    history_cont: np.ndarray,
    tx_disc: np.ndarray,
    tx_cont: np.ndarray,
    method_map: Dict[int, int],
    cont_mean: np.ndarray,
    cont_std: np.ndarray,
    cfg: Config,
    head_temperatures: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Score a single pending transaction against a wallet's history.

    Args:
        history_disc: (N, 5) int64 raw discrete features for last N txs
        history_cont: (N, N_CONT) float32 raw numeric features
        tx_disc: (5,) int64 raw discrete features for the pending tx
        tx_cont: (N_CONT,) float32 raw numeric features
        method_map: dict mapping raw method_bucket_id -> compact ID
        cont_mean: (N_CONT,) float32 train-split feature means
        cont_std: (N_CONT,) float32 train-split feature stds
        cfg: Config (used for device, seq_len, top_k_methods)
        head_temperatures: per-head temperatures from calibration

    Returns:
        Dict with: action_family_nll, dest_error, spender_error,
        tx_profile_error.
    """
    idx_method = DISC_COLS.index("method_bucket_id")
    oov_id = cfg.top_k_methods + 1

    # Remap raw method IDs to compact vocabulary
    disc = history_disc.copy()
    raw_methods = disc[:, idx_method].astype(np.int64)
    compact_methods = np.array(
        [method_map.get(int(m), oov_id) for m in raw_methods], dtype=np.int64
    )
    disc[:, idx_method] = compact_methods

    # Standardize continuous features
    cont = ((history_cont - cont_mean) / cont_std).astype(np.float32)

    # Left-pad context to fixed seq_len
    L = cfg.seq_len
    hist_len = min(len(disc), L)
    disc_ctx = np.zeros((L, len(DISC_COLS)), dtype=np.int64)
    cont_ctx = np.zeros((L, len(ALL_CONT_COLS)), dtype=np.float32)
    pad = L - hist_len
    disc_ctx[pad:] = disc[-hist_len:]
    cont_ctx[pad:] = cont[-hist_len:]

    y_action_family = int(tx_disc[DISC_COLS.index("action_family_id")])

    # Convert to tensors and run inference (batch size = 1)
    disc_t = torch.from_numpy(disc_ctx).unsqueeze(0).to(cfg.device)
    cont_t = torch.from_numpy(cont_ctx).unsqueeze(0).to(cfg.device)
    length_t = torch.tensor([hist_len], dtype=torch.long)

    model.eval()
    out = model(disc_t, cont_t, length_t)

    # Action family NLL with temperature
    t_af = 1.0
    if head_temperatures:
        t_af = head_temperatures.get("action_family", 1.0)
    af_logits = out["logits_action_family"][0]
    if t_af != 1.0:
        af_logits = af_logits / t_af
    y_af_clamped = min(y_action_family, af_logits.shape[-1] - 1)
    action_family_nll = -F.log_softmax(af_logits, dim=-1)[y_af_clamped].item()

    # Semantic head errors
    y_cont = ((tx_cont - cont_mean) / cont_std).astype(np.float32)
    y_cont_t = torch.from_numpy(y_cont).unsqueeze(0).to(cfg.device)

    auth_mask = y_cont_t[:, AUTHORIZATION_MASK_CONT_IDX] > 0.5
    dest_error = _semantic_head_error(
        out["pred_dest"], y_cont_t, HEAD_DEST_IDX, HEAD_DEST_BIN,
    ).item()
    spender_error = _semantic_head_error(
        out["pred_spender"], y_cont_t, HEAD_SPENDER_IDX, HEAD_SPENDER_BIN,
        sample_mask=auth_mask,
    ).item()
    tx_profile_error = _semantic_head_error(
        out["pred_tx_profile"], y_cont_t, HEAD_TX_PROFILE_IDX, HEAD_TX_PROFILE_BIN,
    ).item()

    return {
        "action_family_nll": action_family_nll,
        "dest_error": dest_error,
        "spender_error": spender_error,
        "tx_profile_error": tx_profile_error,
    }
