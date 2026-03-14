"""Training script using pre-exported numpy arrays. No DuckDB dependency.

Loads memory-mapped .npy arrays produced by materialize_export.py and trains
a multi-headed GRU model for anomaly scoring on Ethereum wallet transactions.
The model uses a transaction encoder MLP for per-step feature interactions,
followed by a GRU sequence encoder with 4 prediction heads:
  action_family (classification), dest, spender, tx_profile.

Usage:
    python train.py --export_dir ./export
    python train.py --export_dir /content/data --device cuda
    python train.py --export_dir ./export --resume-from ./checkpoints/ckpt_ep1_step5000.pt
"""

import argparse
import json
import logging
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset

from model import (
    ALL_CONT_COLS,
    DISC_COLS,
    Config,
    GRUBehaviorModel,
    LossComputer,
    N_AF_SEMIBROAD_CLASSES,
    set_seed,
)
from evaluate import evaluate_with_acc, calibrate_temperatures, evaluate_and_score

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


# =========================
# Dataset
# =========================

class ArrayGRUDataset(Dataset):
    """Dataset backed by memory-mapped numpy arrays. No SQL queries.

    Sampling strategy:
      1. Sample a random wallet (with per-wallet cap to reduce whale bias),
         then pick a random eligible target within that wallet
      2. Build a fixed-length context window of prior transactions + extract targets

    The dataset has a virtual length = steps_per_epoch * batch_size, since
    each sample is drawn randomly (not iterated sequentially).
    """

    def __init__(
        self,
        split_dir: str,
        cfg: Config,
        split: str,
        cont_mean: np.ndarray,
        cont_std: np.ndarray,
        n_method_classes: int,
    ):
        self.cfg = cfg
        self.split = split
        self.L = cfg.seq_len
        self.cont_mean = cont_mean
        self.cont_std = cont_std
        self.n_method_classes = n_method_classes

        # Memory-map large arrays to avoid loading entire dataset into RAM
        self.disc = np.load(os.path.join(split_dir, "disc.npy"), mmap_mode="r")
        self.cont = np.load(os.path.join(split_dir, "cont.npy"), mmap_mode="r")

        # Small index arrays loaded fully into RAM for fast random access
        self.offsets = np.load(os.path.join(split_dir, "offsets.npy"))
        self.eligible = np.load(os.path.join(split_dir, "eligible.npy"))
        self.elig_w_offsets = np.load(
            os.path.join(split_dir, "eligible_wallet_offsets.npy")
        )

        self.n_wallets = len(self.offsets) - 1
        self.n_eligible = len(self.eligible)

        # Virtual length drives DataLoader iteration count
        self.virtual_len = cfg.steps_per_epoch * cfg.batch_size

        log.info(
            f"Dataset split={split}: {self.n_wallets} wallets, "
            f"{self.n_eligible} eligible targets, "
            f"{len(self.disc)} total rows"
        )

    def __len__(self) -> int:
        return self.virtual_len

    def _sample_wallet(self) -> int:
        """Pick a random wallet uniformly."""
        return random.randrange(self.n_wallets)

    def _sample_target_from_wallet(self, wallet_idx: int) -> Tuple[int, int]:
        """Pick a random eligible target from a given wallet."""
        es = self.elig_w_offsets[wallet_idx]
        ee = self.elig_w_offsets[wallet_idx + 1]
        if ee <= es:
            idx = random.randrange(self.n_eligible)
            return int(self.eligible[idx, 0]), int(self.eligible[idx, 1])
        pick = random.randrange(es, ee)
        return int(self.eligible[pick, 0]), int(self.eligible[pick, 1])

    def _build_sample(
        self, wallet_idx: int, target_local_offset: int
    ) -> Dict[str, np.ndarray]:
        """Slice context window + target row from flat mmap arrays.

        Returns:
            Dict of numpy arrays ready for collation:
              disc (L, 5), cont (L, N_CONT), mask (L,), length (scalar),
              y_action_family (scalar), y_cont (N_CONT,)
        """
        wallet_start = self.offsets[wallet_idx]
        target_global = wallet_start + target_local_offset

        context_end = target_global
        context_start = max(wallet_start, context_end - self.L)
        hist_len = context_end - context_start

        ctx_disc = np.array(self.disc[context_start:context_end], dtype=np.int64)
        ctx_cont = np.array(self.cont[context_start:context_end], dtype=np.float32)
        tgt_disc = np.array(self.disc[target_global], dtype=np.int64)
        tgt_cont = np.array(self.cont[target_global], dtype=np.float32)

        pad_len = self.L - hist_len
        disc_ctx = np.zeros((self.L, len(DISC_COLS)), dtype=np.int64)
        cont_ctx = np.zeros((self.L, len(ALL_CONT_COLS)), dtype=np.float32)

        if hist_len > 0:
            disc_ctx[pad_len:] = ctx_disc
            ctx_cont_std = (ctx_cont - self.cont_mean) / self.cont_std
            cont_ctx[pad_len:] = ctx_cont_std

        mask = np.zeros((self.L,), dtype=np.float32)
        if hist_len > 0:
            mask[pad_len:] = 1.0

        y_action_family = int(tgt_disc[DISC_COLS.index("action_family_id")])
        assert y_action_family != 0, "y_action_family is 0 (padding class)"

        y_cont = ((tgt_cont - self.cont_mean) / self.cont_std).astype(np.float32)

        return {
            "disc": disc_ctx,
            "cont": cont_ctx,
            "mask": mask,
            "length": np.int64(hist_len),
            "y_action_family": np.int64(y_action_family),
            "y_cont": y_cont,
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Sample a random (context, target) pair, with retry on data errors."""
        last_err = None
        for attempt in range(200):
            try:
                wallet_idx = self._sample_wallet()
                wallet_idx, target_offset = self._sample_target_from_wallet(wallet_idx)

                sample = self._build_sample(wallet_idx, target_offset)
                return {k: torch.from_numpy(np.asarray(v)) for k, v in sample.items()}
            except Exception as e:
                last_err = e
                if (attempt + 1) % 10 == 0:
                    log.warning(
                        f"[{self.split}] {attempt + 1} consecutive sample failures: {e}"
                    )
                continue

        raise RuntimeError(
            f"Failed to sample valid item after 200 attempts in split={self.split}"
        ) from last_err


class SequentialEvalDataset(Dataset):
    """Deterministic dataset that iterates over ALL eligible targets in order.

    Unlike ArrayGRUDataset (random sampling, virtual length), this dataset
    has __len__ == number of eligible targets and maps each index to a
    specific (wallet, target) pair. Used for full-pass evaluation.
    """

    def __init__(
        self,
        split_dir: str,
        cfg: Config,
        split: str,
        cont_mean: np.ndarray,
        cont_std: np.ndarray,
        n_method_classes: int,
    ):
        self.cfg = cfg
        self.split = split
        self.L = cfg.seq_len
        self.cont_mean = cont_mean
        self.cont_std = cont_std
        self.n_method_classes = n_method_classes

        self.disc = np.load(os.path.join(split_dir, "disc.npy"), mmap_mode="r")
        self.cont = np.load(os.path.join(split_dir, "cont.npy"), mmap_mode="r")
        self.offsets = np.load(os.path.join(split_dir, "offsets.npy"))
        self.eligible = np.load(os.path.join(split_dir, "eligible.npy"))

        log.info(
            f"SequentialEvalDataset split={split}: "
            f"{len(self.eligible)} eligible targets, {len(self.disc)} total rows"
        )

    def __len__(self) -> int:
        return len(self.eligible)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        wallet_idx = int(self.eligible[idx, 0])
        target_local_offset = int(self.eligible[idx, 1])

        wallet_start = self.offsets[wallet_idx]
        target_global = wallet_start + target_local_offset

        context_end = target_global
        context_start = max(wallet_start, context_end - self.L)
        hist_len = context_end - context_start

        ctx_disc = np.array(self.disc[context_start:context_end], dtype=np.int64)
        ctx_cont = np.array(self.cont[context_start:context_end], dtype=np.float32)
        tgt_disc = np.array(self.disc[target_global], dtype=np.int64)
        tgt_cont = np.array(self.cont[target_global], dtype=np.float32)

        pad_len = self.L - hist_len
        disc_ctx = np.zeros((self.L, len(DISC_COLS)), dtype=np.int64)
        cont_ctx = np.zeros((self.L, len(ALL_CONT_COLS)), dtype=np.float32)

        if hist_len > 0:
            disc_ctx[pad_len:] = ctx_disc
            cont_ctx[pad_len:] = (ctx_cont - self.cont_mean) / self.cont_std

        y_action_family = int(tgt_disc[DISC_COLS.index("action_family_id")])
        y_cont = ((tgt_cont - self.cont_mean) / self.cont_std).astype(np.float32)

        sample = {
            "disc": disc_ctx,
            "cont": cont_ctx,
            "mask": np.zeros((self.L,), dtype=np.float32),
            "length": np.int64(hist_len),
            "y_action_family": np.int64(y_action_family),
            "y_cont": y_cont,
        }
        if hist_len > 0:
            sample["mask"][pad_len:] = 1.0

        return {k: torch.from_numpy(np.asarray(v)) for k, v in sample.items()}


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Stack individual samples into a batched dict of tensors."""
    out: Dict[str, torch.Tensor] = {}
    for k in batch[0].keys():
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out


def build_checkpoint_metadata(cfg: Config, n_method_classes: int) -> Dict[str, object]:
    """Return the lightweight metadata used for resume compatibility checks."""
    return {
        "top_k_methods": int(cfg.top_k_methods),
        "n_method_classes": int(n_method_classes),
        "n_af_classes": int(N_AF_SEMIBROAD_CLASSES),
        "n_cont_features": int(len(ALL_CONT_COLS)),
        "disc_cols": list(DISC_COLS),
        "cont_cols": list(ALL_CONT_COLS),
        "epochs": int(cfg.epochs),
        "steps_per_epoch": int(cfg.steps_per_epoch),
    }


def validate_checkpoint_compatibility(
    checkpoint: Dict[str, object],
    expected_metadata: Dict[str, object],
) -> None:
    """Fail fast when resuming from a checkpoint built for a different setup."""
    mismatches = []

    if "K" in checkpoint and int(checkpoint["K"]) != expected_metadata["top_k_methods"]:
        mismatches.append(
            f"K={checkpoint['K']} (expected {expected_metadata['top_k_methods']})"
        )
    if (
        "n_method_classes" in checkpoint
        and int(checkpoint["n_method_classes"]) != expected_metadata["n_method_classes"]
    ):
        mismatches.append(
            "n_method_classes="
            f"{checkpoint['n_method_classes']} (expected {expected_metadata['n_method_classes']})"
        )

    saved_meta = checkpoint.get("metadata", {})
    for key in (
        "n_af_classes",
        "n_cont_features",
        "disc_cols",
        "cont_cols",
        "epochs",
        "steps_per_epoch",
    ):
        if key in saved_meta and saved_meta[key] != expected_metadata[key]:
            mismatches.append(f"{key}={saved_meta[key]!r} (expected {expected_metadata[key]!r})")

    if mismatches:
        mismatch_text = "; ".join(mismatches)
        raise ValueError(
            "Checkpoint is incompatible with the current export/model configuration: "
            f"{mismatch_text}"
        )


def make_checkpoint_payload(
    cfg: Config,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: OneCycleLR,
    checkpoint_metadata: Dict[str, object],
    epoch: int,
    step: int,
    n_method_classes: int,
    best_val_loss: float,
    **extra: object,
) -> Dict[str, object]:
    """Build a consistent checkpoint payload for step and best-model saves."""
    payload: Dict[str, object] = {
        "epoch": int(epoch),
        "step": int(step),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_loss": float(best_val_loss),
        "K": int(cfg.top_k_methods),
        "n_method_classes": int(n_method_classes),
        "metadata": checkpoint_metadata,
    }
    payload.update(extra)
    return payload


def resume_training_state(
    resume_path: Optional[str],
    cfg: Config,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: OneCycleLR,
    checkpoint_metadata: Dict[str, object],
) -> Tuple[int, int, float]:
    """Restore training state from a saved checkpoint if requested."""
    if not resume_path:
        return 0, 0, float("inf")

    checkpoint = torch.load(resume_path, weights_only=False, map_location=cfg.device)
    validate_checkpoint_compatibility(checkpoint, checkpoint_metadata)

    if "optimizer_state_dict" not in checkpoint or "scheduler_state_dict" not in checkpoint:
        raise ValueError(
            f"Checkpoint {resume_path} is missing optimizer/scheduler state and cannot be resumed."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    saved_epoch = int(checkpoint.get("epoch", -1))
    saved_step = int(checkpoint.get("step", 0))
    if saved_step < 0 or saved_step > cfg.steps_per_epoch:
        raise ValueError(
            f"Checkpoint step={saved_step} is outside the configured range 0..{cfg.steps_per_epoch}."
        )

    if saved_step >= cfg.steps_per_epoch:
        start_epoch = saved_epoch + 1
        start_step = 0
    else:
        start_epoch = saved_epoch
        start_step = saved_step

    best_val_loss = float(
        checkpoint.get("best_val_loss", checkpoint.get("val_loss", float("inf")))
    )
    log.info(
        "Resuming from %s: saved_epoch=%d saved_step=%d -> start_epoch=%d start_step=%d",
        resume_path,
        saved_epoch + 1,
        saved_step,
        start_epoch + 1,
        start_step,
    )
    return start_epoch, start_step, best_val_loss


# =========================
# Training
# =========================

def main():
    parser = argparse.ArgumentParser(description="Train GRU behavior model")
    parser.add_argument("--export_dir", type=str, default="./export")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps_per_epoch", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--ckpt_dir", type=str, default=None)
    parser.add_argument("--w_action_family", type=float, default=None)
    parser.add_argument("--w_dest", type=float, default=None)
    parser.add_argument("--w_spender", type=float, default=None)
    parser.add_argument("--w_tx_profile", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--hidden_size", type=int, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    args = parser.parse_args()

    cfg = Config(export_dir=args.export_dir)
    if args.device:
        cfg.device = args.device
    if args.epochs:
        cfg.epochs = args.epochs
    if args.steps_per_epoch:
        cfg.steps_per_epoch = args.steps_per_epoch
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.ckpt_dir:
        cfg.ckpt_dir = args.ckpt_dir
    if args.w_action_family is not None:
        cfg.w_action_family = args.w_action_family
    if args.w_dest is not None:
        cfg.w_dest = args.w_dest
    if args.w_spender is not None:
        cfg.w_spender = args.w_spender
    if args.w_tx_profile is not None:
        cfg.w_tx_profile = args.w_tx_profile
    if args.dropout is not None:
        cfg.dropout = args.dropout
    if args.hidden_size is not None:
        cfg.hidden_size = args.hidden_size

    set_seed(cfg.seed)
    os.makedirs(cfg.ckpt_dir, exist_ok=True)

    # --- Load pre-computed statistics from export ---
    stats_dir = os.path.join(cfg.export_dir, "stats")
    cont_mean = np.load(os.path.join(stats_dir, "cont_mean.npy"))
    cont_std = np.load(os.path.join(stats_dir, "cont_std.npy"))

    with open(os.path.join(stats_dir, "cat_maxima.json")) as f:
        cat_maxima = json.load(f)

    K = cfg.top_k_methods
    n_method_classes = K + 2
    checkpoint_metadata = build_checkpoint_metadata(cfg, n_method_classes)

    log.info("Config: device=%s, epochs=%d, steps_per_epoch=%d, batch_size=%d",
             cfg.device, cfg.epochs, cfg.steps_per_epoch, cfg.batch_size)
    log.info("cat_maxima: %s", cat_maxima)
    log.info("Loss weights: af=%.1f dest=%.1f spender=%.1f txprof=%.1f",
             cfg.w_action_family, cfg.w_dest, cfg.w_spender, cfg.w_tx_profile)

    # --- Build datasets and loaders ---
    train_ds = ArrayGRUDataset(
        os.path.join(cfg.export_dir, "train"), cfg, "train",
        cont_mean, cont_std, n_method_classes,
    )
    val_ds = ArrayGRUDataset(
        os.path.join(cfg.export_dir, "val"), cfg, "val",
        cont_mean, cont_std, n_method_classes,
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device == "cuda"),
        collate_fn=collate_fn, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device == "cuda"),
        collate_fn=collate_fn, drop_last=True,
    )

    # --- Model, optimizer, scheduler ---
    model = GRUBehaviorModel(
        cfg, n_cont=len(ALL_CONT_COLS), n_method_classes=n_method_classes,
        cat_maxima=cat_maxima,
    ).to(cfg.device)

    n_params = sum(p.numel() for p in model.parameters())
    log.info("Model params: %s", f"{n_params:,}")

    loss_computer = LossComputer(cfg, model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    total_steps = cfg.epochs * cfg.steps_per_epoch
    scheduler = OneCycleLR(
        optimizer, max_lr=cfg.max_lr, total_steps=total_steps,
        pct_start=0.15, anneal_strategy="cos",
        div_factor=25.0, final_div_factor=1e4,
    )

    start_epoch, resume_step, best_val_loss = resume_training_state(
        args.resume_from,
        cfg,
        model,
        optimizer,
        scheduler,
        checkpoint_metadata,
    )
    if start_epoch >= cfg.epochs:
        log.warning(
            "Resume checkpoint is already at or beyond the configured epoch budget "
            "(start_epoch=%d, epochs=%d). Skipping training loop.",
            start_epoch + 1,
            cfg.epochs,
        )

    # --- Training loop ---
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        log.info("=== Epoch %d/%d ===", epoch + 1, cfg.epochs)
        epoch_resume_step = resume_step if epoch == start_epoch else 0
        if epoch_resume_step > 0:
            log.info(
                "Skipping the first %d already-completed steps in epoch %d",
                epoch_resume_step,
                epoch + 1,
            )

        running_loss = 0.0
        running_heads: Dict[str, float] = {}
        af_correct = 0
        af_total = 0
        log_interval = 200

        for step, batch in enumerate(train_loader):
            if step >= cfg.steps_per_epoch:
                break
            if step < epoch_resume_step:
                continue

            for k in batch:
                batch[k] = batch[k].to(cfg.device, non_blocking=True)

            out = model(batch["disc"], batch["cont"], batch["length"])
            loss, head_losses = loss_computer(out, batch)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            for hk, hv in head_losses.items():
                running_heads[hk] = running_heads.get(hk, 0.0) + hv

            with torch.no_grad():
                y_af = batch["y_action_family"]
                af_pred = out["logits_action_family"].argmax(dim=1)
                af_correct += (af_pred == y_af).sum().item()
                af_total += y_af.numel()

            if (step + 1) % log_interval == 0:
                avg_loss = running_loss / log_interval
                avg_heads = {hk: hv / log_interval for hk, hv in running_heads.items()}
                cur_lr = scheduler.get_last_lr()[0]
                head_str = " | ".join(f"{hk}={hv:.3f}" for hk, hv in avg_heads.items())
                af_acc = af_correct / max(af_total, 1)
                log.info(
                    "step %5d/%d loss=%.4f af_acc=%.4f lr=%.2e | %s",
                    step + 1, cfg.steps_per_epoch, avg_loss, af_acc,
                    cur_lr, head_str,
                )
                running_loss = 0.0
                running_heads = {}
                af_correct = 0
                af_total = 0

            if (step + 1) % cfg.ckpt_every == 0:
                ckpt_path = os.path.join(
                    cfg.ckpt_dir, f"ckpt_ep{epoch+1}_step{step+1}.pt"
                )
                torch.save(
                    make_checkpoint_payload(
                        cfg,
                        model,
                        optimizer,
                        scheduler,
                        checkpoint_metadata,
                        epoch=epoch,
                        step=step + 1,
                        n_method_classes=n_method_classes,
                        best_val_loss=best_val_loss,
                        loss=loss.item(),
                    ),
                    ckpt_path,
                )
                log.info("Checkpoint saved: %s", ckpt_path)

        resume_step = 0

        # --- End-of-epoch validation ---
        val_loss, val_heads, val_diag = evaluate_with_acc(
            model, val_loader, cfg, loss_computer, max_batches=2000,
        )
        val_head_str = " | ".join(f"{hk}={hv:.3f}" for hk, hv in val_heads.items())
        log.info(
            "VAL loss=%.4f af_acc=%.4f | %s",
            val_loss, val_diag.get('af_acc1', 0.0), val_head_str,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(cfg.ckpt_dir, "best_model.pt")
            torch.save(
                make_checkpoint_payload(
                    cfg,
                    model,
                    optimizer,
                    scheduler,
                    checkpoint_metadata,
                    epoch=epoch,
                    step=cfg.steps_per_epoch,
                    n_method_classes=n_method_classes,
                    best_val_loss=best_val_loss,
                    val_loss=val_loss,
                    val_af_acc=val_diag.get("af_acc1", 0.0),
                ),
                best_path,
            )
            log.info("Best model saved (val_loss=%.4f)", val_loss)

    # --- Reload best checkpoint for evaluation ---
    best_path = os.path.join(cfg.ckpt_dir, "best_model.pt")
    if os.path.exists(best_path):
        best_ckpt = torch.load(best_path, weights_only=False, map_location=cfg.device)
        model.load_state_dict(best_ckpt["model_state_dict"])
        log.info(
            "Loaded best checkpoint (epoch %d, val_loss=%.4f) for evaluation",
            best_ckpt["epoch"] + 1, best_ckpt["val_loss"],
        )
    else:
        log.warning("No best checkpoint found — evaluating final-epoch model")

    # --- Post-training temperature calibration ---
    log.info("=== Action-Family Temperature Calibration ===")
    head_temps = calibrate_temperatures(model, val_loader, cfg, max_batches=200)
    log.info("Head temperatures: %s", head_temps)

    with open(os.path.join(cfg.ckpt_dir, "head_temperatures.json"), "w") as f:
        json.dump({"head_temperatures": head_temps}, f)

    best_path = os.path.join(cfg.ckpt_dir, "best_model.pt")
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, weights_only=False)
        ckpt["head_temperatures"] = head_temps
        torch.save(ckpt, best_path)

    # --- Final test evaluation (full deterministic, single pass) ---
    test_ds = SequentialEvalDataset(
        os.path.join(cfg.export_dir, "test"), cfg, "test",
        cont_mean, cont_std, n_method_classes,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device == "cuda"),
        collate_fn=collate_fn, drop_last=False,
    )

    log.info("=== Full test evaluation: %d targets ===", len(test_ds))
    test_loss, test_heads, test_diag, all_components, composite = evaluate_and_score(
        model, test_loader, cfg, loss_computer,
        head_temperatures=head_temps,
    )
    test_head_str = " | ".join(f"{hk}={hv:.3f}" for hk, hv in test_heads.items())
    log.info(
        "=== TEST === loss=%.4f af_acc=%.4f | %s",
        test_loss, test_diag.get('af_acc1', 0.0), test_head_str,
    )
    log.info(
        "  Composite: mean=%.4f  p50=%.4f  p95=%.4f  p99=%.4f",
        composite.mean(), np.median(composite),
        np.percentile(composite, 95), np.percentile(composite, 99),
    )
    log.info("  Head temperatures: %s", head_temps)


if __name__ == "__main__":
    main()
