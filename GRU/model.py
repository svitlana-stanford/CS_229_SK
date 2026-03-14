"""Shared model definitions for the GRU behavior model.

This module is the canonical source of truth for GRU feature layout, action-
family taxonomy size, model configuration, and multi-head loss structure.
The current model predicts 4 targets:
  - action_family (classification over 6 semibroad classes)
  - dest (destination familiarity: 6 features)
  - spender (approval behavior: 7 features, masked to auth rows)
  - tx_profile (cadence/value/gas: 14 features)

Anomaly scoring uses inverse-variance weighting across these 4 heads.
"""

import platform
import random
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================
# Feature Constants
# =========================

# Discrete features: embedded categoricals with padding-safe +1 shift applied in SQL.
# Class 0 is reserved for padding in all embeddings.
DISC_COLS = [
    "method_bucket_id",       # compact method ID (1..K for top-K, K+1 = OOV)
    "transaction_type",       # EIP-2718 type, +1 shifted in SQL (1-3)
    "hour_of_day",            # +1 shifted in SQL (1-24)
    "day_of_week",            # 1-7 from EXTRACT(DAYOFWEEK), no shift needed
    "action_family_id",       # semibroad action family, +1 shifted in SQL (1-6)
]

# Standardized continuous features: normalized per-column using train-split mean/std.
STD_COLS = [
    "log_input_len",
    "log_value_eth",
    "log_gas_total",
    "priority_fee_ratio_to_max",
    "log_seconds_since_last_tx",
    "nonce_velocity",
    "nonce_gap",
    "gas_price_wallet_zscore_last20",
    "to_seen_count_log",
    "to_recency_log",
    "spender_seen_count_log",
    "spender_recency_log",
    "allowance_log_approx",
    "method_usage_count_log",
    "log_sender_tx_count",           # wallet maturity (context only, not predicted)
    "log_sender_unique_dests",       # graph out-degree: LN(1 + unique destinations so far)
    "new_dest_rate_last_10",         # fraction of prior 10 tx to new destinations
    "dest_concentration",            # share of current dest in sender's tx history
]

# Binary features: semantic 0/1, skip standardization (mean=0, std=1).
BINARY_COLS = [
    "to_seen_before",
    "to_is_top_dest_for_wallet",
    "is_authorization_intent",
    "is_approval_intent",
    "is_nft_approval_intent",
    "spender_seen_before",
    "is_unlimited_approval",
    "has_calldata",
    "recipient_is_contract",
    "is_zero_value",
    "is_method_new_for_wallet",
]

# All numeric columns in the cont.npy array (standardized first, then binary)
ALL_CONT_COLS = STD_COLS + BINARY_COLS
N_STANDARDIZED = len(STD_COLS)
N_BINARY = len(BINARY_COLS)
N_NUMERIC_FEATURES = len(ALL_CONT_COLS)
N_DISCRETE_FEATURES = len(DISC_COLS)
AUTHORIZATION_MASK_CONT_IDX = ALL_CONT_COLS.index("is_authorization_intent")

ALL_FEATURE_COLS = DISC_COLS + ALL_CONT_COLS

# Semibroad action-family target taxonomy.
# SQL now emits action_family_id directly on this 6-class scale, already +1 shifted
# for padding-safe embedding/training:
#
#   1 = unknown_opaque
#   2 = value_transfer
#   3 = authorization
#   4 = swap_trade
#   5 = nft
#   6 = meta_execution
#
# Keep AF_TARGET_REMAP as a legacy no-op constant so older notebook imports do not
# break; training/evaluation no longer rely on a runtime remap step.
AF_TARGET_REMAP = {}
AF_SEMIBROAD_NAMES = {
    0: "unknown_opaque",
    1: "value_transfer",
    2: "authorization",
    3: "swap_trade",
    4: "nft",
    5: "meta_execution",
}
N_AF_SEMIBROAD_CLASSES = 6  # class IDs 1-6, 0 reserved for padding

# =========================
# Semantic Head Index Groups
# =========================
# Column indices within ALL_CONT_COLS for each semantic prediction head.
# Binary positions within each head's output (for mixed BCE + SmoothL1 loss).

HEAD_DEST_IDX = [
    ALL_CONT_COLS.index("to_seen_count_log"),        # std
    ALL_CONT_COLS.index("to_recency_log"),            # std
    ALL_CONT_COLS.index("new_dest_rate_last_10"),     # std (graph: fan-out rate)
    ALL_CONT_COLS.index("dest_concentration"),         # std (graph: destination share)
    ALL_CONT_COLS.index("to_seen_before"),             # bin
    ALL_CONT_COLS.index("to_is_top_dest_for_wallet"),  # bin
]
HEAD_DEST_BIN = [4, 5]  # positions within head output that are binary

HEAD_SPENDER_IDX = [
    ALL_CONT_COLS.index("spender_seen_count_log"),  # std
    ALL_CONT_COLS.index("spender_recency_log"),     # std
    ALL_CONT_COLS.index("allowance_log_approx"),    # std
    ALL_CONT_COLS.index("is_approval_intent"),      # bin
    ALL_CONT_COLS.index("is_nft_approval_intent"),  # bin
    ALL_CONT_COLS.index("spender_seen_before"),     # bin
    ALL_CONT_COLS.index("is_unlimited_approval"),   # bin
]
HEAD_SPENDER_BIN = [3, 4, 5, 6]

HEAD_TX_PROFILE_IDX = [
    ALL_CONT_COLS.index("log_input_len"),                # std
    ALL_CONT_COLS.index("log_value_eth"),                # std
    ALL_CONT_COLS.index("log_gas_total"),                # std
    ALL_CONT_COLS.index("priority_fee_ratio_to_max"),    # std
    ALL_CONT_COLS.index("log_seconds_since_last_tx"),    # std
    ALL_CONT_COLS.index("nonce_velocity"),               # std
    ALL_CONT_COLS.index("nonce_gap"),                    # std
    ALL_CONT_COLS.index("gas_price_wallet_zscore_last20"),  # std
    ALL_CONT_COLS.index("method_usage_count_log"),       # std
    ALL_CONT_COLS.index("log_sender_unique_dests"),      # std (graph: out-degree)
    ALL_CONT_COLS.index("has_calldata"),                 # bin
    ALL_CONT_COLS.index("recipient_is_contract"),        # bin
    ALL_CONT_COLS.index("is_zero_value"),                # bin
    ALL_CONT_COLS.index("is_method_new_for_wallet"),     # bin
]
HEAD_TX_PROFILE_BIN = [10, 11, 12, 13]

# Target column names (used in dataset to extract labels from disc/cont arrays)
TARGET_CONT = ALL_CONT_COLS


def _default_device() -> str:
    """Select best available device: CUDA > MPS (Apple Silicon) > CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if platform.system() == "Darwin" and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# =========================
# Config
# =========================

@dataclass
class Config:
    """Central configuration for data loading, model architecture, and training."""

    # Data paths
    export_dir: str = "./export"

    # Sequence sampling
    min_history: int = 2        # minimum prior txs required to be an eligible target
    seq_len: int = 64           # context window length (pad if shorter)
    batch_size: int = 256
    num_workers: int = 0        # 0 = main-process loading (safe for mmap arrays)

    device: str = field(default_factory=_default_device)
    seed: int = 1337

    # Training schedule
    epochs: int = 6
    steps_per_epoch: int = 15000
    lr: float = 1e-3            # base learning rate (used for AdamW)
    max_lr: float = 1e-3        # peak LR for OneCycleLR
    weight_decay: float = 1e-3

    split_map: Dict[str, int] = field(
        default_factory=lambda: {"train": 0, "val": 1, "test": 2}
    )

    # Method vocabulary: top-K most frequent + 1 OOV bucket (class 0 = padding)
    top_k_methods: int = 2000

    # Embedding dimensions
    emb_dim_method: int = 32
    emb_dim_txtype: int = 8
    emb_dim_dow: int = 4
    emb_dim_hod: int = 8
    emb_dim_action_family: int = 8

    # GRU architecture
    hidden_size: int = 384
    num_layers: int = 2
    dropout: float = 0.2

    # Multi-task loss weights
    w_dest: float = 0.5          # destination familiarity head
    w_spender: float = 0.5       # spender / approval head
    w_tx_profile: float = 0.3    # cadence / value / gas head
    w_action_family: float = 1.0  # semantic intent — primary signal

    # Checkpointing
    ckpt_dir: str = "./checkpoints"
    ckpt_every: int = 5000      # save checkpoint every N training steps

    # Tail-targeted sampling: disabled (no method head to boost)
    tail_prob: float = 0.0


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# Attention
# =========================

class SequenceAttention(nn.Module):
    """Additive (Bahdanau) attention over GRU hidden states.

    Computes attention weights from the final hidden state (query)
    attending to all timestep outputs (keys/values). Padding positions
    are masked to -inf before softmax.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.W_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(
        self,
        gru_output: torch.Tensor,
        h_last: torch.Tensor,
        lengths: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
        """
        Args:
            gru_output: (B, L, H) all timestep hidden states
            h_last: (B, H) final hidden state from top GRU layer
            lengths: (B,) actual sequence lengths (on same device as gru_output)
            seq_len: int, padded sequence length L

        Returns:
            context: (B, H) attention-weighted summary of gru_output
        """
        query = self.W_q(h_last).unsqueeze(1)       # (B, 1, H)
        keys = self.W_k(gru_output)                  # (B, L, H)
        scores = self.v(torch.tanh(query + keys))    # (B, L, 1)
        scores = scores.squeeze(-1)                   # (B, L)

        # Mask padding positions to -inf before softmax
        mask = torch.arange(seq_len, device=scores.device).unsqueeze(0) >= lengths.unsqueeze(1)
        scores = scores.masked_fill(mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)      # (B, L)

        # Weighted sum of GRU outputs
        context = torch.bmm(attn_weights.unsqueeze(1), gru_output)  # (B, 1, H)
        return context.squeeze(1)                      # (B, H)


# =========================
# Model
# =========================

class GRUBehaviorModel(nn.Module):
    """Multi-headed GRU model for Ethereum transaction behavior prediction.

    Architecture:
        Input: 5 discrete features → per-type embeddings,
               29 numeric features (18 standardized + 11 binary) → raw
        Transaction encoder: small MLP for per-transaction feature interactions
        Sequence model: multi-layer GRU over packed sequences (variable-length wallet history)
        Attention: additive attention over all GRU hidden states, queried by final state
        Output: attention context + final hidden (residual) → LayerNorm → 4 prediction heads:
            - action_family_id  (classification, 6 semibroad categories — primary)
            - dest             (destination familiarity: 6 features, mixed BCE+SmoothL1)
            - spender          (spender/approval: 7 features, mixed BCE+SmoothL1, masked to auth rows)
            - tx_profile       (cadence/value/gas/method familiarity: 14 features, mixed BCE+SmoothL1)
    """

    def __init__(
        self,
        cfg: Config,
        n_cont: int,
        n_method_classes: int,
        cat_maxima: Dict[str, int],
    ):
        super().__init__()
        self.cfg = cfg

        # --- Embedding layers (padding_idx=0 for all) ---
        self.emb_method = nn.Embedding(
            n_method_classes, cfg.emb_dim_method, padding_idx=0
        )
        self.emb_txtype = nn.Embedding(
            cat_maxima["max_txtype"] + 1, cfg.emb_dim_txtype, padding_idx=0
        )
        self.emb_hod = nn.Embedding(
            cat_maxima["max_hod"] + 1, cfg.emb_dim_hod, padding_idx=0
        )
        self.emb_dow = nn.Embedding(
            cat_maxima["max_dow"] + 1, cfg.emb_dim_dow, padding_idx=0
        )
        self.emb_action_family = nn.Embedding(
            cat_maxima["max_action_family"] + 1, cfg.emb_dim_action_family, padding_idx=0
        )

        # Cache column indices for slicing discrete input tensor
        self.idx_method = DISC_COLS.index("method_bucket_id")
        self.idx_txtype = DISC_COLS.index("transaction_type")
        self.idx_hod = DISC_COLS.index("hour_of_day")
        self.idx_dow = DISC_COLS.index("day_of_week")
        self.idx_action_family = DISC_COLS.index("action_family_id")

        # Total input dim = sum of all embedding dims + numeric features (cont + binary)
        input_dim = (
            cfg.emb_dim_method
            + cfg.emb_dim_txtype
            + cfg.emb_dim_hod
            + cfg.emb_dim_dow
            + cfg.emb_dim_action_family
            + n_cont
        )

        # --- Transaction encoder: per-step feature interactions before GRU ---
        self.tx_encoder = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(input_dim, input_dim),
        )

        # --- Sequence encoder ---
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
        )

        # --- Attention over GRU hidden states ---
        self.attention = SequenceAttention(cfg.hidden_size)

        self.dropout = nn.Dropout(cfg.dropout)
        self.layer_norm = nn.LayerNorm(cfg.hidden_size)

        # --- Prediction heads ---
        self.head_action_family = nn.Linear(cfg.hidden_size, N_AF_SEMIBROAD_CLASSES + 1)  # 0=pad, 1-6 semibroad

        # Semantic continuous heads
        self.head_dest = nn.Linear(cfg.hidden_size, len(HEAD_DEST_IDX))
        self.head_spender = nn.Linear(cfg.hidden_size, len(HEAD_SPENDER_IDX))
        self.head_tx_profile = nn.Linear(cfg.hidden_size, len(HEAD_TX_PROFILE_IDX))

        # Register index tensors as buffers (auto-move to device with model)
        self.register_buffer("_dest_idx", torch.tensor(HEAD_DEST_IDX, dtype=torch.long))
        self.register_buffer("_spender_idx", torch.tensor(HEAD_SPENDER_IDX, dtype=torch.long))
        self.register_buffer("_tx_profile_idx", torch.tensor(HEAD_TX_PROFILE_IDX, dtype=torch.long))
        self.register_buffer("_dest_bin", torch.tensor(HEAD_DEST_BIN, dtype=torch.long))
        self.register_buffer("_spender_bin", torch.tensor(HEAD_SPENDER_BIN, dtype=torch.long))
        self.register_buffer("_tx_profile_bin", torch.tensor(HEAD_TX_PROFILE_BIN, dtype=torch.long))
        self.register_buffer(
            "_authorization_mask_idx",
            torch.tensor(AUTHORIZATION_MASK_CONT_IDX, dtype=torch.long),
        )

    def forward(
        self,
        disc: torch.Tensor,
        cont: torch.Tensor,
        length: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass: embeddings → tx_encoder → GRU → prediction heads.

        Args:
            disc: (B, L, 5) int64 discrete feature indices
            cont: (B, L, 29) float32 numeric features (18 standardized + 11 binary)
            length: (B,) int64 actual sequence lengths (before padding)

        Returns:
            Dict with keys: logits_action_family,
            pred_dest, pred_spender, pred_tx_profile
        """
        # Clamp indices to valid embedding range (defensive against data issues)
        method = disc[:, :, self.idx_method].clamp(
            0, self.emb_method.num_embeddings - 1
        )
        txtype = disc[:, :, self.idx_txtype].clamp(
            0, self.emb_txtype.num_embeddings - 1
        )
        hod = disc[:, :, self.idx_hod].clamp(0, self.emb_hod.num_embeddings - 1)
        dow = disc[:, :, self.idx_dow].clamp(0, self.emb_dow.num_embeddings - 1)
        action_family = disc[:, :, self.idx_action_family].clamp(
            0, self.emb_action_family.num_embeddings - 1
        )

        # Look up embeddings
        e_method = self.emb_method(method)
        e_txtype = self.emb_txtype(txtype)
        e_hod = self.emb_hod(hod)
        e_dow = self.emb_dow(dow)
        e_action_family = self.emb_action_family(action_family)

        # Concatenate all embeddings + numeric features (continuous + binary)
        x = torch.cat(
            [e_method, e_txtype, e_hod, e_dow, e_action_family, cont],
            dim=-1,
        )

        # Per-transaction feature interactions (learns e.g. approval × spender_seen)
        x = self.tx_encoder(x)

        # Pack sequences to avoid computing over padding tokens
        length_clamped = torch.clamp(length, min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths=length_clamped, batch_first=True, enforce_sorted=False
        )
        gru_out_packed, h_n = self.gru(packed)

        # Unpack to get all hidden states for attention
        gru_output, _ = nn.utils.rnn.pad_packed_sequence(
            gru_out_packed, batch_first=True, total_length=disc.shape[1],
        )  # (B, L, H)

        # Attention over sequence: query=final hidden, keys/values=all hidden states
        h_final = h_n[-1]  # (B, H)
        context = self.attention(
            gru_output, h_final, length.to(gru_output.device), disc.shape[1],
        )

        # Residual connection: attention context + final hidden state
        h_last = self.layer_norm(self.dropout(context + h_final))

        return {
            "logits_action_family": self.head_action_family(h_last),
            "pred_dest": self.head_dest(h_last),
            "pred_spender": self.head_spender(h_last),
            "pred_tx_profile": self.head_tx_profile(h_last),
        }


# =========================
# Loss
# =========================

class LossComputer:
    """Multi-task loss: action_family classification + 3 semantic regression heads.

    Semantic heads (dest, spender, tx_profile) use mixed loss:
      - BCE with logits for binary features (0/1 targets)
      - SmoothL1 for standardized continuous features
    """

    def __init__(self, cfg: Config, model: nn.Module):
        self.cfg = cfg
        self.ce = nn.CrossEntropyLoss()
        self._model = model

    @staticmethod
    def _semantic_head_loss(
        pred: torch.Tensor,
        y_cont: torch.Tensor,
        idx: torch.Tensor,
        bin_pos: torch.Tensor,
        sample_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Mixed loss for a semantic head with optional per-sample masking."""
        target = y_cont[:, idx]  # (B, head_size)
        n_out = pred.shape[-1]
        is_cont = torch.ones(n_out, dtype=torch.bool, device=pred.device)
        is_cont[bin_pos] = False

        per_sample = torch.zeros(pred.shape[0], device=pred.device)
        n_terms = 0
        if is_cont.any():
            per_sample = per_sample + F.smooth_l1_loss(
                pred[:, is_cont], target[:, is_cont], reduction="none"
            ).mean(dim=-1)
            n_terms += 1
        if bin_pos.numel() > 0:
            per_sample = per_sample + F.binary_cross_entropy_with_logits(
                pred[:, bin_pos], target[:, bin_pos], reduction="none"
            ).mean(dim=-1)
            n_terms += 1
        per_sample = per_sample / max(n_terms, 1)

        if sample_mask is not None:
            mask = sample_mask.to(dtype=torch.bool, device=pred.device)
            if mask.any():
                return per_sample[mask].mean()
            return pred.sum() * 0.0
        return per_sample.mean()

    def __call__(
        self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        cfg = self.cfg

        # --- Action family classification ---
        loss_action_family = self.ce(
            out["logits_action_family"],
            batch["y_action_family"].clamp(0, out["logits_action_family"].shape[-1] - 1),
        )

        # --- Semantic continuous heads (mixed BCE + SmoothL1) ---
        m = self._model
        y_cont = batch["y_cont"]
        spender_mask = y_cont[:, m._authorization_mask_idx] > 0.5

        loss_dest = self._semantic_head_loss(
            out["pred_dest"], y_cont, m._dest_idx, m._dest_bin,
        )
        loss_spender = self._semantic_head_loss(
            out["pred_spender"], y_cont, m._spender_idx, m._spender_bin,
            sample_mask=spender_mask,
        )
        loss_tx_profile = self._semantic_head_loss(
            out["pred_tx_profile"], y_cont, m._tx_profile_idx, m._tx_profile_bin,
        )

        # Weighted combination
        w_action_family = cfg.w_action_family * loss_action_family
        w_dest = cfg.w_dest * loss_dest
        w_spender = cfg.w_spender * loss_spender
        w_tx_profile = cfg.w_tx_profile * loss_tx_profile

        total = w_action_family + w_dest + w_spender + w_tx_profile

        head_losses = {
            "action_family": w_action_family.item(),
            "dest": w_dest.item(),
            "spender": w_spender.item(),
            "tx_profile": w_tx_profile.item(),
        }

        return total, head_losses
