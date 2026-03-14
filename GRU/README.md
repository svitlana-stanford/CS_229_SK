# GRU Ethereum Transaction Behavior Prediction

Predicts next-transaction behavior for Ethereum wallets using a multi-headed GRU model trained on January 2024 transaction data. Anomaly scores are derived from per-head surprisal. The model functions as a self-supervised behavioral novelty detector, capturing destination novelty, method unfamiliarity, and sequence unpredictability — signals orthogonal to the supervised XGBoost detector trained on heuristic burst/drain labels.

## Model Architecture

### Input representation (89 dimensions per transaction)

| Component | Features | Embedding dim | Total dims |
|-----------|----------|---------------|------------|
| method_bucket_id | 2002 classes (top-2000 + pad + OOV) | 32 | 32 |
| transaction_type | 3 EIP-2718 types | 8 | 8 |
| hour_of_day | 24 hours | 8 | 8 |
| day_of_week | 7 days | 4 | 4 |
| action_family_id | 6 semibroad action families | 8 | 8 |
| **Discrete total** | | | **60** |
| Standardized continuous | 18 features | -- | 18 |
| Binary | 11 features | -- | 11 |
| **Numeric total** | | | **29** |
| **Grand total** | | | **89** |

### Encoder and sequence model

- **Transaction encoder**: MLP (Linear -> GELU -> Dropout -> Linear, same dim) applied per step for feature interactions before the GRU
- **Sequence model**: 2-layer GRU, hidden_size=384, dropout=0.2
- **Attention**: Bahdanau (additive) attention over GRU hidden states with residual connection; query = last hidden state, keys = all hidden states, context vector added back to last hidden state
- **Output projection**: attended hidden state -> LayerNorm -> 4 prediction heads

### Prediction heads

| # | Head | Type | Classes / Features | Weight | Description |
|---|------|------|--------------------|--------|-------------|
| 1 | action_family_id | Classification (CE) | 6 | 1.0 | Primary semantic signal |
| 2 | dest | Mixed BCE + SmoothL1 | 6 | 0.5 | Destination familiarity (to_seen_count_log, to_recency_log, new_dest_rate_last_10, dest_concentration, to_seen_before, to_is_top_dest_for_wallet) |
| 3 | spender | Mixed BCE + SmoothL1 | 7 | 0.5 | Approval behavior (spender_seen_count_log, spender_recency_log, allowance_log_approx, is_approval_intent, is_nft_approval_intent, spender_seen_before, is_unlimited_approval); masked to authorization rows |
| 4 | tx_profile | Mixed BCE + SmoothL1 | 14 | 0.3 | Cadence/value/gas/method familiarity (log_input_len, log_value_eth, log_gas_total, priority_fee_ratio_to_max, log_seconds_since_last_tx, nonce_velocity, nonce_gap, gas_price_wallet_zscore_last20, method_usage_count_log, log_sender_unique_dests, has_calldata, recipient_is_contract, is_zero_value, is_method_new_for_wallet) |

**Context-only features:** `log_sender_tx_count` (wallet maturity) is included as a model input but excluded from all prediction heads — as a monotonic counter, predicting it yields no anomaly signal. It serves as contextual conditioning that modulates predictions on other heads.

### Anomaly scoring

Weighted composite of per-head surprisal using inverse-variance scaling:

```
score = mean(
    action_family_nll / std(action_family_nll),
    dest_error / std(dest_error),
    spender_error / std(spender_error),
    tx_profile_error / std(tx_profile_error)
)
```

Optional post-hoc calibration layers are implemented outside the core model:
- activity-band normalization
- per-wallet EW calibration
- cadence subscore
- wallet-level aggregation

### Detector complementarity

The GRU captures behavioral novelty (unfamiliar destinations, approval behavior, sequence unpredictability) while XGBoost captures structural patterns (burst rate, drain velocity). Rank-fusion and complementary analysis live in the evaluation notebooks and scripted evaluation pipeline.

## Pipeline

The GRU pipeline has four main stages:

### 1. Materialize & Export

Reads GRU-ready Parquet files (produced by the upstream SQL pipeline), builds a DuckDB database, computes stats, and exports per-split numpy arrays.

```bash
python materialize_export.py --parquet_dir ./parquet_all --export_dir ./export
```

Key flags:
- `--parquet_dir` — directory containing input Parquet files (default: `./parquet_all`)
- `--export_dir` — output directory for numpy arrays and stats (default: `./export`)
- `--top_k` — number of top method buckets to keep (default: `2000`)
- `--duckdb_path` — path for the DuckDB database file (default: `./tx_cache.duckdb`)
- `--memory_limit` — DuckDB memory limit (default: `4GB`)
- `--heavy_sender_threshold` — exclude wallets with at least this many train-split transactions from `eligible_train`

### 2. Train

Loads the exported numpy arrays and trains the multi-headed GRU model.

```bash
python train.py --export_dir ./export --device cuda
```

Key flags:
- `--export_dir` — directory with exported arrays from step 1 (default: `./export`)
- `--device` — `cuda` or `cpu` (auto-detected if omitted)
- `--epochs` — number of training epochs
- `--steps_per_epoch` — training steps per epoch
- `--batch_size` — batch size
- `--ckpt_dir` — directory to save checkpoints
- `--resume-from` — resume from a periodic step checkpoint or compatible `best_model.pt`

### 3. Evaluate

`evaluate.py` contains the reusable evaluation functions used by training and the
scripted notebook workflow. The normal entrypoint for artifact generation is the
scripted runner below rather than invoking `evaluate.py` as a standalone CLI.

### 4. Scripted Notebook Evaluation

Runs the broader notebook-style evaluation pipeline from a saved checkpoint,
including cached test evaluation reuse, marginal baseline comparison,
normalization diagnostics, wallet ranking, and artifact export.

`run_saved_model_evals.py` is the CLI entrypoint. `eval_pipeline.py` is an
imported helper module and should not be executed directly.

```bash
python run_saved_model_evals.py \
  --ckpt-dir /content/drive/MyDrive/GRU/checkpoints_runC \
  --output-root /content/drive/MyDrive/GRU/eval_runs \
  --parquet-dir /content/parquet_all \
  --export-dir /content/export \
  --duckdb-path /content/tx_cache.duckdb \
  --reuse-test-cache
```

Key flags:
- `--reuse-test-cache` / `--no-reuse-test-cache` — reuse or ignore `ckpt_dir/eval_cache.*`
- `--force-recompute` — force a fresh test pass even if cache files exist
- `--force-rematerialize` — rebuild the export arrays from parquet
- `--rank-by` — choose `wallet` or `band` ranking for top-K analysis
- `--enable-proxy-audit` — run the optional BigQuery-backed proxy-label audit

## Google Colab

On Colab with GPU runtime:

```bash
# Step 1: Materialize (run once)
python materialize_export.py \
  --parquet_dir /content/parquet_all \
  --export_dir /content/data \
  --duckdb_path /content/tx_cache.duckdb \
  --memory_limit 6GB

# Step 2: Train (re-run as needed)
python train.py --export_dir /content/data --device cuda

# Step 3: Run the scripted notebook analyses
python run_saved_model_evals.py \
  --ckpt-dir /content/drive/MyDrive/GRU/checkpoints_runC \
  --output-root /content/drive/MyDrive/GRU/eval_runs \
  --parquet-dir /content/parquet_all \
  --export-dir /content/export \
  --duckdb-path /content/tx_cache.duckdb \
  --reuse-test-cache
```
