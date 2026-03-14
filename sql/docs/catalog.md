# Query Catalog

## Pre-Pipeline — OFAC Address Extraction

| File | Description | Input | Output |
|------|-------------|-------|--------|
| `scripts/ofac/extract.py` | Extracts OFAC-sanctioned Ethereum addresses from SDN XML using streaming iterparse | OFAC `SDN_ENHANCED.XML` | `data/ofac_eth_addresses.csv` |
| `scripts/ofac/upload.py` | Uploads extracted addresses CSV to BigQuery with explicit schema | `data/ofac_eth_addresses.csv` | `eth_ml.ofac` |

## 1_extract — Raw Data Extraction

| File | Description | Input Tables | Output Table |
|------|-------------|-------------|-------------|
| `01_raw_transactions_jan_2024.sql` | Extracts all Ethereum transactions for January 2024 from BigQuery public dataset | `bigquery-public-data.crypto_ethereum.transactions` | `eth_ml.tx_jan_2024` |
| `02_initiation_base.sql` | Creates canonical base table with only initiation-time fields (value_eth, method_id, nonce, gas params), excluding post-execution data to prevent leakage | `eth_ml.tx_jan_2024` | `eth_ml.tx_jan_2024_base` |
| `03_transaction_outcomes.sql` | Isolates post-execution outcome fields (receipt status, gas used, blob data) with synthetic resolved timestamp | `eth_ml.tx_jan_2024` | `eth_ml.tx_jan_2024_outcomes` |

## 2_label — Anomaly Labeling Pipeline

| File | Description | Input Tables | Output Table |
|------|-------------|-------------|-------------|
| `01_ofac_label_facts.sql` | Labels transactions involving OFAC-sanctioned addresses (from_address or to_address match) | `eth_ml.tx_jan_2024_base`, `eth_ml.ofac` | `eth_ml.labels_ofac_jan_2024` |
| `02_heavy_senders.sql` | Identifies infrastructure addresses (exchanges, bridges) with ≥5,000 tx/month for exclusion from behavioral labeling | `eth_ml.tx_jan_2024_base` | `eth_ml.heavy_senders_jan_2024` |
| `03_sender_minute_aggregates.sql` | Aggregates per-sender per-minute transaction activity (count, value, recipients) | `eth_ml.tx_jan_2024_base` | `eth_ml.sender_minute_jan_2024` |
| `04_rolling_5m_features.sql` | Computes 5-minute rolling window statistics for burst detection (tx count, value, unique recipients) | `eth_ml.sender_minute_jan_2024` | `eth_ml.sender_minute_rolling_5m_jan_2024` |
| `05_behavioral_thresholds.sql` | Calculates percentile thresholds (p90, p95, p99) from normal population, excluding heavy senders | `eth_ml.tx_jan_2024_base`, `eth_ml.sender_minute_rolling_5m_jan_2024`, `eth_ml.heavy_senders_jan_2024` | `eth_ml.behavior_thresholds_jan_2024_tx` |
| `06_behavioral_proxy_labels.sql` | Generates behavioral anomaly labels using strict burst/drain criteria; excludes infrastructure | `eth_ml.tx_jan_2024_base`, `eth_ml.sender_minute_rolling_5m_jan_2024`, `eth_ml.heavy_senders_jan_2024`, `eth_ml.behavior_thresholds_jan_2024_tx` | `eth_ml.labels_behavioral_jan_2024` |
| `07_training_dataset.sql` | Combines OFAC and behavioral labels into final labeled training dataset | `eth_ml.tx_jan_2024_base`, `eth_ml.labels_ofac_jan_2024`, `eth_ml.labels_behavioral_jan_2024` | `eth_ml.train_jan_2024` |

## 0_reference — Static Reference Tables

| File | Description | Input Tables | Output Table |
|------|-------------|-------------|-------------|
| `01_selector_action_family.sql` | Static selector-to-family mapping for true contract calls. The downstream feature query applies structural overrides to produce the full 17-family pipeline taxonomy, including `native_transfer` (`has_calldata=0`, `recipient_is_contract=0`), `contract_empty_calldata` (`has_calldata=0`, `recipient_is_contract=1`), and `eoa_data` (`has_calldata=1`, `recipient_is_contract=0`) | None (static data) | `eth_ml.selector_action_family` |
| `02_selector_action_family_semibroad_v1.sql` | Versioned 8-class semibroad action-family candidate derived from `eth_ml.selector_action_family`. Kept for reference after later evaluation showed two weak classes (`bridge_crosschain`, `portfolio_ops`) | `eth_ml.selector_action_family` | `eth_ml.selector_action_family_semibroad_v1` |
| `02_selector_action_family_semibroad_v2.sql` | Versioned 6-class semibroad action-family candidate that drops `portfolio_ops` into `unknown_opaque` and `bridge_crosschain` into `meta_execution`. Consumed by `04_model_features_v2_lag.sql` to produce `action_family_semibroad_id` | `eth_ml.selector_action_family` | `eth_ml.selector_action_family_semibroad_v2` |

## 3_features — Feature Engineering

| File | Description | Input Tables | Output Table |
|------|-------------|-------------|-------------|
| `01_initiation_features.sql` | Extracts raw initiation-time fields (no derivations beyond EXTRACT). Passes through `to_address`, `input`, and `method_id` for downstream feature computation | `eth_ml.train_jan_2024` | `eth_ml.features_initiation_jan_2024` |
| `02_method_id_frequency.sql` | Train-split-only method_id frequency counts (frozen reference table). Unseen selectors in val/test default to 0 via COALESCE at join time | `eth_ml.features_initiation_jan_2024` | `eth_ml.method_id_frequency_jan_2024` |
| `03_baseline_model_features.sql` | XGBoost baseline feature table: 13 raw initiation-time features (intent, method hash, nonce, temporal) joined with method_id frequency | `eth_ml.features_initiation_jan_2024`, `eth_ml.method_id_frequency_jan_2024` | `eth_ml.model_features_final_jan_2024` |
| `04_model_features_v2_lag.sql` | Advanced feature engineering for XGBoost enriched and GRU models (see query header for current count). Computes all derived features internally from raw initiation table (nonce gap/velocity, seconds_since_last_tx, approval and authorization intent), plus LAG-based behavioral change, gas strategy ratios, rolling stats (last 5/10/20 tx), cumulative baselines, interaction features, destination familiarity, unified authorization-spender familiarity, approval magnitude signals, wallet-relative gas baseline, graph topology (out-degree, fan-out rate, destination concentration), the canonical 17-family `action_family_id`, and the versioned 6-class `action_family_semibroad_id` used by current GRU broad-AF runs. Current Phase 1 auth coverage adds `setApprovalForAll` operator extraction, shared spender windows across decoded auth-like calls, and intent flags for `increaseAllowance` / permit selectors without introducing broader export changes | `eth_ml.features_initiation_jan_2024`, `eth_ml.method_id_frequency_jan_2024`, `eth_ml.selector_action_family`, `eth_ml.selector_action_family_semibroad_v2` | `eth_ml.model_features_v2_jan_2024` |

## 4_export — Model Preparation & Export

| File | Description | Input Tables | Output Table / Destination |
|------|-------------|-------------|-------------|
| `01_gru_slim_features.sql` | Prepares slim, GRU-ready feature table with +1 padding-safe encoding for embedded categoricals (6-class semibroad `action_family_id`, transaction_type, hour_of_day), log_method_bucket_count (train-split frequency), temporal split column (0=train/1=val/2=test), destination familiarity, authorization/approval intent, spender familiarity, approval magnitude, wallet gas z-score, graph topology. `method_bucket_id` uses `ABS(method_id_hash)` directly (int64; top-K compression applied downstream in DuckDB). `is_contract_creation` excluded (redundant with `has_calldata` + `recipient_is_contract` + `action_family_id`). Partitioned by date, clustered by from_address | `eth_ml.model_features_v2_jan_2024` | `eth_ml.gru_features_jan_2024` |
| `02_export_gru_parquet.sql` | Exports GRU features to Google Cloud Storage as Snappy-compressed Parquet files | `eth_ml.gru_features_jan_2024` | `gs://eth_jan_2024/gru/jan2024/all/*.parquet` |
| `03_temporal_splits.sql` | Temporal train/val/test splits for supervised models (Train: Jan 1–20, Val: Jan 21–26, Test: Jan 27–31). Creates splits for the Stage A baseline schema table (13 cols; supervised uses 12) and the Stage B enriched schema table (71 feature cols; supervised uses 66) | `eth_ml.model_features_final_jan_2024`, `eth_ml.model_features_v2_jan_2024` | `eth_ml.{train,val,test}_baseline_jan_2024`, `eth_ml.{train,val,test}_enriched_jan_2024` |

## validation — Data Quality Checks

| File | Description | Input Tables |
|------|-------------|-------------|
| `ofac_label_check.sql` | Verifies OFAC label counts (expected: 55 transactions) | `eth_ml.labels_ofac_jan_2024` |
| `label_distribution.sql` | Shows final label source distribution across the training dataset | `eth_ml.train_jan_2024` |
| `behavioral_label_pct.sql` | Shows behavioral label source percentages (NONE vs INFRASTRUCTURE_EXCLUDED vs STRICT_BURST_DRAIN_PATTERN) | `eth_ml.train_jan_2024` |
