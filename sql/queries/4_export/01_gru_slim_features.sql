DECLARE train_end   TIMESTAMP DEFAULT TIMESTAMP('2024-01-20 23:59:59+00');
DECLARE val_end     TIMESTAMP DEFAULT TIMESTAMP('2024-01-26 23:59:59+00');

DECLARE month_start TIMESTAMP DEFAULT TIMESTAMP('2024-01-01 00:00:00+00');
DECLARE month_end   TIMESTAMP DEFAULT TIMESTAMP('2024-02-01 00:00:00+00');

CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.gru_features_jan_2024`
PARTITION BY DATE(observed_timestamp)
CLUSTER BY from_address
AS
WITH base AS (
  SELECT
    tx_hash,
    from_address,
    observed_timestamp,
    nonce,
    method_id_hash,
    sender_method_count_so_far,
    sender_tx_count_total_so_far,
    transaction_type,
    has_calldata,
    recipient_is_contract,
    hour_of_day,
    day_of_week,
    input_len,
    log_value_eth,
    is_zero_value,
    log_gas_total,
    priority_fee_ratio_to_max,
    log_seconds_since_last_tx,
    nonce_gap,
    nonce_velocity,
    -- destination familiarity
    to_seen_before,
    to_seen_count_log,
    to_recency_log,
    to_is_top_dest_for_wallet,
    -- authorization / approval intent + spender familiarity
    is_authorization_intent,
    is_approval_intent,
    is_nft_approval_intent,
    spender_seen_before,
    spender_seen_count_log,
    spender_recency_log,
    -- approval magnitude
    is_unlimited_approval,
    allowance_log_approx,
    -- wallet gas baseline
    gas_price_wallet_zscore_last20,
    -- method frequency (already log-transformed in stage 3)
    log_method_id_count,
    -- action family (6-class semibroad target for GRU)
    action_family_semibroad_id AS action_family_id,
    -- graph topology
    sender_unique_dests_so_far,
    new_dest_rate_last_10,
    dest_concentration
  FROM `project-86010ad2-aca7-4880-9f2.eth_ml.model_features_v2_jan_2024`
  WHERE observed_timestamp >= month_start
    AND observed_timestamp < month_end
    AND observed_timestamp IS NOT NULL
    AND tx_hash IS NOT NULL
    AND method_id_hash IS NOT NULL
    AND log_value_eth IS NOT NULL
    AND log_gas_total IS NOT NULL
    AND log_seconds_since_last_tx IS NOT NULL
)
SELECT
  tx_hash,

  ROW_NUMBER() OVER (
    PARTITION BY from_address
    ORDER BY observed_timestamp, nonce, tx_hash
  ) AS wallet_seq_index,

  from_address,
  observed_timestamp,
  nonce,

  -- categorical inputs (0 reserved for padding → +1 shift for embedded features)
  ABS(method_id_hash) AS method_bucket_id,
  action_family_id + 1 AS action_family_id,
  transaction_type + 1 AS transaction_type,
  -- is_contract_creation removed: not in GRU DISC_COLS or ALL_CONT_COLS;
  -- signal covered by has_calldata + recipient_is_contract + action_family_id
  hour_of_day + 1 AS hour_of_day,
  day_of_week,                      -- already 1-7 from EXTRACT(DAYOFWEEK)

  -- calldata / recipient semantics
  has_calldata,
  recipient_is_contract,
  LOG(1.0 + CAST(GREATEST(IFNULL(input_len, 0), 0) AS FLOAT64)) AS log_input_len,

  -- continuous inputs
  log_value_eth,
  is_zero_value,

  log_gas_total,
  priority_fee_ratio_to_max,
  log_seconds_since_last_tx,
  nonce_gap,
  nonce_velocity,

  -- destination familiarity
  to_seen_before,
  to_seen_count_log,
  to_recency_log,
  to_is_top_dest_for_wallet,

  -- authorization / approval intent + spender familiarity
  is_authorization_intent,
  is_approval_intent,
  is_nft_approval_intent,
  spender_seen_before,
  spender_seen_count_log,
  spender_recency_log,

  -- approval magnitude
  is_unlimited_approval,
  allowance_log_approx,

  -- wallet gas baseline
  gas_price_wallet_zscore_last20,

  -- method familiarity (wallet-relative, causal)
  sender_method_count_so_far,

  -- wallet maturity (cumulative tx count, causal)
  sender_tx_count_total_so_far,

  -- method frequency (train-split, log-transformed in stage 3)
  log_method_id_count AS log_method_bucket_count,

  -- graph topology (causal)
  sender_unique_dests_so_far,
  new_dest_rate_last_10,
  dest_concentration,

  -- temporal split
  CASE
    WHEN observed_timestamp <= train_end THEN 0
    WHEN observed_timestamp <= val_end   THEN 1
    ELSE 2
  END AS split

FROM base;
