-- =============================================================================
-- Advanced feature engineering for XGBoost LAG and GRU models.
--
-- This query is self-contained: it reads only raw initiation-time fields from
-- features_initiation_jan_2024 and computes ALL derived features internally.
--
-- CTE pipeline:
--   base            Raw fields from initiation table (no LAG columns)
--   with_lag_basics  LAG-derived nonce_gap_raw, time_gap_raw, authorization intent flags
--   with_nonce       COALESCE + SAFE_DIVIDE → nonce_gap, nonce_velocity, seconds_since_last_tx
--   with_method      Join method_id frequency + selector_action_family
--   with_approval    Extract spender address + allowance hex from calldata; compute gas baseline
--   windowed         All remaining LAG/rolling/cumulative window functions
--   final SELECT     wider enriched schema (71 feature columns) + metadata cols
--
-- The downstream supervised enriched model consumes a 66-feature subset of this
-- table, while Stage 4 selects a different GRU-specific slim subset.
-- =============================================================================

CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.model_features_v2_jan_2024` AS

-- Step 1: Read raw initiation-time fields only (no LAG-derived columns)
WITH base AS (
  SELECT
    -- TARGET
    label_final,

    -- DEBUG ONLY (exclude from training later)
    label_source_final,
    tx_hash,

    -- KEEP FOR SPLIT ONLY (exclude from training later)
    observed_timestamp,

    -- INTENT FEATURES
    value_eth,
    input_len,
    gas,
    gas_price,
    max_fee_per_gas,
    max_priority_fee_per_gas,
    is_contract_creation,
    transaction_type,
    nonce,

    -- TIME FEATURES (EXTRACT only)
    hour_of_day,
    day_of_week,

    -- INTERNAL ONLY FOR WINDOW CALCS
    from_address,
    to_address,
    input,
    method_id
  FROM `project-86010ad2-aca7-4880-9f2.eth_ml.features_initiation_jan_2024`
),

-- Step 2: Compute LAG-derived basics that were previously in 01_initiation_features
with_lag_basics AS (
  SELECT
    *,
    -- Nonce gap: how many nonces were skipped since this sender's previous tx
    nonce - LAG(nonce) OVER (
      PARTITION BY from_address ORDER BY observed_timestamp, nonce
    ) AS nonce_gap_raw,
    TIMESTAMP_DIFF(
      observed_timestamp,
      LAG(observed_timestamp) OVER (
        PARTITION BY from_address ORDER BY observed_timestamp, nonce
      ),
      SECOND
    ) AS time_gap_raw,
    -- Amount-based authorization selectors with spender/operator in calldata word 1
    --   0x095ea7b3 = approve(address,uint256)
    --   0x39509351 = increaseAllowance(address,uint256)
    --   0x87517c45 = approve(address,uint160,uint48) on Permit2-style contracts
    CASE
      WHEN method_id IN ('0x095ea7b3', '0x39509351', '0x87517c45') THEN 1
      ELSE 0
    END AS is_approval_intent,
    -- 0xa22cb465 = ERC-721/1155 setApprovalForAll(address,bool)
    CASE WHEN method_id = '0xa22cb465' THEN 1 ELSE 0 END AS is_nft_approval_intent,
    -- Unified authorization flag:
    -- amount-based approvals, operator approvals, and permit-style auth calls.
    CASE
      WHEN method_id IN (
        '0x095ea7b3', -- approve(address,uint256)
        '0x39509351', -- increaseAllowance(address,uint256)
        '0x87517c45', -- approve(address,uint160,uint48)
        '0xa22cb465', -- setApprovalForAll(address,bool)
        '0x2a2d80d1', -- permit (Permit2)
        '0x9fd5a6cf', -- permit (USDC-style)
        '0xd505accf'  -- permit (USDC-style)
      ) THEN 1
      ELSE 0
    END AS is_authorization_intent
  FROM base
),

-- Step 3: Derive final nonce/temporal features with COALESCE defaults
-- First tx per sender gets 0 for all three (NULL from LAG → COALESCE 0)
with_nonce AS (
  SELECT
    * EXCEPT(nonce_gap_raw, time_gap_raw),
    COALESCE(nonce_gap_raw, 0) AS nonce_gap,
    -- nonce_velocity: nonce increments per second (0 when time_gap is 0 or NULL)
    COALESCE(SAFE_DIVIDE(nonce_gap_raw, NULLIF(time_gap_raw, 0)), 0) AS nonce_velocity,
    COALESCE(time_gap_raw, 0) AS seconds_since_last_tx
  FROM with_lag_basics
),

-- Step 4: Add calldata/recipient contract semantics, then join method frequency
-- and action-family reference tables; hash method_id for modeling.
--
-- action_family_id keeps the canonical 17-family taxonomy with structural
-- overrides first so non-contract / empty-calldata structural regimes are not
-- folded into unknown:
--   14 = native_transfer  (has_calldata=0, recipient_is_contract=0)
--   15 = contract_empty_calldata (has_calldata=0, recipient_is_contract=1)
--   16 = eoa_data         (has_calldata=1, recipient_is_contract=0)
--
-- action_family_semibroad_id adds the versioned 6-class semibroad remap used
-- by the GRU broad-AF experiments:
--   0 = unknown_opaque
--   1 = value_transfer
--   2 = authorization
--   3 = swap_trade
--   4 = nft
--   5 = meta_execution
with_method AS (
  SELECT
    b.*,
    CASE WHEN IFNULL(b.input_len, 0) > 2 THEN 1 ELSE 0 END AS has_calldata,
    CASE
      WHEN b.is_contract_creation = 1 THEN 0
      WHEN c.address IS NOT NULL THEN 1
      ELSE 0
    END AS recipient_is_contract,
    FARM_FINGERPRINT(b.method_id) AS method_id_hash,     -- deterministic 64-bit hash
    LOG(1.0 + CAST(COALESCE(freq.method_id_count, 0) AS FLOAT64)) AS log_method_id_count,
    CASE
      WHEN b.is_contract_creation = 1 THEN 0
      WHEN IFNULL(b.input_len, 0) <= 2 AND c.address IS NULL THEN 14
      WHEN IFNULL(b.input_len, 0) <= 2 AND c.address IS NOT NULL THEN 15
      WHEN IFNULL(b.input_len, 0) > 2 AND c.address IS NULL THEN 16
      ELSE COALESCE(saf.action_family_id, 0)
    END AS action_family_id,  -- canonical 17-family taxonomy
    CASE
      WHEN b.is_contract_creation = 1 THEN 0
      WHEN IFNULL(b.input_len, 0) <= 2 AND c.address IS NULL THEN 1
      WHEN IFNULL(b.input_len, 0) <= 2 AND c.address IS NOT NULL THEN 0
      WHEN IFNULL(b.input_len, 0) > 2 AND c.address IS NULL THEN 0
      ELSE COALESCE(saf_sb.semibroad_action_family_id, 0)
    END AS action_family_semibroad_id
  FROM with_nonce b
  LEFT JOIN (
    SELECT
      LOWER(address) AS address,
      block_timestamp
    FROM `bigquery-public-data.crypto_ethereum.contracts`
  ) c
    ON b.to_address = c.address
   AND c.block_timestamp <= b.observed_timestamp
  LEFT JOIN `project-86010ad2-aca7-4880-9f2.eth_ml.method_id_frequency_jan_2024` freq
    ON b.method_id = freq.method_id
  LEFT JOIN `project-86010ad2-aca7-4880-9f2.eth_ml.selector_action_family` saf
    ON LOWER(b.method_id) = saf.selector
  LEFT JOIN `project-86010ad2-aca7-4880-9f2.eth_ml.selector_action_family_semibroad_v2` saf_sb
    ON LOWER(b.method_id) = saf_sb.selector
),

-- Step 5: Decode authorization calldata + prepare gas baseline inputs
with_approval AS (
  SELECT
    *,
    -- Extract spender/operator address from auth-like calldata when word 1 is an address:
    -- approve, increaseAllowance, Permit2 approve, and setApprovalForAll.
    CASE
      WHEN method_id IN ('0x095ea7b3', '0x39509351', '0x87517c45', '0xa22cb465')
        AND input IS NOT NULL AND LENGTH(input) >= 74
      THEN LOWER(CONCAT('0x', SUBSTR(input, 35, 40)))
      ELSE NULL
    END AS auth_spender_address,
    -- Extract allowance/magnitude word only for amount-based approvals.
    CASE WHEN is_approval_intent = 1 AND LENGTH(input) >= 138
      THEN SUBSTR(input, 75, 64)
      ELSE NULL END AS allowance_hex,
    -- Gas baseline: log-scale fee for z-score, raw for ratio
    LOG(1 + COALESCE(max_fee_per_gas, gas_price)) AS log_current_fee,
    CAST(COALESCE(max_fee_per_gas, gas_price) AS FLOAT64) AS current_fee
  FROM with_method
),

-- Step 6: All remaining window functions (behavioral change, rolling stats,
-- cumulative baselines, destination/spender familiarity)
windowed AS (
  SELECT
    *,

    -- =========================
    -- LAG VALUES (for deltas/ratios)
    -- =========================
    LAG(value_eth, 1) OVER w AS prev_value_eth,
    LAG(gas_price, 1) OVER w AS prev_gas_price,
    LAG(max_priority_fee_per_gas, 1) OVER w AS prev_max_priority_fee_per_gas,
    LAG(method_id, 1) OVER w AS prev_method_id,
    LAG(method_id_hash, 1) OVER w AS prev_method_id_hash,

    -- =========================
    -- Category 5: Rolling stats (transaction-based, prior tx only)
    -- last 5 tx (excluding current)
    -- =========================
    AVG(value_eth) OVER w5 AS avg_value_last_5,
    STDDEV_SAMP(value_eth) OVER w5 AS std_value_last_5,

    AVG(gas_price) OVER w5 AS avg_gas_price_last_5,
    STDDEV_SAMP(gas_price) OVER w5 AS std_gas_price_last_5,

    AVG(nonce_gap) OVER w5 AS avg_nonce_gap_last_5,

    -- last 10 tx (excluding current)
    AVG(value_eth) OVER w10 AS avg_value_last_10,
    STDDEV_SAMP(value_eth) OVER w10 AS std_value_last_10,

    -- =========================
    -- Category 11: Wallet gas baseline (log-scale, prior 20 tx)
    -- =========================
    AVG(log_current_fee) OVER w20 AS mean_log_fee_20,
    STDDEV_SAMP(log_current_fee) OVER w20 AS std_log_fee_20,

    -- =========================
    -- Category 7: Historical baselines (causal cumulative counts)
    -- =========================
    (COUNT(*) OVER wcum) - 1 AS sender_tx_count_total_so_far,

    (COUNT(*) OVER wcum_method) - 1 AS sender_method_count_so_far,

    -- =========================
    -- Category 8: Destination familiarity (causal)
    -- =========================
    COUNT(*) OVER w_dest AS to_prior_count,
    LAG(observed_timestamp) OVER (
      PARTITION BY from_address, to_address
      ORDER BY observed_timestamp, nonce
    ) AS last_to_timestamp,

    -- =========================
    -- Category 9: Spender familiarity (causal, decoded auth spender only)
    -- Permit-like selectors are flagged by is_authorization_intent but remain null here
    -- until a selector-specific spender decode is implemented.
    -- =========================
    CASE
      WHEN is_authorization_intent = 1 AND auth_spender_address IS NOT NULL
      THEN COUNT(*) OVER w_spender
      ELSE NULL
    END AS spender_prior_count,
    CASE
      WHEN is_authorization_intent = 1 AND auth_spender_address IS NOT NULL
      THEN LAG(observed_timestamp) OVER (
        PARTITION BY from_address, auth_spender_address
        ORDER BY observed_timestamp, nonce
      )
      ELSE NULL
    END AS last_spender_timestamp

  FROM with_approval

  WINDOW
    w AS (
      PARTITION BY from_address
      ORDER BY observed_timestamp, nonce
    ),

    -- prior 5 tx only
    w5 AS (
      PARTITION BY from_address
      ORDER BY observed_timestamp, nonce
      ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
    ),

    -- prior 10 tx only
    w10 AS (
      PARTITION BY from_address
      ORDER BY observed_timestamp, nonce
      ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
    ),

    -- prior 20 tx only (gas baseline)
    w20 AS (
      PARTITION BY from_address
      ORDER BY observed_timestamp, nonce
      ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
    ),

    -- cumulative up to current
    wcum AS (
      PARTITION BY from_address
      ORDER BY observed_timestamp, nonce
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ),

    wcum_method AS (
      PARTITION BY from_address, method_id_hash
      ORDER BY observed_timestamp, nonce
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ),

    -- destination familiarity (prior tx to same to_address)
    w_dest AS (
      PARTITION BY from_address, to_address
      ORDER BY observed_timestamp, nonce
      ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ),

    -- spender familiarity (prior auth tx to same decoded spender/operator)
    w_spender AS (
      PARTITION BY from_address, auth_spender_address
      ORDER BY observed_timestamp, nonce
      ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    )
)

-- Step 7: Final output — feature categories + metadata
SELECT
  -- TARGET
  label_final,

  -- DEBUG ONLY (exclude from training later)
  label_source_final,
  from_address,
  tx_hash,
  -- SPLIT ONLY (exclude from training later)
  observed_timestamp,

  -- =========================
  -- Raw baseline features (from initiation table)
  -- =========================
  value_eth,
  input_len,
  gas,
  gas_price,
  max_fee_per_gas,
  max_priority_fee_per_gas,
  is_contract_creation,
  transaction_type,
  has_calldata,
  recipient_is_contract,

  method_id_hash,
  log_method_id_count,
  action_family_id,
  action_family_semibroad_id,

  nonce,

  -- Derived in with_lag_basics → with_nonce (already COALESCE'd, re-wrapped for safety)
  COALESCE(nonce_gap, 0) AS nonce_gap,
  COALESCE(nonce_velocity, 0) AS nonce_velocity,

  hour_of_day,
  day_of_week,
  COALESCE(seconds_since_last_tx, 0) AS seconds_since_last_tx,

  -- =========================
  -- Category 1: Behavioral change features
  -- =========================
  COALESCE(prev_value_eth, 0) AS prev_value_eth,
  COALESCE(prev_gas_price, 0) AS prev_gas_price,
  COALESCE(prev_max_priority_fee_per_gas, 0) AS prev_max_priority_fee_per_gas,
  COALESCE(prev_method_id_hash, 0) AS prev_method_id_hash,

  (value_eth - COALESCE(prev_value_eth, 0)) AS value_change_prev,
  COALESCE(SAFE_DIVIDE(value_eth, NULLIF(prev_value_eth, 0)), 1) AS value_ratio_prev,

  (gas_price - COALESCE(prev_gas_price, 0)) AS gas_price_change_prev,
  COALESCE(SAFE_DIVIDE(gas_price, NULLIF(prev_gas_price, 0)), 1) AS gas_price_ratio_prev,

  (max_priority_fee_per_gas - COALESCE(prev_max_priority_fee_per_gas, 0)) AS priority_fee_change_prev,
  COALESCE(SAFE_DIVIDE(max_priority_fee_per_gas, NULLIF(prev_max_priority_fee_per_gas, 0)), 1) AS priority_fee_ratio_prev,

  CAST(COALESCE(method_id != prev_method_id, FALSE) AS INT64) AS method_id_change,

  -- =========================
  -- Category 2: Gas strategy features
  -- =========================
  COALESCE(SAFE_DIVIDE(max_priority_fee_per_gas, NULLIF(max_fee_per_gas, 0)), 0) AS priority_fee_ratio,
  COALESCE(SAFE_DIVIDE(gas_price, NULLIF(max_fee_per_gas, 0)), 0) AS gas_price_to_max_fee_ratio,
  (max_fee_per_gas - max_priority_fee_per_gas) AS base_fee_estimate,

  LOG(1 + COALESCE(gas_price, 0)) AS log_gas_price,
  LOG(1 + COALESCE(max_fee_per_gas, 0)) AS log_max_fee_per_gas,

  -- =========================
  -- Category 3: Value behavior features
  -- =========================
  LOG(1 + COALESCE(value_eth, 0)) AS log_value_eth,
  CASE WHEN value_eth = 0 THEN 1 ELSE 0 END AS is_zero_value,

  -- =========================
  -- Category 4: Activity intensity features
  -- =========================
  COALESCE(SAFE_DIVIDE(1, NULLIF(seconds_since_last_tx, 0)), 0) AS tx_frequency,
  LOG(1 + COALESCE(seconds_since_last_tx, 0)) AS log_seconds_since_last_tx,
  CASE WHEN COALESCE(seconds_since_last_tx, 0) < 10 THEN 1 ELSE 0 END AS burst_indicator,

  -- =========================
  -- Category 5: Rolling behavioral statistics (prior tx only)
  -- =========================
  COALESCE(avg_value_last_5, 0) AS avg_value_last_5,
  COALESCE(std_value_last_5, 0) AS std_value_last_5,

  COALESCE(avg_gas_price_last_5, 0) AS avg_gas_price_last_5,
  COALESCE(std_gas_price_last_5, 0) AS std_gas_price_last_5,

  COALESCE(avg_nonce_gap_last_5, 0) AS avg_nonce_gap_last_5,

  COALESCE(avg_value_last_10, 0) AS avg_value_last_10,
  COALESCE(std_value_last_10, 0) AS std_value_last_10,

  -- =========================
  -- Category 6: Interaction features
  -- =========================
  SAFE_MULTIPLY(
    CAST(gas AS BIGNUMERIC),
    CAST(COALESCE(max_fee_per_gas, gas_price) AS BIGNUMERIC)
  ) AS gas_total,
  LOG(1 + CAST(
    SAFE_MULTIPLY(
      CAST(gas AS BIGNUMERIC),
      CAST(COALESCE(max_fee_per_gas, gas_price) AS BIGNUMERIC)
    ) AS FLOAT64
  )) AS log_gas_total,
  COALESCE(SAFE_DIVIDE(value_eth, NULLIF(gas, 0)), 0) AS value_per_gas,
  COALESCE(SAFE_DIVIDE(max_priority_fee_per_gas, NULLIF(max_fee_per_gas, 0)), 0) AS priority_fee_ratio_to_max,

  -- =========================
  -- Category 7: Historical baselines (causal cumulative counts)
  -- =========================
  COALESCE(sender_tx_count_total_so_far, 0) AS sender_tx_count_total_so_far,
  COALESCE(sender_method_count_so_far, 0) AS sender_method_count_so_far,

  -- =========================
  -- Category 8: Destination familiarity (wallet-relative, causal)
  -- =========================
  CASE WHEN COALESCE(to_prior_count, 0) > 0 THEN 1 ELSE 0 END AS to_seen_before,
  LOG(1 + COALESCE(to_prior_count, 0)) AS to_seen_count_log,
  LOG(1 + COALESCE(TIMESTAMP_DIFF(observed_timestamp, last_to_timestamp, SECOND), 0)) AS to_recency_log,
  CASE WHEN COALESCE(sender_tx_count_total_so_far, 0) >= 5
    AND COALESCE(to_prior_count, 0) >= 0.01 * COALESCE(sender_tx_count_total_so_far, 0)
    THEN 1 ELSE 0 END AS to_is_top_dest_for_wallet,

  -- =========================
  -- Category 9: Approval / authorization intent + spender familiarity
  -- =========================
  is_authorization_intent,
  is_approval_intent,
  is_nft_approval_intent,

  CASE
    WHEN is_authorization_intent = 1
      AND auth_spender_address IS NOT NULL
      AND COALESCE(spender_prior_count, 0) > 0
    THEN 1 ELSE 0
  END AS spender_seen_before,
  CASE
    WHEN is_authorization_intent = 1 AND auth_spender_address IS NOT NULL
    THEN LOG(1 + COALESCE(spender_prior_count, 0))
    ELSE 0
  END AS spender_seen_count_log,
  CASE
    WHEN is_authorization_intent = 1 AND auth_spender_address IS NOT NULL
    THEN LOG(1 + COALESCE(TIMESTAMP_DIFF(observed_timestamp, last_spender_timestamp, SECOND), 0))
    ELSE 0
  END AS spender_recency_log,

  -- =========================
  -- Category 10: Approval magnitude signals
  -- =========================
  CASE WHEN is_approval_intent = 1
    AND allowance_hex IS NOT NULL
    AND STARTS_WITH(allowance_hex, 'ffffffffffffffffffffffffffffffff')
    THEN 1 ELSE 0 END AS is_unlimited_approval,
  CASE WHEN is_approval_intent = 1 AND allowance_hex IS NOT NULL
    THEN LOG(1 + LENGTH(LTRIM(allowance_hex, '0')) * 4)
    ELSE 0 END AS allowance_log_approx,

  -- =========================
  -- Category 11: Wallet-relative gas baseline (log-scale, prior 20 tx)
  -- =========================
  LEAST(GREATEST(
    CASE WHEN COALESCE(sender_tx_count_total_so_far, 0) >= 5
      AND std_log_fee_20 IS NOT NULL AND std_log_fee_20 > 0.001
      THEN SAFE_DIVIDE(log_current_fee - mean_log_fee_20, std_log_fee_20)
      ELSE 0 END,
    -10), 10) AS gas_price_wallet_zscore_last20,

  CASE WHEN COALESCE(sender_tx_count_total_so_far, 0) >= 5
    AND mean_log_fee_20 IS NOT NULL
    AND (EXP(mean_log_fee_20) - 1) > 0
    THEN LOG(1 + SAFE_DIVIDE(current_fee, EXP(mean_log_fee_20) - 1))
    ELSE 0 END AS gas_price_wallet_ratio_last20,

  -- =========================
  -- Category 13: Graph topology features (causal)
  -- =========================
  -- sender_unique_dests_so_far: cumulative count of unique recipient addresses
  -- (out-degree of sender in the transaction graph up to this point)
  SUM(CASE WHEN COALESCE(to_prior_count, 0) = 0 THEN 1 ELSE 0 END) OVER (
    PARTITION BY from_address
    ORDER BY observed_timestamp, nonce
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS sender_unique_dests_so_far,

  -- new_dest_rate_last_10: fraction of prior 10 tx to never-before-seen destinations
  -- High values indicate spray/fan-out patterns (peeling chains, fund dispersal)
  COALESCE(AVG(CASE WHEN COALESCE(to_prior_count, 0) = 0 THEN 1.0 ELSE 0.0 END) OVER (
    PARTITION BY from_address
    ORDER BY observed_timestamp, nonce
    ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
  ), 1.0) AS new_dest_rate_last_10,

  -- dest_concentration: share of current destination in sender's tx history
  -- High = concentrated (normal); Low = dispersed (suspicious)
  COALESCE(SAFE_DIVIDE(
    COALESCE(to_prior_count, 0) + 1,
    COALESCE(sender_tx_count_total_so_far, 0) + 1
  ), 1.0) AS dest_concentration

FROM windowed;
