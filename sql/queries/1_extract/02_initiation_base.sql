CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.tx_jan_2024_base` AS
SELECT
  `hash` AS tx_hash,

  block_timestamp AS observed_timestamp,
  TIMESTAMP_TRUNC(block_timestamp, MINUTE) AS observed_minute_ts,

  LOWER(from_address) AS from_address,
  LOWER(to_address)   AS to_address,

  CASE WHEN to_address IS NULL THEN 1 ELSE 0 END AS is_contract_creation,

  input,
  SUBSTR(input, 1, 10) AS method_id,
  LENGTH(input) AS input_len,

  value,
  SAFE_DIVIDE(value, 1e18) AS value_eth, # Wei to ETH conversion

  gas,
  gas_price,
  max_fee_per_gas,
  max_priority_fee_per_gas,

  nonce,
  transaction_type

FROM `project-86010ad2-aca7-4880-9f2.eth_ml.tx_jan_2024`;
