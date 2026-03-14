CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.tx_jan_2024_outcomes` AS
SELECT
  `hash` AS tx_hash,

  block_timestamp AS observed_timestamp,

  -- synthetic resolution time (prevents leakage)
  TIMESTAMP_ADD(block_timestamp, INTERVAL 1 MINUTE) AS resolved_timestamp,

  -- block assignment info
  block_number,
  transaction_index,

  -- execution outcomes
  receipt_status,
  receipt_gas_used,
  receipt_effective_gas_price,
  receipt_contract_address,

  -- blob fields (optional, future use)
  max_fee_per_blob_gas,
  receipt_blob_gas_used,
  receipt_blob_gas_price

FROM `project-86010ad2-aca7-4880-9f2.eth_ml.tx_jan_2024`;
