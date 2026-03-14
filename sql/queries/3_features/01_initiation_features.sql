CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.features_initiation_jan_2024` AS

SELECT
  -- TARGET
  label_final,
  -- DEBUG ONLY
  label_source_final,

  -- keys / debug / split (exclude from training)
  observed_timestamp,
  from_address,
  to_address,
  tx_hash,
  input,

  -- intent features
  value_eth,
  input_len,
  gas,
  gas_price,
  max_fee_per_gas,
  max_priority_fee_per_gas,
  method_id,
  is_contract_creation,
  transaction_type,
  nonce,

  -- time features (EXTRACT only)
  EXTRACT(HOUR FROM observed_timestamp) AS hour_of_day,
  EXTRACT(DAYOFWEEK FROM observed_timestamp) AS day_of_week

FROM `project-86010ad2-aca7-4880-9f2.eth_ml.train_jan_2024`;
