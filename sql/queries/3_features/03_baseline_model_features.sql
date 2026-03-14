CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.model_features_final_jan_2024` AS
SELECT
  -- TARGET
  f.label_final,

  -- DEBUG ONLY
  f.label_source_final,

  -- KEEP FOR TRAIN/TEST SPLIT ONLY
  f.observed_timestamp,

  -- INTENT FEATURES
  f.value_eth,
  f.input_len,
  f.gas,
  f.gas_price,
  f.max_fee_per_gas,
  f.max_priority_fee_per_gas,
  f.is_contract_creation,
  f.transaction_type,
  f.nonce,

  -- METHOD FEATURES
  FARM_FINGERPRINT(f.method_id) AS method_id_hash,
  COALESCE(freq.method_id_count, 0) AS method_id_count,

  -- TIME FEATURES
  f.hour_of_day,
  f.day_of_week

FROM `project-86010ad2-aca7-4880-9f2.eth_ml.features_initiation_jan_2024` f
LEFT JOIN `project-86010ad2-aca7-4880-9f2.eth_ml.method_id_frequency_jan_2024` freq
  ON f.method_id = freq.method_id;