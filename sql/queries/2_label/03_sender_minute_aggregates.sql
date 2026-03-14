CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.sender_minute_jan_2024` AS
SELECT
  from_address,
  observed_minute_ts AS minute_ts,

  COUNT(1) AS tx_count_1m,

  SUM(value_eth) AS outgoing_value_sum_1m,
  MAX(value_eth) AS outgoing_value_max_1m,

  ARRAY_AGG(DISTINCT to_address IGNORE NULLS) AS recipients_1m

FROM `project-86010ad2-aca7-4880-9f2.eth_ml.tx_jan_2024_base`

GROUP BY
  from_address,
  minute_ts;