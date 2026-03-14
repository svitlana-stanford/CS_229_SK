CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.behavior_thresholds_jan_2024_tx` AS
WITH tx_runtime AS (
  SELECT
    b.tx_hash,
    b.from_address,
    r.tx_count_5m,
    r.unique_recipients_5m,
    r.outgoing_value_sum_5m
  FROM `project-86010ad2-aca7-4880-9f2.eth_ml.tx_jan_2024_base` b
  JOIN `project-86010ad2-aca7-4880-9f2.eth_ml.sender_minute_rolling_5m_jan_2024` r
    ON b.from_address = r.from_address
   AND b.observed_minute_ts = r.minute_ts
)
SELECT
  APPROX_QUANTILES(t.tx_count_5m, 100)[OFFSET(90)] AS tx_count_p90,
  APPROX_QUANTILES(t.tx_count_5m, 100)[OFFSET(95)] AS tx_count_p95,
  APPROX_QUANTILES(t.tx_count_5m, 100)[OFFSET(99)] AS tx_count_p99,

  APPROX_QUANTILES(t.unique_recipients_5m, 100)[OFFSET(90)] AS recipients_p90,
  APPROX_QUANTILES(t.unique_recipients_5m, 100)[OFFSET(95)] AS recipients_p95,
  APPROX_QUANTILES(t.unique_recipients_5m, 100)[OFFSET(99)] AS recipients_p99,

  APPROX_QUANTILES(t.outgoing_value_sum_5m, 100)[OFFSET(90)] AS outflow_p90,
  APPROX_QUANTILES(t.outgoing_value_sum_5m, 100)[OFFSET(95)] AS outflow_p95,
  APPROX_QUANTILES(t.outgoing_value_sum_5m, 100)[OFFSET(99)] AS outflow_p99
FROM tx_runtime t
LEFT JOIN `project-86010ad2-aca7-4880-9f2.eth_ml.heavy_senders_jan_2024` h
  ON t.from_address = h.from_address
WHERE h.from_address IS NULL;