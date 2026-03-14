CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.labels_behavioral_jan_2024` AS
WITH thr AS (
  SELECT
    tx_count_p95,
    recipients_p99,
    outflow_p99
  FROM `project-86010ad2-aca7-4880-9f2.eth_ml.behavior_thresholds_jan_2024_tx`
),
tx_runtime AS (
  SELECT
    b.tx_hash,
    b.from_address,
    b.to_address,
    b.observed_timestamp,

    r.tx_count_5m,
    r.unique_recipients_5m,
    r.outgoing_value_sum_5m
  FROM `project-86010ad2-aca7-4880-9f2.eth_ml.tx_jan_2024_base` b
  JOIN `project-86010ad2-aca7-4880-9f2.eth_ml.sender_minute_rolling_5m_jan_2024` r
    ON b.from_address = r.from_address
   AND b.observed_minute_ts = r.minute_ts
)
SELECT
  t.tx_hash,
  t.from_address,
  t.to_address,
  t.observed_timestamp,

  t.tx_count_5m,
  t.unique_recipients_5m,
  t.outgoing_value_sum_5m,

  CASE
    WHEN h.from_address IS NOT NULL THEN 0
    WHEN t.outgoing_value_sum_5m >= thr.outflow_p99
      OR (
        t.unique_recipients_5m >= thr.recipients_p99
        AND t.tx_count_5m >= thr.tx_count_p95
      )
    THEN 1
    ELSE 0
  END AS label_behavioral,

  CASE
    WHEN h.from_address IS NOT NULL THEN 'INFRASTRUCTURE_EXCLUDED'
    WHEN t.outgoing_value_sum_5m >= thr.outflow_p99
      OR (
        t.unique_recipients_5m >= thr.recipients_p99
        AND t.tx_count_5m >= thr.tx_count_p95
      )
    THEN 'STRICT_BURST_DRAIN_PATTERN'
    ELSE 'NONE'
  END AS behavioral_label_source

FROM tx_runtime t
LEFT JOIN `project-86010ad2-aca7-4880-9f2.eth_ml.heavy_senders_jan_2024` h
  ON t.from_address = h.from_address
CROSS JOIN thr;