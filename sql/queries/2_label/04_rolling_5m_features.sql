CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.sender_minute_rolling_5m_jan_2024` AS
WITH base AS (
  SELECT
    from_address,
    minute_ts,
    tx_count_1m,
    outgoing_value_sum_1m,
    outgoing_value_max_1m,
    recipients_1m,

    SUM(tx_count_1m) OVER (
      PARTITION BY from_address
      ORDER BY UNIX_SECONDS(minute_ts)
      RANGE BETWEEN 300 PRECEDING AND CURRENT ROW
    ) AS tx_count_5m,

    SUM(outgoing_value_sum_1m) OVER (
      PARTITION BY from_address
      ORDER BY UNIX_SECONDS(minute_ts)
      RANGE BETWEEN 300 PRECEDING AND CURRENT ROW
    ) AS outgoing_value_sum_5m,

    MAX(outgoing_value_max_1m) OVER (
      PARTITION BY from_address
      ORDER BY UNIX_SECONDS(minute_ts)
      RANGE BETWEEN 300 PRECEDING AND CURRENT ROW
    ) AS outgoing_value_max_5m

  FROM `project-86010ad2-aca7-4880-9f2.eth_ml.sender_minute_jan_2024`
),

uniq AS (
  SELECT
    a.from_address,
    a.minute_ts,
    COUNT(DISTINCT r) AS unique_recipients_5m
  FROM base a
  JOIN base b
    ON a.from_address = b.from_address
   AND b.minute_ts BETWEEN TIMESTAMP_SUB(a.minute_ts, INTERVAL 4 MINUTE) AND a.minute_ts
  CROSS JOIN UNNEST(b.recipients_1m) AS r
  GROUP BY a.from_address, a.minute_ts
)

SELECT
  b.from_address,
  b.minute_ts,
  b.tx_count_1m,
  b.outgoing_value_sum_1m,
  b.outgoing_value_max_1m,
  b.tx_count_5m,
  b.outgoing_value_sum_5m,
  b.outgoing_value_max_5m,
  COALESCE(u.unique_recipients_5m, 0) AS unique_recipients_5m
FROM base b
LEFT JOIN uniq u
  ON b.from_address = u.from_address
 AND b.minute_ts = u.minute_ts;