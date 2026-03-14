CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.heavy_senders_jan_2024` AS
SELECT
  from_address,
  COUNT(*) AS tx_count_month
FROM `project-86010ad2-aca7-4880-9f2.eth_ml.tx_jan_2024_base`
GROUP BY from_address
HAVING tx_count_month >= 5000;