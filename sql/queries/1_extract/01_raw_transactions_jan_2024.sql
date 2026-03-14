DECLARE month_start TIMESTAMP DEFAULT TIMESTAMP('2024-01-01');
DECLARE month_end   TIMESTAMP DEFAULT TIMESTAMP('2024-02-01');

CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.tx_jan_2024` AS
SELECT *
FROM `bigquery-public-data.crypto_ethereum.transactions`
WHERE block_timestamp >= month_start
  AND block_timestamp < month_end;