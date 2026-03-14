CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.labels_ofac_jan_2024` AS
WITH ofac_lc AS (
  SELECT DISTINCT LOWER(address) AS address_lc
  FROM `project-86010ad2-aca7-4880-9f2.eth_ml.ofac`
)
SELECT DISTINCT
  t.tx_hash,
  1 AS label_ofac,
  'OFAC' AS label_source
FROM `project-86010ad2-aca7-4880-9f2.eth_ml.tx_jan_2024_base` t
JOIN ofac_lc o
ON t.from_address = o.address_lc
OR t.to_address = o.address_lc;