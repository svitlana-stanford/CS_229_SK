CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.train_jan_2024` AS
SELECT
  b.*,

  COALESCE(o.label_ofac, 0) AS label_ofac,
  COALESCE(o.label_source, 'NONE') AS ofac_label_source,

  COALESCE(bl.label_behavioral, 0) AS label_behavioral,
  COALESCE(bl.behavioral_label_source, 'NONE') AS behavioral_label_source,

  CASE
    WHEN COALESCE(o.label_ofac, 0) = 1 THEN 1
    WHEN COALESCE(bl.label_behavioral, 0) = 1 THEN 1
    ELSE 0
  END AS label_final,

  CASE
    WHEN COALESCE(o.label_ofac, 0) = 1 THEN 'OFAC'
    WHEN COALESCE(bl.label_behavioral, 0) = 1 THEN CONCAT('BEHAVIORAL_', COALESCE(bl.behavioral_label_source, 'NONE'))
    ELSE 'NONE'
  END AS label_source_final

FROM `project-86010ad2-aca7-4880-9f2.eth_ml.tx_jan_2024_base` b
LEFT JOIN `project-86010ad2-aca7-4880-9f2.eth_ml.labels_ofac_jan_2024` o
  ON b.tx_hash = o.tx_hash
LEFT JOIN `project-86010ad2-aca7-4880-9f2.eth_ml.labels_behavioral_jan_2024` bl
  ON b.tx_hash = bl.tx_hash;