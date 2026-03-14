-- Train-split-only method frequency: frozen reference table.
-- Computed once on the train window, then joined into all splits.
-- Unseen selectors in val/test get COALESCE(..., 0) at join time.

DECLARE train_start TIMESTAMP DEFAULT TIMESTAMP('2024-01-01 00:00:00+00');
DECLARE train_end   TIMESTAMP DEFAULT TIMESTAMP('2024-01-21 00:00:00+00');

CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.method_id_frequency_jan_2024` AS
SELECT
  method_id,
  COUNT(*) AS method_id_count
FROM `project-86010ad2-aca7-4880-9f2.eth_ml.features_initiation_jan_2024`
WHERE observed_timestamp >= train_start
  AND observed_timestamp <  train_end
GROUP BY method_id;
