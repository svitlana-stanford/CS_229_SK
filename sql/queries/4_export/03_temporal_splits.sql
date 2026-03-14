-- =============================================================================
-- Temporal train/val/test splits for supervised models.
--
-- Splits both the baseline schema table (13 columns; supervised baseline later
-- uses a 12-feature subset) and the enriched schema table (71 feature columns;
-- supervised enriched later uses a 66-feature subset)
-- using the same date boundaries as the GRU pipeline:
--   Train: Jan 1–20, 2024
--   Val:   Jan 21–26, 2024
--   Test:  Jan 27–31, 2024
--
-- Output tables:
--   eth_ml.train_baseline_jan_2024  / val_baseline_jan_2024  / test_baseline_jan_2024
--   eth_ml.train_enriched_jan_2024  / val_enriched_jan_2024  / test_enriched_jan_2024
-- =============================================================================

DECLARE train_end TIMESTAMP DEFAULT TIMESTAMP('2024-01-20 23:59:59 UTC');
DECLARE val_end   TIMESTAMP DEFAULT TIMESTAMP('2024-01-26 23:59:59 UTC');

-- ---- Baseline (13 features) ----

CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.train_baseline_jan_2024` AS
SELECT * FROM `project-86010ad2-aca7-4880-9f2.eth_ml.model_features_final_jan_2024`
WHERE observed_timestamp <= train_end;

CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.val_baseline_jan_2024` AS
SELECT * FROM `project-86010ad2-aca7-4880-9f2.eth_ml.model_features_final_jan_2024`
WHERE observed_timestamp > train_end AND observed_timestamp <= val_end;

CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.test_baseline_jan_2024` AS
SELECT * FROM `project-86010ad2-aca7-4880-9f2.eth_ml.model_features_final_jan_2024`
WHERE observed_timestamp > val_end;

-- ---- Enriched schema table (71 feature columns; supervised uses 66) ----

CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.train_enriched_jan_2024` AS
SELECT * FROM `project-86010ad2-aca7-4880-9f2.eth_ml.model_features_v2_jan_2024`
WHERE observed_timestamp <= train_end;

CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.val_enriched_jan_2024` AS
SELECT * FROM `project-86010ad2-aca7-4880-9f2.eth_ml.model_features_v2_jan_2024`
WHERE observed_timestamp > train_end AND observed_timestamp <= val_end;

CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.test_enriched_jan_2024` AS
SELECT * FROM `project-86010ad2-aca7-4880-9f2.eth_ml.model_features_v2_jan_2024`
WHERE observed_timestamp > val_end;
