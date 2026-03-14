EXPORT DATA OPTIONS (
  uri='gs://eth_jan_2024/gru/jan2024/all/*.parquet',
  format='PARQUET',
  compression='SNAPPY',
  overwrite=true
)
AS
SELECT *
FROM `project-86010ad2-aca7-4880-9f2.eth_ml.gru_features_jan_2024`
WHERE observed_timestamp >= TIMESTAMP('2024-01-01 00:00:00+00')
  AND observed_timestamp <  TIMESTAMP('2024-02-01 00:00:00+00')
ORDER BY from_address, observed_timestamp;