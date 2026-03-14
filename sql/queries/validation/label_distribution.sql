SELECT
  label_source_final,
  COUNT(*) AS count
FROM `project-86010ad2-aca7-4880-9f2.eth_ml.train_jan_2024`
GROUP BY label_source_final
ORDER BY count DESC;