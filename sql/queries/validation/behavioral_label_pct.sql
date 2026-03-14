SELECT
  behavioral_label_source,
  COUNT(*) AS count,
  ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 4) AS percentage
FROM `project-86010ad2-aca7-4880-9f2.eth_ml.train_jan_2024`
GROUP BY behavioral_label_source
ORDER BY count DESC;