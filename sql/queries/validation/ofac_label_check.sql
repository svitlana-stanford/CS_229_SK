SELECT label_ofac, COUNT(*) as count
FROM `project-86010ad2-aca7-4880-9f2.eth_ml.labels_ofac_jan_2024`
GROUP BY label_ofac
ORDER BY label_ofac DESC;