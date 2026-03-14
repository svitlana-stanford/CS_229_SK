# Pipeline Lineage

## Dependency Graph

```
bigquery-public-data.crypto_ethereum.transactions
│
└── [1_extract/01] tx_jan_2024
    │
    ├── [1_extract/02] tx_jan_2024_base
    │   │
    │   ├── [2_label/01] labels_ofac_jan_2024
    │   │       └── also reads: [EXTERNAL] ofac
    │   │
    │   ├── [2_label/02] heavy_senders_jan_2024
    │   │
    │   ├── [2_label/03] sender_minute_jan_2024
    │   │       │
    │   │       └── [2_label/04] sender_minute_rolling_5m_jan_2024
    │   │
    │   ├── [2_label/05] behavior_thresholds_jan_2024_tx
    │   │       └── also reads: rolling_5m + heavy_senders
    │   │
    │   ├── [2_label/06] labels_behavioral_jan_2024
    │   │       └── also reads: rolling_5m + heavy_senders + thresholds
    │   │
    │   └── [2_label/07] train_jan_2024
    │           └── also reads: labels_ofac + labels_behavioral
    │           │
    │           └── [3_features/01] features_initiation_jan_2024
    │                   │
    │                   ├── [3_features/02] method_id_frequency_jan_2024
    │                   │
    │                   ├── [3_features/03] model_features_final_jan_2024  ← Stage A baseline schema (13 cols; supervised baseline uses 12)
    │                   │       └── also reads: method_id_frequency
    │                   │       │
    │                   │       └── [4_export/03] train/val/test_baseline_jan_2024  ← temporal splits
    │                   │
    │                   └── [3_features/04] model_features_v2_jan_2024  ← XGBoost LAG trains here
    │                           └── also reads: method_id_frequency, selector_action_family, selector_action_family_semibroad_v2
    │                           │
    │                           ├── [4_export/01] gru_features_jan_2024  ← GRU trains here
    │                           │       │
    │                           │       └── [4_export/02] EXPORT → gs://eth_jan_2024/gru/
    │                           │
    │                           └── [4_export/03] train/val/test_enriched_jan_2024  ← temporal splits
    │
    └── [1_extract/03] tx_jan_2024_outcomes  ← orphan (not consumed by downstream SQL)
```

## External Dependencies

| Table | Type | Description |
|-------|------|-------------|
| `bigquery-public-data.crypto_ethereum.transactions` | Public dataset | Source of all raw Ethereum transaction data |
| `eth_ml.ofac` | Seed / External | OFAC SDN sanctioned Ethereum addresses. Extracted via `scripts/ofac/extract.py`, uploaded via `scripts/ofac/upload.py`. |

## Notes

- **Orphan table**: `tx_jan_2024_outcomes` (Stage 1.03) is created but not referenced by any downstream SQL. It may be used in Python model evaluation or future pipeline stages.
- **Versioned semibroad reference**: `eth_ml.selector_action_family_semibroad_v2` is now consumed by `04_model_features_v2_lag.sql` to populate `action_family_semibroad_id`. The active v2 remap uses 6 classes by folding `portfolio_ops -> unknown_opaque` and `bridge_crosschain -> meta_execution`. The GRU export then uses that semibroad field as its `action_family_id` while the canonical 17-family `action_family_id` remains available in `model_features_v2_jan_2024`.
- **Causal design**: All feature engineering queries use only prior-transaction information (LAG, preceding window frames) to prevent data leakage.
- **Infrastructure exclusion**: Heavy senders (≥5,000 tx/month) are excluded from behavioral anomaly labeling but remain in the training dataset for realism.
