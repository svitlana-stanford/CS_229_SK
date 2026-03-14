# SQL Data Pipeline

BigQuery pipeline processing **36M Ethereum transactions** (Jan 2024) through extraction, labeling, feature engineering, and export. Orchestrated via Dataform.

## Output Tables

| Table | Features | Consumer |
|-------|----------|----------|
| `model_features_final_jan_2024` | 13 schema cols / 12 supervised baseline features | Supervised baseline |
| `model_features_v2_jan_2024` | 71 schema cols / 66 supervised enriched features | Supervised enriched + GRU export source |
| `gru_features_jan_2024` | slim + padding-safe | GRU sequence model |
| `{train,val,test}_baseline_jan_2024` | Pre-split baseline | Supervised training |
| `{train,val,test}_enriched_jan_2024` | Pre-split enriched | Supervised training |

## Structure

```
definitions/       .sqlx files for Dataform (manages execution DAG)
queries/           .sql originals (same stage structure, manual execution)
scripts/ofac/      OFAC address extraction + BQ upload
data/              Reference outputs (ofac_eth_addresses.csv)
docs/              Lineage, catalog, per-stage docs
```

## Setup

```bash
# Install script dependencies
pip install -r scripts/requirements.txt

# Configure project (or pass --project_id to scripts)
cp .env.example .env  # edit with your GCP project ID
source .env
```

## Pipeline Stages

**Pre-pipeline**: Extract OFAC addresses and upload to BQ
```bash
python scripts/ofac/extract.py --xml_path /path/to/SDN_ENHANCED.XML --output_csv data/ofac_eth_addresses.csv
python scripts/ofac/upload.py --csv_path data/ofac_eth_addresses.csv
```

**Stage 0** — Reference tables (selector → action family mapping, 171 selectors → 17 families)
**Stage 1** — Extract 36M raw transactions, split initiation vs outcome fields
**Stage 2** — Label: OFAC (55 tx) + behavioral anomaly (452K tx)
**Stage 3** — Feature engineering: baseline schema (13 cols; supervised uses 12) + enriched schema (71 cols; supervised uses 66 across 14 groups)
**Stage 4** — GRU slim export + Parquet to GCS + temporal train/val/test splits

Run via Dataform (auto-resolves dependencies) or execute `queries/` in stage order.

## Validation

| Query | Checks |
|-------|--------|
| `validation/ofac_label_check.sql` | OFAC label count = 55 |
| `validation/label_distribution.sql` | Final label distribution |
| `validation/behavioral_label_pct.sql` | Behavioral label percentages |

## External Dependencies

- `bigquery-public-data.crypto_ethereum.transactions` — raw blockchain data
- `eth_ml.ofac` — OFAC sanctioned addresses (via `scripts/ofac/`)

See [docs/catalog.md](docs/catalog.md) for full query catalog and [docs/lineage.md](docs/lineage.md) for the dependency DAG.
