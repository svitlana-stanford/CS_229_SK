"""Upload OFAC addresses CSV to BigQuery.

Loads the extracted OFAC Ethereum addresses into the eth_ml.ofac table,
which is consumed by the SQL labeling pipeline (Stage 2.01).

Usage:
    python scripts/ofac/upload.py \
        --csv_path data/ofac_eth_addresses.csv

Set GCP_PROJECT_ID env var or pass --project_id.
"""

import argparse
import logging
import os

from google.cloud import bigquery

logger = logging.getLogger(__name__)


def upload_to_bq(csv_path, table_id, project_id):
    """Load OFAC addresses CSV into BigQuery table (overwrite).

    Args:
        csv_path: Path to the OFAC CSV file.
        table_id: Fully-qualified BQ table ID (project.dataset.table).
        project_id: GCP project ID.
    """
    client = bigquery.Client(project=project_id)
    job_config = bigquery.LoadJobConfig(
        source_format=bigquery.SourceFormat.CSV,
        skip_leading_rows=1,
        write_disposition="WRITE_TRUNCATE",
        schema=[
            bigquery.SchemaField("address", "STRING"),
            bigquery.SchemaField("address_raw", "STRING"),
            bigquery.SchemaField("is_primary", "BOOL"),
            bigquery.SchemaField("source", "STRING"),
        ],
    )
    with open(csv_path, "rb") as f:
        job = client.load_table_from_file(f, table_id, job_config=job_config)
    job.result()  # wait for completion
    logger.info("Uploaded %d rows to %s", job.output_rows, table_id)


def main():
    parser = argparse.ArgumentParser(
        description="Upload OFAC addresses CSV to BigQuery"
    )
    parser.add_argument(
        "--csv_path", required=True,
        help="Path to OFAC addresses CSV",
    )
    parser.add_argument(
        "--dataset", default="eth_ml",
        help="BigQuery dataset name (default: eth_ml)",
    )
    parser.add_argument(
        "--table_id",
        default=None,
        help="Fully-qualified BigQuery table ID (default: <project_id>.<dataset>.ofac)",
    )
    parser.add_argument(
        "--project_id",
        default=os.environ.get("GCP_PROJECT_ID"),
        help="GCP project ID (default: GCP_PROJECT_ID env var)",
    )
    args = parser.parse_args()

    if not args.project_id:
        parser.error("--project_id is required (or set GCP_PROJECT_ID env var)")
    if not args.table_id:
        args.table_id = f"{args.project_id}.{args.dataset}.ofac"

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    upload_to_bq(args.csv_path, args.table_id, args.project_id)


if __name__ == "__main__":
    main()
