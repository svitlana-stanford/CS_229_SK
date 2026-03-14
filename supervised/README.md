# Supervised Learning Experiments

Parameterized experiment framework for Ethereum transaction anomaly detection.
Supports logistic regression and XGBoost with multiple feature sets, time-aware
cross-validation, hyperparameter tuning, feature ablation, and threshold analysis.

## Input Data

All data lives in BigQuery (`eth_ml` dataset):

| Table | Feature Set | Description |
|-------|-------------|-------------|
| `model_features_final_jan_2024` | baseline | Intent, nonce, temporal, method frequency |
| `model_features_v2_jan_2024` | enriched | Baseline + LAG windows, rolling stats, destination familiarity, approvals |

Feature sets defined in `trainer/data.py` (`FEATURES_BASELINE`, `FEATURES_ENRICHED`, `FEATURES_PRUNED`).

Pre-split tables are also available (created by `sql/queries/4_export/03_temporal_splits.sql`):

| Split | Baseline Table | Enriched Table |
|-------|----------------|----------------|
| Train (Jan 1–20) | `train_baseline_jan_2024` | `train_enriched_jan_2024` |
| Val (Jan 21–26) | `val_baseline_jan_2024` | `val_enriched_jan_2024` |
| Test (Jan 27–31) | `test_baseline_jan_2024` | `test_enriched_jan_2024` |

## Models

| Model | Feature Set | Description |
|-------|-------------|-------------|
| Logistic Regression | baseline | Linear baseline with balanced class weights, SAGA solver |
| XGBoost Baseline | baseline | Default hyperparameters, auto-weighted for class imbalance |
| XGBoost Enriched | enriched | Same hyperparams, expanded features |
| XGBoost Tuned | enriched | Best config from hyperparameter search |
| XGBoost Pruned | pruned | Tuned config, ablation-pruned feature set |

### Logistic Regression Preprocessing

The logistic regression model uses a `sklearn.pipeline.Pipeline` with:
- **Numeric features**: `StandardScaler(with_mean=False)` to scale features without destroying sparse structure
- **Categorical features** (`transaction_type`, `day_of_week`, `hour_of_day` in the baseline feature set): `OneHotEncoder` to avoid imposing ordinal relationships on nominal or cyclical buckets
- Sparse output throughout to reduce memory on 36M rows
- float32 data types for memory efficiency

## Experiments

```
python -m trainer.task --experiment <name> [options]
```

| Experiment | Description |
|------------|-------------|
| `train` | Train single model, evaluate on val/test |
| `tuning` | Randomized hyperparameter search with temporal CV |
| `ablation` | Feature group ablation (14 semantic groups) |
| `threshold` | Operating point analysis, precision-recall tradeoffs |

### Common CLI Args

| Arg | Default | Description |
|-----|---------|-------------|
| `--model_type` | `xgb` | `logistic` or `xgb` |
| `--feature_set` | `baseline` | `baseline`, `enriched`, or `pruned` |
| `--config` | None | JSON config with hyperparameter overrides |
| `--train_table` | (required) | BQ table(s) for training |
| `--val_table` | None | BQ table for validation (required for train/threshold with pre-split tables) |
| `--test_table` | None | BQ table for test (required for train/threshold with pre-split tables) |
| `--project_id` | `project-86010ad2-aca7-4880-9f2` | GCP project |
| `--results_dir` | `./results` | Output directory or GCS URI |
| `--n_folds` | 3 | CV folds |
| `--n_iter` | 50 | Tuning iterations |
| `--seed` | 42 | Random seed |

### Example: XGBoost Baseline

```bash
python -m trainer.task \
    --experiment train \
    --model_type xgb \
    --feature_set baseline \
    --config configs/xgb_baseline.json \
    --train_table project-86010ad2-aca7-4880-9f2.eth_ml.model_features_final_jan_2024 \
    --results_dir ./results/xgb_baseline
```

## Running on Vertex AI (Full Scale)

### Using the Python SDK (recommended)

Use `notebooks/run_vertex_ai_training.ipynb` to submit jobs via the Vertex AI Python SDK.
The notebook handles authentication, package building, and job submission for all experiments.

### Using gcloud CLI

```bash
gcloud ai custom-jobs create \
  --region=us-central1 \
  --display-name="xgb-baseline-train" \
  --worker-pool-spec=machine-type=n1-standard-8,replica-count=1,executor-image-uri=us-docker.pkg.dev/vertex-ai/training/xgboost-cpu.2-1:latest,local-package-path=./supervised,python-module=trainer.task \
  -- \
  --experiment train \
  --model_type xgb \
  --feature_set baseline \
  --train_table project-86010ad2-aca7-4880-9f2.eth_ml.train_baseline_jan_2024 \
  --val_table project-86010ad2-aca7-4880-9f2.eth_ml.val_baseline_jan_2024 \
  --test_table project-86010ad2-aca7-4880-9f2.eth_ml.test_baseline_jan_2024 \
  --results_dir gs://eth_ml/supervised/xgb/baseline/train
```

When `--val_table` and `--test_table` are omitted, the code loads the single
table and splits temporally (train: Jan 1–20, val: Jan 21–26, test: Jan 27–31).

### Machine Types

| Job | Recommended | Notes |
|-----|-------------|-------|
| Logistic baseline | `n1-standard-8` (30 GB) | ~6.5 GB peak RAM with float32 |
| XGBoost baseline | `n1-standard-8` (30 GB) | 12 features, moderate memory |
| XGBoost enriched | `n1-highmem-8` (52 GB) | 66 features, higher memory for XGBoost internals |

### GCS Results Layout

Results are stored in `gs://eth_ml/supervised/` following the pattern
`{model_type}/{feature_set}/{experiment}/`:

```
gs://eth_ml/
  supervised/
    xgb/
      baseline/
        train/            # single model train + eval
      enriched/
        train/
        tuning/           # randomized hyperparameter search
        ablation/         # feature group ablation
      tuned/
        train/            # retrain with best params from tuning
      pruned/
        train/            # retrain with ablation-pruned features
        threshold/        # operating point analysis
    logistic/
      baseline/
        train/
```

Each directory contains `config.json`, `metrics.json`, `model.joblib` (for train),
and plots as produced by the experiment.

### Local Results

Results can be downloaded from GCS to `supervised/results/` using the last cell in
`notebooks/run_vertex_ai_training.ipynb`. The local layout mirrors GCS:

```
supervised/results/
  logistic/baseline/train/     # metrics.json, model.joblib, feature_importance.png, config.json
  xgb/baseline/train/
  xgb/enriched/train/
  xgb/enriched/tuning/         # tuning_results.json, xgb_tuned.json, config.json
  xgb/enriched/ablation/       # ablation_results.json, config.json
  xgb/tuned/train/
  xgb/pruned/train/
  xgb/pruned/threshold/        # threshold_results.json, threshold_tradeoff.png, config.json
```

## Running in Colab

Use `notebooks/run_experiments.ipynb`:
1. Authenticate with Google Cloud
2. Clone this repo into the Colab runtime
3. Mount Drive for persistent results
4. Run experiments interactively

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `notebooks/run_vertex_ai_training.ipynb` | Submit full-scale training jobs to Vertex AI |
| `notebooks/run_experiments.ipynb` | Interactive experiments in Colab |
| `notebooks/analysis.ipynb` | Load results and generate report figures |

## Temporal Split

Default chronological split (matching GRU pipeline):
- **Train**: Jan 1–20, 2024
- **Validation**: Jan 21–26, 2024
- **Test**: Jan 27–31, 2024

CV uses expanding windows: training always starts from Jan 1 and expands forward.

## Reproducibility

- Fixed random seed (default: 42)
- Pinned dependencies in `requirements.txt` and `setup.py`
- All configs saved as JSON alongside results
- No random splits — temporal only
- float32 data types for consistent numerical behavior
