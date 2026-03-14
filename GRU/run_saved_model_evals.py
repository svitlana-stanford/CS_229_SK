"""CLI runner for Colab-friendly GRU evaluation workflows."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


def _default_local_export_dir() -> str:
    return "/content/export" if Path("/content").exists() else "./export"


def _default_duckdb_path() -> str:
    return "/content/tx_cache.duckdb" if Path("/content").exists() else "./tx_cache.duckdb"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GRU evaluation pipeline from a saved checkpoint.")
    parser.add_argument("--ckpt-dir", required=True, help="Checkpoint directory containing best_model.pt")
    parser.add_argument("--output-root", required=True, help="Drive/root directory for per-run outputs")
    parser.add_argument("--parquet-dir", required=True, help="Local parquet directory used for materialization")
    parser.add_argument("--gcs-parquet-glob", default=None, help="Optional gs://.../*.parquet glob to sync before materialization")
    parser.add_argument("--export-dir", default=_default_local_export_dir(), help="Local export directory (prefer local SSD on Colab)")
    parser.add_argument("--duckdb-path", default=_default_duckdb_path(), help="DuckDB path for local materialization")
    parser.add_argument("--run-name", default=None, help="Run folder name under output-root")
    parser.add_argument("--device", default=None, help="Torch device override (cuda/cpu/mps)")
    parser.add_argument("--memory-limit", default="8GB", help="DuckDB memory limit for materialization")
    parser.add_argument("--threads", type=int, default=8, help="DuckDB threads for materialization")
    parser.add_argument("--top-k-methods", type=int, default=2000, help="Method vocabulary size for export materialization")
    parser.add_argument("--force-rematerialize", action="store_true", help="Rebuild export arrays even if they already exist")
    parser.add_argument("--force-recompute", action="store_true", help="Ignore reusable test cache and recompute test eval")
    parser.add_argument("--reuse-test-cache", action=argparse.BooleanOptionalAction, default=True, help="Reuse ckpt_dir/eval_cache.* when valid")
    parser.add_argument("--rank-by", choices=["wallet", "band"], default="wallet", help="Ranking score for top-K analysis")
    parser.add_argument("--top-k-tx", type=int, default=500, help="Number of top anomalous transactions to export")
    parser.add_argument("--top-k-wallets", type=int, default=200, help="Number of top anomalous wallets to export")
    parser.add_argument("--ref-max-batches", type=int, default=500, help="Max batches per split for reference-fit normalization")
    parser.add_argument("--af-max-batches", type=int, default=500, help="Max batches for per-class action-family evaluation")
    parser.add_argument("--enable-proxy-audit", action="store_true", help="Run optional BigQuery-backed proxy label audit")
    parser.add_argument("--bq-project", default="project-86010ad2-aca7-4880-9f2", help="BigQuery project for proxy audit")
    parser.add_argument(
        "--bq-table",
        default="project-86010ad2-aca7-4880-9f2.eth_ml.train_jan_2024",
        help="BigQuery table for proxy audit",
    )
    return parser.parse_args()


def init_run_paths(output_root: str, run_name: str | None, ckpt_dir: str) -> Dict[str, Path]:
    from eval_pipeline import ensure_dir

    if run_name is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        run_name = f"{Path(ckpt_dir).name}_{timestamp}"
    run_dir = ensure_dir(Path(output_root) / run_name)
    artifacts_dir = ensure_dir(run_dir / "artifacts")
    figures_dir = ensure_dir(run_dir / "figures")
    return {
        "run_dir": run_dir,
        "artifacts_dir": artifacts_dir,
        "figures_dir": figures_dir,
        "config_json": run_dir / "config.json",
        "summary_json": run_dir / "summary.json",
        "summary_md": run_dir / "summary.md",
        "outputs_txt": run_dir / "outputs.txt",
    }


def render_summary_markdown(summary: Dict[str, Any]) -> str:
    from eval_pipeline import json_ready

    lines = [
        f"# {summary['run_name']}",
        "",
        "## Config",
        "```json",
        json.dumps(json_ready(summary["config"]), indent=2, sort_keys=True),
        "```",
        "",
    ]
    for stage_name, stage_data in summary["stages"].items():
        lines.append(f"## {stage_name}")
        lines.append(f"- status: `{stage_data.get('status', 'unknown')}`")
        if "artifact" in stage_data:
            lines.append(f"- artifact: `{stage_data['artifact']}`")
        lines.append("```json")
        lines.append(json.dumps(json_ready(stage_data.get("summary", {})), indent=2, sort_keys=True))
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def write_summary_files(paths: Dict[str, Path], summary: Dict[str, Any]) -> None:
    from eval_pipeline import write_json

    write_json(paths["summary_json"], summary)
    markdown = render_summary_markdown(summary)
    paths["summary_md"].write_text(markdown)
    paths["outputs_txt"].write_text(markdown)


def record_stage(summary: Dict[str, Any], paths: Dict[str, Path], stage_name: str, stage_summary: Dict[str, Any], artifact: str | None = None, status: str = "ok") -> None:
    from eval_pipeline import json_ready

    summary["stages"][stage_name] = {
        "status": status,
        "artifact": artifact,
        "summary": json_ready(stage_summary),
    }
    write_summary_files(paths, summary)


def main() -> None:
    args = parse_args()
    from eval_pipeline import (
        build_test_bundle,
        compute_activity_band_scores,
        compute_cadence_summary,
        compute_train_val_warmstart,
        compute_wallet_composite,
        fit_reference_normalization,
        load_model_artifacts,
        load_or_compute_test_eval,
        materialize_export_if_needed,
        plot_anomaly_distributions,
        plot_split_diagnostics,
        run_action_family_analysis,
        run_heavy_sender_audit,
        run_marginal_baseline_analysis,
        run_proxy_label_audit,
        run_topk_analysis,
        save_numpy,
        write_dataframe,
        write_json,
    )

    run_paths = init_run_paths(args.output_root, args.run_name, args.ckpt_dir)
    summary: Dict[str, Any] = {
        "run_name": run_paths["run_dir"].name,
        "config": vars(args),
        "stages": {},
    }

    materialization = materialize_export_if_needed(
        parquet_dir=args.parquet_dir,
        export_dir=args.export_dir,
        duckdb_path=args.duckdb_path,
        top_k_methods=args.top_k_methods,
        memory_limit=args.memory_limit,
        threads=args.threads,
        force_rematerialize=args.force_rematerialize,
        gcs_parquet_glob=args.gcs_parquet_glob,
    )
    write_json(run_paths["artifacts_dir"] / "materialization.json", materialization)
    record_stage(summary, run_paths, "materialization", materialization, artifact="artifacts/materialization.json")

    loaded = load_model_artifacts(args.export_dir, args.ckpt_dir, device=args.device)
    config_payload = {
        "args": vars(args),
        "checkpoint_epoch": int(loaded.checkpoint.get("epoch", -1)) + 1 if "epoch" in loaded.checkpoint else None,
        "checkpoint_val_loss": float(loaded.checkpoint.get("val_loss", float("nan"))),
        "checkpoint_val_af_acc": float(loaded.checkpoint.get("val_af_acc", float("nan"))),
        "head_temperatures": loaded.head_temperatures,
        "device": loaded.cfg.device,
    }
    write_json(run_paths["config_json"], config_payload)
    record_stage(summary, run_paths, "checkpoint_load", config_payload, artifact="config.json")

    bundle = build_test_bundle(loaded)
    test_eval = load_or_compute_test_eval(
        loaded,
        bundle.test_seq_loader,
        reuse_test_cache=args.reuse_test_cache,
        force_recompute=args.force_recompute,
    )
    test_eval_summary = {
        "test_loss": float(test_eval.test_loss),
        "heads": test_eval.heads,
        "diag": test_eval.diag,
        "n_targets": int(test_eval.n_targets),
        "loaded_from_cache": bool(test_eval.loaded_from_cache),
        "cache_status": test_eval.cache_status,
        "cache_path": test_eval.cache_path,
        "cache_meta_path": test_eval.cache_meta_path,
    }
    write_json(run_paths["artifacts_dir"] / "test_eval_summary.json", test_eval_summary)
    write_json(
        run_paths["artifacts_dir"] / "test_cache_reference.json",
        {"cache_path": test_eval.cache_path, "cache_meta_path": test_eval.cache_meta_path},
    )
    record_stage(summary, run_paths, "test_eval", test_eval_summary, artifact="artifacts/test_eval_summary.json")

    anomaly_summary = plot_anomaly_distributions(
        test_eval,
        run_paths["figures_dir"] / "anomaly_distributions.png",
    )
    write_json(run_paths["artifacts_dir"] / "anomaly_distributions.json", anomaly_summary)
    record_stage(summary, run_paths, "anomaly_distributions", anomaly_summary, artifact="artifacts/anomaly_distributions.json")

    marginal_summary = run_marginal_baseline_analysis(
        args.export_dir,
        bundle.test_seq_loader,
        test_eval,
        run_paths["figures_dir"] / "marginal_baseline_comparison.png",
    )
    write_json(run_paths["artifacts_dir"] / "marginal_baseline.json", marginal_summary)
    record_stage(summary, run_paths, "marginal_baseline", marginal_summary, artifact="artifacts/marginal_baseline.json")

    reference_norm = fit_reference_normalization(
        loaded,
        test_eval,
        args.duckdb_path,
        max_batches_per_split=args.ref_max_batches,
        figure_path=run_paths["figures_dir"] / "zscore_comparison.png",
    )
    write_json(run_paths["artifacts_dir"] / "zscore_norm_params.json", reference_norm["component_stats"])
    write_json(
        run_paths["artifacts_dir"] / "ref_band_stats.json",
        {label: {"median": float(values[0]), "mad_std": float(values[1])} for label, values in reference_norm["ref_band_stats"].items()},
    )
    write_json(run_paths["artifacts_dir"] / "reference_normalization.json", reference_norm["summary"])
    record_stage(summary, run_paths, "reference_normalization", reference_norm["summary"], artifact="artifacts/reference_normalization.json")

    activity_band = compute_activity_band_scores(args.duckdb_path, test_eval.composite)
    write_json(run_paths["artifacts_dir"] / "activity_band_scores.json", activity_band["summary"])
    record_stage(summary, run_paths, "activity_band_scores", activity_band["summary"], artifact="artifacts/activity_band_scores.json")

    warmstart = compute_train_val_warmstart(
        loaded,
        reference_norm,
        args.duckdb_path,
        bundle.test_ds,
    )
    write_json(run_paths["artifacts_dir"] / "warmstart_summary.json", warmstart["summary"])
    write_json(
        run_paths["artifacts_dir"] / "split_metrics.json",
        {
            "train": warmstart["train_metrics"],
            "val": warmstart["val_metrics"],
            "test": {
                "loss": float(test_eval.test_loss),
                "heads": test_eval.heads,
                "diag": test_eval.diag,
                "n_targets": int(test_eval.n_targets),
            },
        },
    )
    record_stage(summary, run_paths, "warmstart", warmstart["summary"], artifact="artifacts/warmstart_summary.json")

    wallet_scores = compute_wallet_composite(
        reference_norm["z_composite"],
        activity_band["band_idx"],
        reference_norm["ref_band_stats"],
        warmstart["warm_states"],
        warmstart["test_wallet_ids"],
        bundle.test_ds,
    )
    write_json(run_paths["artifacts_dir"] / "wallet_composite_summary.json", wallet_scores["summary"])
    record_stage(summary, run_paths, "wallet_composite", wallet_scores["summary"], artifact="artifacts/wallet_composite_summary.json")

    cadence = compute_cadence_summary(bundle.test_ds, activity_band["band_idx"])
    write_json(run_paths["artifacts_dir"] / "cadence_summary.json", cadence["summary"])
    record_stage(summary, run_paths, "cadence", cadence["summary"], artifact="artifacts/cadence_summary.json")

    save_numpy(
        run_paths["artifacts_dir"] / "test_rank_scores.npz",
        composite=test_eval.composite.astype(np.float32),
        band_composite=activity_band["band_composite"],
        wallet_composite=wallet_scores["wallet_composite"],
        sender_tx_count_so_far=activity_band["sender_tx"].astype(np.int64),
        band_idx=activity_band["band_idx"].astype(np.int16),
        cadence_subscore=cadence["cadence_subscore"],
    )

    split_diag = plot_split_diagnostics(
        warmstart["train_metrics"],
        warmstart["val_metrics"],
        test_eval,
        run_paths["figures_dir"] / "split_diagnostics.png",
    )
    write_json(run_paths["artifacts_dir"] / "split_diagnostics.json", split_diag)
    record_stage(summary, run_paths, "split_diagnostics", split_diag, artifact="artifacts/split_diagnostics.json")

    topk = run_topk_analysis(
        args.duckdb_path,
        bundle.test_ds,
        test_eval.composite,
        activity_band["band_composite"],
        wallet_scores["wallet_composite"],
        test_eval.all_components,
        cadence["cadence_subscore"],
        top_k_tx=args.top_k_tx,
        top_k_wallets=args.top_k_wallets,
        rank_by=args.rank_by,
        tx_figure_path=run_paths["figures_dir"] / "topk_anomaly_retrieval.png",
        wallet_figure_path=run_paths["figures_dir"] / "topk_wallet_ranking.png",
    )
    write_dataframe(run_paths["artifacts_dir"] / "topk_anomalous_transactions.csv", topk["topk_detail"])
    write_dataframe(run_paths["artifacts_dir"] / "topk_wallets.csv", topk["wallet_summary_df"])
    write_dataframe(run_paths["artifacts_dir"] / "topk_wallet_transactions.csv", topk["wallet_tx_df"])
    write_json(run_paths["artifacts_dir"] / "topk_summary.json", topk["summary"])
    record_stage(summary, run_paths, "topk", topk["summary"], artifact="artifacts/topk_summary.json")

    heavy_sender = run_heavy_sender_audit(
        args.duckdb_path,
        topk["topk_detail"],
        top_k_tx=args.top_k_tx,
        rank_by=args.rank_by,
        figure_path=run_paths["figures_dir"] / "topk_heavy_sender_audit.png",
    )
    write_dataframe(run_paths["artifacts_dir"] / "topk_heavy_sender_audit.csv", heavy_sender["topk_audit"])
    write_dataframe(run_paths["artifacts_dir"] / "topk_heavy_sender_band_summary.csv", heavy_sender["band_summary"])
    write_dataframe(run_paths["artifacts_dir"] / "topk_heavy_sender_threshold_summary.csv", heavy_sender["threshold_summary"])
    write_json(run_paths["artifacts_dir"] / "topk_heavy_sender_audit.json", heavy_sender["summary"])
    record_stage(summary, run_paths, "heavy_sender_audit", heavy_sender["summary"], artifact="artifacts/topk_heavy_sender_audit.json")

    action_family = run_action_family_analysis(
        loaded,
        bundle.test_seq_loader,
        max_batches=args.af_max_batches,
        table_path=run_paths["artifacts_dir"] / "action_family_per_class.csv",
        confusion_path=run_paths["artifacts_dir"] / "action_family_confusion.npy",
        figure_path=run_paths["figures_dir"] / "action_family_confusion_matrix.png",
    )
    write_json(run_paths["artifacts_dir"] / "action_family_summary.json", action_family["summary"])
    record_stage(summary, run_paths, "action_family", action_family["summary"], artifact="artifacts/action_family_summary.json")

    if args.enable_proxy_audit:
        proxy_audit = run_proxy_label_audit(
            args.bq_project,
            args.bq_table,
            args.duckdb_path,
            bundle.test_ds,
            test_eval.composite,
            activity_band["band_composite"],
            test_eval.all_components,
            run_paths["figures_dir"] / "proxy_label_agreement.png",
        )
        write_dataframe(run_paths["artifacts_dir"] / "proxy_label_wallets.csv", proxy_audit["labels"])
        write_json(run_paths["artifacts_dir"] / "proxy_label_agreement.json", proxy_audit["summary"])
        record_stage(summary, run_paths, "proxy_label_audit", proxy_audit["summary"], artifact="artifacts/proxy_label_agreement.json")
    else:
        record_stage(summary, run_paths, "proxy_label_audit", {"enabled": False}, status="skipped")

    summary["completed_at"] = time.time()
    write_summary_files(run_paths, summary)
    log.info("Run outputs written to %s", run_paths["run_dir"])


if __name__ == "__main__":
    main()
