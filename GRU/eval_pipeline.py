"""Reusable utilities for scripted GRU evaluation runs.

This module lifts the heavy notebook logic into importable functions so
`run_saved_model_evals.py` can orchestrate end-to-end Colab runs while reusing
the notebook-style shared test cache in `ckpt_dir`.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import duckdb
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from calibrate import aggregate_wallet_scores, compute_cadence_subscore
from evaluate import (
    compute_anomaly_components,
    compute_marginal_baseline,
    compute_marginal_stats,
    evaluate_action_family_per_class,
    evaluate_and_score,
)
from materialize_export import (
    _save_method_map,
    build_tail_mask,
    build_topk_mapping,
    compute_cont_stats,
    export_split,
    materialize,
)
from model import AF_SEMIBROAD_NAMES, ALL_CONT_COLS, Config, GRUBehaviorModel, LossComputer, set_seed
from train import ArrayGRUDataset, SequentialEvalDataset, collate_fn

log = logging.getLogger(__name__)

SCORE_KEYS = ["action_family_nll", "dest_error", "spender_error", "tx_profile_error"]
BAND_EDGES = [0, 10, 100, 1000, 5000, 10000, 25000, 50000, np.iinfo(np.int64).max]
BAND_LABELS = ["0-9", "10-99", "100-999", "1k-4.9k", "5k-10k", "10k-25k", "25k-50k", "50k+"]
STD_FLOOR = 0.1
ACTION_FAMILY_NAMES_SHIFTED = {raw_id + 1: name for raw_id, name in AF_SEMIBROAD_NAMES.items()}


@dataclass
class LoadedModelArtifacts:
    cfg: Config
    checkpoint: Dict[str, Any]
    model: GRUBehaviorModel
    loss_computer: LossComputer
    cont_mean: np.ndarray
    cont_std: np.ndarray
    cat_maxima: Dict[str, int]
    n_method_classes: int
    head_temperatures: Dict[str, float]


@dataclass
class DatasetBundle:
    test_seq_ds: SequentialEvalDataset
    test_seq_loader: DataLoader
    test_ds: ArrayGRUDataset


@dataclass
class TestEvalResult:
    test_loss: float
    heads: Dict[str, float]
    diag: Dict[str, float]
    all_components: Dict[str, np.ndarray]
    composite: np.ndarray
    n_targets: int
    loaded_from_cache: bool
    cache_status: str
    cache_path: str
    cache_meta_path: str


def json_ready(value: Any) -> Any:
    """Convert numpy/pandas objects into JSON-serializable builtins."""
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: Path | str, data: Dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(json_ready(data), indent=2, sort_keys=True))


def write_dataframe(path: Path | str, frame: pd.DataFrame) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    frame.to_csv(path, index=False)


def save_numpy(path: Path | str, **arrays: np.ndarray) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    np.savez_compressed(path, **arrays)


def default_local_export_dir() -> str:
    return "/content/export" if Path("/content").exists() else "./export"


def default_duckdb_path() -> str:
    return "/content/tx_cache.duckdb" if Path("/content").exists() else "./tx_cache.duckdb"


def run_gsutil_copy(gcs_glob: str, parquet_dir: str) -> None:
    ensure_dir(parquet_dir)
    cmd = f"gsutil -m cp {gcs_glob} {parquet_dir.rstrip('/')}/"
    log.info("Downloading parquet via: %s", cmd)
    subprocess.run(cmd, shell=True, check=True)


def export_layout_exists(export_dir: str) -> bool:
    stats_files = ["cont_mean.npy", "cont_std.npy", "cat_maxima.json"]
    split_files = ["disc.npy", "cont.npy", "eligible.npy", "offsets.npy", "eligible_wallet_offsets.npy"]
    stats_dir = Path(export_dir) / "stats"
    if not all((stats_dir / name).exists() for name in stats_files):
        return False
    for split in ["train", "val", "test"]:
        split_dir = Path(export_dir) / split
        if not all((split_dir / name).exists() for name in split_files):
            return False
    return True


def materialize_export_if_needed(
    parquet_dir: str,
    export_dir: str,
    duckdb_path: str,
    top_k_methods: int,
    memory_limit: str,
    threads: int,
    force_rematerialize: bool = False,
    gcs_parquet_glob: Optional[str] = None,
) -> Dict[str, Any]:
    """Build export arrays locally unless they already exist."""
    if gcs_parquet_glob:
        run_gsutil_copy(gcs_parquet_glob, parquet_dir)

    export_path = Path(export_dir)
    duckdb_file = Path(duckdb_path)
    if force_rematerialize:
        if export_path.exists():
            shutil.rmtree(export_path)
        if duckdb_file.exists():
            duckdb_file.unlink()

    if export_layout_exists(export_dir):
        log.info("Reusing existing export at %s", export_dir)
        return {
            "materialized": False,
            "export_dir": export_dir,
            "duckdb_path": duckdb_path,
            "status": "reused_existing_export",
        }

    if export_path.exists():
        shutil.rmtree(export_path)
        ensure_dir(export_path)

    parquet_glob = os.path.join(parquet_dir, "*.parquet")
    if not list(Path(parquet_dir).glob("*.parquet")):
        raise FileNotFoundError(
            f"No parquet files found under {parquet_dir}. "
            "Provide --parquet-dir with local files or --gcs-parquet-glob for download."
        )

    ensure_dir(export_dir)
    ensure_dir(Path(duckdb_path).parent)

    con = duckdb.connect(duckdb_path)
    con.execute(f"PRAGMA memory_limit='{memory_limit}';")
    con.execute(f"PRAGMA threads={threads};")
    tmp_dir = Path(duckdb_path).parent / "duckdb_tmp"
    ensure_dir(tmp_dir)
    con.execute(f"PRAGMA temp_directory='{tmp_dir}';")
    con.execute("SET preserve_insertion_order=false;")
    con.execute("SET max_temp_directory_size='50GiB';")

    log.info("Materializing export to %s", export_dir)
    materialize(con, parquet_glob, heavy_sender_threshold=0)
    cont_mean, cont_std = compute_cont_stats(con)
    topk_ids, method_map, compact_freq = build_topk_mapping(con, top_k_methods)
    tail_mask = build_tail_mask(compact_freq, top_k_methods)

    stats_dir = ensure_dir(Path(export_dir) / "stats")
    np.save(stats_dir / "cont_mean.npy", cont_mean)
    np.save(stats_dir / "cont_std.npy", cont_std)
    _save_method_map(str(stats_dir / "method_map.json"), method_map)
    np.save(stats_dir / "topk_methods.npy", topk_ids)
    np.save(stats_dir / "compact_freq.npy", compact_freq)
    np.save(stats_dir / "tail_topk_mask.npy", tail_mask)

    all_disc = []
    for split_id, split_name in [(0, "train"), (1, "val"), (2, "test")]:
        all_disc.append(export_split(con, split_id, split_name, export_dir, tail_mask, top_k_methods))

    combined_disc = np.concatenate(all_disc, axis=0)
    cat_maxima_model = {
        "max_txtype": int(combined_disc[:, 1].max()),
        "max_hod": int(combined_disc[:, 2].max()),
        "max_dow": int(combined_disc[:, 3].max()),
        "max_action_family": int(combined_disc[:, 4].max()),
    }
    write_json(stats_dir / "cat_maxima.json", cat_maxima_model)
    con.close()

    return {
        "materialized": True,
        "export_dir": export_dir,
        "duckdb_path": duckdb_path,
        "status": "materialized_export",
        "top_k_methods": top_k_methods,
        "oov_fraction": float(compact_freq[top_k_methods + 1] / compact_freq.sum()),
    }


def load_model_artifacts(export_dir: str, ckpt_dir: str, device: Optional[str] = None) -> LoadedModelArtifacts:
    cfg = Config(export_dir=export_dir)
    cfg.ckpt_dir = ckpt_dir
    if device:
        cfg.device = device
    set_seed(cfg.seed)

    stats_dir = Path(export_dir) / "stats"
    cont_mean = np.load(stats_dir / "cont_mean.npy")
    cont_std = np.load(stats_dir / "cont_std.npy")
    cat_maxima = json.loads((stats_dir / "cat_maxima.json").read_text())

    checkpoint_path = Path(ckpt_dir) / "best_model.pt"
    checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=cfg.device)
    n_method_classes = int(checkpoint.get("n_method_classes", cfg.top_k_methods + 2))
    cfg.top_k_methods = n_method_classes - 2

    topk_methods_path = stats_dir / "topk_methods.npy"
    if topk_methods_path.exists():
        exported_top_k = int(len(np.load(topk_methods_path)))
        if exported_top_k != cfg.top_k_methods:
            raise ValueError(
                f"Export top_k_methods={exported_top_k} does not match "
                f"checkpoint top_k_methods={cfg.top_k_methods}"
            )

    model = GRUBehaviorModel(
        cfg,
        n_cont=len(ALL_CONT_COLS),
        n_method_classes=n_method_classes,
        cat_maxima=cat_maxima,
    ).to(cfg.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loss_computer = LossComputer(cfg, model)
    head_temperatures = dict(checkpoint.get("head_temperatures", {}))
    return LoadedModelArtifacts(
        cfg=cfg,
        checkpoint=checkpoint,
        model=model,
        loss_computer=loss_computer,
        cont_mean=cont_mean,
        cont_std=cont_std,
        cat_maxima=cat_maxima,
        n_method_classes=n_method_classes,
        head_temperatures=head_temperatures,
    )


def build_test_bundle(loaded: LoadedModelArtifacts) -> DatasetBundle:
    cfg = loaded.cfg
    split_dir = os.path.join(cfg.export_dir, "test")
    pin_memory = cfg.device == "cuda"
    test_seq_ds = SequentialEvalDataset(
        split_dir,
        cfg,
        "test",
        loaded.cont_mean,
        loaded.cont_std,
        loaded.n_method_classes,
    )
    test_seq_loader = DataLoader(
        test_seq_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        drop_last=False,
    )
    test_ds = ArrayGRUDataset(
        split_dir,
        cfg,
        "test",
        loaded.cont_mean,
        loaded.cont_std,
        loaded.n_method_classes,
    )
    return DatasetBundle(test_seq_ds=test_seq_ds, test_seq_loader=test_seq_loader, test_ds=test_ds)


def build_split_loader(loaded: LoadedModelArtifacts, split: str) -> Tuple[SequentialEvalDataset, DataLoader]:
    cfg = loaded.cfg
    pin_memory = cfg.device == "cuda"
    dataset = SequentialEvalDataset(
        os.path.join(cfg.export_dir, split),
        cfg,
        split,
        loaded.cont_mean,
        loaded.cont_std,
        loaded.n_method_classes,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        drop_last=False,
    )
    return dataset, loader


def _test_cache_paths(ckpt_dir: str) -> Tuple[Path, Path]:
    ckpt_path = Path(ckpt_dir)
    return ckpt_path / "eval_cache.npz", ckpt_path / "eval_cache_meta.json"


def _cache_input_paths(export_dir: str, ckpt_dir: str) -> List[Path]:
    return [
        Path(ckpt_dir) / "best_model.pt",
        Path(export_dir) / "stats" / "cont_mean.npy",
        Path(export_dir) / "stats" / "cont_std.npy",
        Path(export_dir) / "stats" / "cat_maxima.json",
        Path(export_dir) / "test" / "disc.npy",
        Path(export_dir) / "test" / "cont.npy",
        Path(export_dir) / "test" / "eligible.npy",
        Path(export_dir) / "test" / "offsets.npy",
    ]


def test_cache_valid(export_dir: str, ckpt_dir: str) -> Tuple[bool, str]:
    cache_path, meta_path = _test_cache_paths(ckpt_dir)
    if not cache_path.exists() or not meta_path.exists():
        return False, "missing_cache_files"

    try:
        meta = json.loads(meta_path.read_text())
    except json.JSONDecodeError:
        return False, "invalid_cache_meta_json"

    meta_mtime = meta_path.stat().st_mtime
    for input_path in _cache_input_paths(export_dir, ckpt_dir):
        if input_path.exists() and input_path.stat().st_mtime > meta_mtime:
            return False, f"stale_due_to_{input_path.name}"

    n_targets = meta.get("n_targets")
    if n_targets is not None:
        try:
            with np.load(cache_path) as cached:
                if int(len(cached["composite"])) != int(n_targets):
                    return False, "target_count_mismatch"
        except Exception:
            return False, "cache_array_read_failed"

    return True, "cache_valid"


def compute_test_eval(
    loaded: LoadedModelArtifacts,
    test_loader: DataLoader,
) -> Tuple[float, Dict[str, float], Dict[str, float], Dict[str, np.ndarray], np.ndarray]:
    return evaluate_and_score(
        loaded.model,
        test_loader,
        loaded.cfg,
        loaded.loss_computer,
        head_temperatures=loaded.head_temperatures,
    )


def load_or_compute_test_eval(
    loaded: LoadedModelArtifacts,
    test_loader: DataLoader,
    reuse_test_cache: bool,
    force_recompute: bool,
) -> TestEvalResult:
    cache_path, meta_path = _test_cache_paths(loaded.cfg.ckpt_dir)
    cache_status = "computed_fresh"
    loaded_from_cache = False

    if reuse_test_cache and not force_recompute:
        valid, reason = test_cache_valid(loaded.cfg.export_dir, loaded.cfg.ckpt_dir)
        if valid:
            cached = np.load(cache_path)
            meta = json.loads(meta_path.read_text())
            all_components = {key: cached[key] for key in SCORE_KEYS}
            composite = cached["composite"]
            loaded_from_cache = True
            cache_status = reason
            return TestEvalResult(
                test_loss=float(meta["test_loss"]),
                heads={k: float(v) for k, v in meta["heads"].items()},
                diag={k: float(v) for k, v in meta["diag"].items()},
                all_components=all_components,
                composite=composite,
                n_targets=len(composite),
                loaded_from_cache=True,
                cache_status=cache_status,
                cache_path=str(cache_path),
                cache_meta_path=str(meta_path),
            )
        cache_status = reason

    test_loss, heads, diag, all_components, composite = compute_test_eval(loaded, test_loader)
    meta = {
        "cache_type": "test_eval",
        "test_loss": float(test_loss),
        "heads": json_ready(heads),
        "diag": json_ready(diag),
        "n_targets": int(len(composite)),
        "checkpoint_path": str(Path(loaded.cfg.ckpt_dir) / "best_model.pt"),
        "checkpoint_mtime": (Path(loaded.cfg.ckpt_dir) / "best_model.pt").stat().st_mtime,
        "export_dir": loaded.cfg.export_dir,
        "written_at": time.time(),
        "head_temperatures": json_ready(loaded.head_temperatures),
    }
    np.savez_compressed(cache_path, composite=composite, **all_components)
    write_json(meta_path, meta)
    return TestEvalResult(
        test_loss=float(test_loss),
        heads={k: float(v) for k, v in heads.items()},
        diag={k: float(v) for k, v in diag.items()},
        all_components=all_components,
        composite=composite,
        n_targets=len(composite),
        loaded_from_cache=loaded_from_cache,
        cache_status=cache_status,
        cache_path=str(cache_path),
        cache_meta_path=str(meta_path),
    )


def summarize_distribution(values: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
    }


def plot_anomaly_distributions(test_eval: TestEvalResult, figure_path: Path) -> Dict[str, Any]:
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    components_to_plot = [
        ("action_family_nll", "Action Family NLL"),
        ("dest_error", "Dest Error"),
        ("spender_error", "Spender Error"),
        ("tx_profile_error", "TX Profile Error"),
    ]
    for ax, (key, label) in zip(axes.flat[:4], components_to_plot):
        values = test_eval.all_components[key]
        clip_val = np.percentile(values, 99.5)
        ax.hist(values[values <= clip_val], bins=100, alpha=0.7, edgecolor="none")
        ax.axvline(np.median(values), color="red", ls="--", label=f"median={np.median(values):.2f}")
        ax.axvline(np.percentile(values, 95), color="orange", ls="--", label=f"p95={np.percentile(values, 95):.2f}")
        ax.set_title(label)
        ax.legend(fontsize=8)
        ax.set_ylabel("Count")

    ax = axes.flat[4]
    clip_val = np.percentile(test_eval.composite, 99.5)
    ax.hist(
        test_eval.composite[test_eval.composite <= clip_val],
        bins=100,
        alpha=0.7,
        color="purple",
        edgecolor="none",
    )
    ax.axvline(np.median(test_eval.composite), color="red", ls="--", label=f"median={np.median(test_eval.composite):.2f}")
    ax.axvline(np.percentile(test_eval.composite, 95), color="orange", ls="--", label=f"p95={np.percentile(test_eval.composite, 95):.2f}")
    ax.set_title("Composite Score (inv-var)")
    ax.legend(fontsize=8)
    ax.set_ylabel("Count")
    axes.flat[5].axis("off")

    plt.tight_layout()
    ensure_dir(figure_path.parent)
    plt.savefig(figure_path, dpi=150)
    plt.close(fig)

    summary = {key: summarize_distribution(test_eval.all_components[key]) for key in SCORE_KEYS}
    summary["composite"] = summarize_distribution(test_eval.composite)
    summary["n_targets"] = int(test_eval.n_targets)
    summary["figure_path"] = str(figure_path)
    return summary


def run_marginal_baseline_analysis(
    export_dir: str,
    test_loader: DataLoader,
    test_eval: TestEvalResult,
    figure_path: Path,
) -> Dict[str, Any]:
    marginal_stats = compute_marginal_stats(os.path.join(export_dir, "train"))
    marginal_components, marginal_composite = compute_marginal_baseline(test_loader, marginal_stats)

    reductions = {}
    for key in SCORE_KEYS:
        gru_mean = float(test_eval.all_components[key].mean())
        marginal_mean = float(marginal_components[key].mean())
        reduction = (marginal_mean - gru_mean) / marginal_mean * 100 if marginal_mean > 0 else 0.0
        reductions[key] = {
            "gru_mean": gru_mean,
            "marginal_mean": marginal_mean,
            "reduction_pct": float(reduction),
        }

    composite_reduction = (float(marginal_composite.mean()) - float(test_eval.composite.mean())) / float(marginal_composite.mean()) * 100

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    components_to_plot = [
        ("action_family_nll", "Action Family NLL"),
        ("dest_error", "Dest Error"),
        ("spender_error", "Spender Error"),
        ("tx_profile_error", "TX Profile Error"),
    ]
    for ax, (key, label) in zip(axes.flat[:4], components_to_plot):
        gru_values = test_eval.all_components[key]
        marginal_values = marginal_components[key]
        clip_val = max(np.percentile(gru_values, 99.5), np.percentile(marginal_values, 99.5))
        ax.hist(gru_values[gru_values <= clip_val], bins=80, alpha=0.6, color="tab:blue", edgecolor="none", density=True, label="GRU")
        ax.hist(marginal_values[marginal_values <= clip_val], bins=80, alpha=0.5, color="tab:red", edgecolor="none", density=True, label="Marginal")
        ax.axvline(gru_values.mean(), color="tab:blue", ls="--", lw=1.2)
        ax.axvline(marginal_values.mean(), color="tab:red", ls="--", lw=1.2)
        ax.set_title(label)
        ax.legend(fontsize=7)
        ax.set_ylabel("Density")

    ax = axes.flat[4]
    clip_val = max(np.percentile(test_eval.composite, 99.5), np.percentile(marginal_composite, 99.5))
    ax.hist(test_eval.composite[test_eval.composite <= clip_val], bins=80, alpha=0.6, color="tab:blue", edgecolor="none", density=True, label="GRU")
    ax.hist(marginal_composite[marginal_composite <= clip_val], bins=80, alpha=0.5, color="tab:red", edgecolor="none", density=True, label="Marginal")
    ax.axvline(test_eval.composite.mean(), color="tab:blue", ls="--", lw=1.2)
    ax.axvline(marginal_composite.mean(), color="tab:red", ls="--", lw=1.2)
    ax.set_title("Composite (inv-var)")
    ax.legend(fontsize=7)
    ax.set_ylabel("Density")
    axes.flat[5].axis("off")

    plt.suptitle("GRU vs Marginal (Population) Baseline", fontsize=14, y=1.01)
    plt.tight_layout()
    ensure_dir(figure_path.parent)
    plt.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "marginal_stats_targets": int(marginal_stats["n_targets"]),
        "component_reductions": reductions,
        "composite": {
            "gru": summarize_distribution(test_eval.composite),
            "marginal": summarize_distribution(marginal_composite),
            "reduction_pct": float(composite_reduction),
        },
        "figure_path": str(figure_path),
    }


def fit_reference_normalization(
    loaded: LoadedModelArtifacts,
    test_eval: TestEvalResult,
    duckdb_path: str,
    max_batches_per_split: int,
    figure_path: Path,
) -> Dict[str, Any]:
    reference_components: Dict[str, List[np.ndarray]] = {key: [] for key in SCORE_KEYS}
    ref_split_counts: Dict[str, int] = {}
    reference_count = 0
    temperature = loaded.head_temperatures.get("action_family", 1.0)

    def collect_reference_components(loader: DataLoader) -> Dict[str, np.ndarray]:
        ref_lists: Dict[str, List[np.ndarray]] = {key: [] for key in SCORE_KEYS}
        loaded.model.eval()
        with torch.no_grad():
            for batch_index, batch in enumerate(loader):
                if max_batches_per_split > 0 and batch_index >= max_batches_per_split:
                    break
                for key in batch:
                    batch[key] = batch[key].to(loaded.cfg.device, non_blocking=True)
                out = loaded.model(batch["disc"], batch["cont"], batch["length"])
                if temperature != 1.0:
                    out = {**out, "logits_action_family": out["logits_action_family"] / temperature}
                comps = compute_anomaly_components(out, batch, temperature=1.0)
                for key in SCORE_KEYS:
                    ref_lists[key].append(comps[key].cpu().numpy())
        return {key: np.concatenate(chunks) for key, chunks in ref_lists.items() if chunks}

    for split in ("train", "val"):
        _, loader = build_split_loader(loaded, split)
        split_components = collect_reference_components(loader)
        split_n = len(split_components["action_family_nll"])
        ref_split_counts[split] = split_n
        reference_count += split_n
        for key in SCORE_KEYS:
            reference_components[key].append(split_components[key])

    reference_components = {
        key: np.concatenate(chunks) for key, chunks in reference_components.items()
    }
    component_stats = {
        key: {
            "mean": float(reference_components[key].mean()),
            "std": float(max(reference_components[key].std(), 1e-8)),
        }
        for key in SCORE_KEYS
    }
    z_components = {
        key: test_eval.all_components[key] / component_stats[key]["std"] for key in SCORE_KEYS
    }
    z_composite = np.mean([z_components[key] for key in SCORE_KEYS], axis=0)
    ref_composite = np.mean(
        [reference_components[key] / component_stats[key]["std"] for key in SCORE_KEYS],
        axis=0,
    )

    con_ref = duckdb.connect(duckdb_path, read_only=True)
    ref_sender_tx_parts = []
    for split in ("train", "val"):
        n_split = ref_split_counts[split]
        sender_counts = con_ref.execute(
            f"""
            SELECT CAST(ROUND(EXP(t.log_sender_tx_count) - 1) AS BIGINT) AS sender_tx_count_so_far
            FROM eligible_{split} e
            JOIN tx_mat_sorted t
              ON e.wallet_id = t.wallet_id AND e.target_rn = t.rn
            ORDER BY e.wallet_id, e.target_rn
            LIMIT {n_split}
            """
        ).fetchnumpy()["sender_tx_count_so_far"]
        ref_sender_tx_parts.append(sender_counts)
    con_ref.close()
    ref_sender_tx = np.concatenate(ref_sender_tx_parts)

    ref_band_idx = np.digitize(ref_sender_tx, BAND_EDGES) - 1
    global_med = float(np.median(ref_composite))
    global_mad = float(np.median(np.abs(ref_composite - global_med))) * 1.4826
    global_mad = max(global_mad, STD_FLOOR)
    ref_band_stats: Dict[str, Tuple[float, float]] = {}
    for band_index, label in enumerate(BAND_LABELS):
        mask = ref_band_idx == band_index
        if int(mask.sum()) < 10:
            ref_band_stats[label] = (global_med, global_mad)
            continue
        median = float(np.median(ref_composite[mask]))
        mad = float(np.median(np.abs(ref_composite[mask] - median))) * 1.4826
        ref_band_stats[label] = (median, max(mad, STD_FLOOR))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    raw_clip = np.percentile(test_eval.composite, 99.5)
    z_clip = np.percentile(z_composite, 99.5)
    ax1.hist(test_eval.composite[test_eval.composite <= raw_clip], bins=100, alpha=0.5, color="tab:blue", label="Test-fitted inv-var", edgecolor="none", density=True)
    ax1.hist(z_composite[z_composite <= z_clip], bins=100, alpha=0.5, color="tab:orange", label="Reference-fitted inv-var", edgecolor="none", density=True)
    for arr, color, prefix in [(test_eval.composite, "tab:blue", "Test-fit"), (z_composite, "tab:orange", "Ref-fit")]:
        ax1.axvline(np.median(arr), color=color, ls="--", lw=1.5, label=f"{prefix} median={np.median(arr):.2f}")
        ax1.axvline(np.percentile(arr, 95), color=color, ls=":", lw=1.5, label=f"{prefix} p95={np.percentile(arr, 95):.2f}")
    ax1.set_xlabel("Anomaly Score")
    ax1.set_ylabel("Density")
    ax1.set_title("Test-Fitted vs Reference-Fitted Composite")
    ax1.legend(fontsize=7, loc="upper right")

    rng = np.random.default_rng(42)
    idx = rng.choice(len(test_eval.composite), size=min(5000, len(test_eval.composite)), replace=False)
    raw_sub = test_eval.composite[idx]
    z_sub = z_composite[idx]
    raw_p95 = np.percentile(test_eval.composite, 95)
    z_p95 = np.percentile(z_composite, 95)
    both_high = (raw_sub > raw_p95) & (z_sub > z_p95)
    ax2.scatter(raw_sub[~both_high], z_sub[~both_high], s=3, alpha=0.3, color="tab:gray", label="Normal", rasterized=True)
    ax2.scatter(raw_sub[both_high], z_sub[both_high], s=10, alpha=0.7, color="tab:red", label=f"Both > p95 (n={both_high.sum()})", rasterized=True)
    ax2.axvline(raw_p95, color="tab:blue", ls=":", lw=1, alpha=0.6, label=f"Test-fit p95={raw_p95:.2f}")
    ax2.axhline(z_p95, color="tab:orange", ls=":", lw=1, alpha=0.6, label=f"Ref-fit p95={z_p95:.2f}")
    ax2.set_xlabel("Test-Fitted Composite")
    ax2.set_ylabel("Reference-Fitted Composite")
    ax2.set_title("Test vs Reference Composite (5K sample)")
    ax2.legend(fontsize=7, loc="upper left")
    plt.tight_layout()
    ensure_dir(figure_path.parent)
    plt.savefig(figure_path, dpi=150)
    plt.close(fig)

    return {
        "component_stats": component_stats,
        "z_composite": z_composite.astype(np.float32),
        "ref_band_stats": ref_band_stats,
        "ref_split_counts": ref_split_counts,
        "reference_count": int(reference_count),
        "summary": {
            "reference_count": int(reference_count),
            "ref_split_counts": ref_split_counts,
            "test_fitted_composite": summarize_distribution(test_eval.composite),
            "reference_fitted_composite": summarize_distribution(z_composite),
            "component_stats": component_stats,
            "ref_band_stats": {
                label: {"median": float(values[0]), "mad_std": float(values[1])}
                for label, values in ref_band_stats.items()
            },
            "figure_path": str(figure_path),
        },
    }


def compute_activity_band_scores(
    duckdb_path: str,
    composite: np.ndarray,
) -> Dict[str, Any]:
    con = duckdb.connect(duckdb_path, read_only=True)
    sender_tx = con.execute(
        """
        SELECT CAST(ROUND(EXP(t.log_sender_tx_count) - 1) AS BIGINT) AS sender_tx_count_so_far
        FROM eligible_test e
        JOIN tx_mat_sorted t
          ON e.wallet_id = t.wallet_id AND e.target_rn = t.rn
        ORDER BY e.wallet_id, e.target_rn
        """
    ).fetchnumpy()["sender_tx_count_so_far"]
    con.close()
    if len(sender_tx) != len(composite):
        raise ValueError(f"sender_tx length {len(sender_tx)} != composite length {len(composite)}")

    band_idx = np.digitize(sender_tx, BAND_EDGES) - 1
    band_composite = np.empty_like(composite)
    band_stats: Dict[str, Tuple[float, float]] = {}
    for band_index, label in enumerate(BAND_LABELS):
        mask = band_idx == band_index
        if mask.sum() == 0:
            band_stats[label] = (0.0, 1.0)
            continue
        mean = float(composite[mask].mean())
        std = float(max(composite[mask].std(), STD_FLOOR))
        band_composite[mask] = (composite[mask] - mean) / std
        band_stats[label] = (mean, std)

    per_band = {}
    for band_index, label in enumerate(BAND_LABELS):
        mask = band_idx == band_index
        if mask.sum() == 0:
            continue
        z_values = band_composite[mask]
        per_band[label] = {
            "n_targets": int(mask.sum()),
            "raw_mean": float(composite[mask].mean()),
            "raw_std": float(max(composite[mask].std(), 0.0)),
            "z_mean": float(z_values.mean()),
            "z_std": float(z_values.std()),
            "z_p99": float(np.percentile(z_values, 99)),
        }

    return {
        "sender_tx": sender_tx.astype(np.int64),
        "band_idx": band_idx.astype(np.int16),
        "band_composite": band_composite.astype(np.float32),
        "band_stats": band_stats,
        "summary": {
            "band_stats": {
                label: {"mean": float(values[0]), "std": float(values[1])}
                for label, values in band_stats.items()
            },
            "band_composite": summarize_distribution(band_composite),
            "raw_composite": summarize_distribution(composite),
            "per_band": per_band,
        },
    }


def compute_train_val_warmstart(
    loaded: LoadedModelArtifacts,
    reference_normalization: Dict[str, Any],
    duckdb_path: str,
    test_ds: ArrayGRUDataset,
) -> Dict[str, Any]:
    ref_stds = {key: reference_normalization["component_stats"][key]["std"] for key in SCORE_KEYS}

    train_seq_ds, train_loader = build_split_loader(loaded, "train")
    val_seq_ds, val_loader = build_split_loader(loaded, "val")

    train_loss, train_heads, train_diag, train_all_components, _ = evaluate_and_score(
        loaded.model,
        train_loader,
        loaded.cfg,
        loaded.loss_computer,
        head_temperatures=loaded.head_temperatures,
    )
    train_composite_ref = np.mean(
        [train_all_components[key] / ref_stds[key] for key in SCORE_KEYS], axis=0
    ).astype(np.float32)
    del train_all_components

    val_loss, val_heads, val_diag, val_all_components, _ = evaluate_and_score(
        loaded.model,
        val_loader,
        loaded.cfg,
        loaded.loss_computer,
        head_temperatures=loaded.head_temperatures,
    )
    val_composite_ref = np.mean(
        [val_all_components[key] / ref_stds[key] for key in SCORE_KEYS], axis=0
    ).astype(np.float32)
    del val_all_components

    con = duckdb.connect(duckdb_path, read_only=True)
    train_unique_wids = con.execute("SELECT DISTINCT wallet_id FROM tx_mat_sorted WHERE split <= 0 ORDER BY wallet_id").fetchnumpy()["wallet_id"].astype(np.int64)
    val_unique_wids = con.execute("SELECT DISTINCT wallet_id FROM tx_mat_sorted WHERE split <= 1 ORDER BY wallet_id").fetchnumpy()["wallet_id"].astype(np.int64)
    test_unique_wids = con.execute("SELECT DISTINCT wallet_id FROM tx_mat_sorted WHERE split <= 2 ORDER BY wallet_id").fetchnumpy()["wallet_id"].astype(np.int64)
    con.close()

    train_scores_by_wid: Dict[int, np.ndarray] = {}
    train_w_idxs = train_seq_ds.eligible[:, 0]
    for wallet_idx, start, count in zip(*np.unique(train_w_idxs, return_index=True, return_counts=True)):
        train_scores_by_wid[int(train_unique_wids[wallet_idx])] = train_composite_ref[start:start + count]

    val_scores_by_wid: Dict[int, np.ndarray] = {}
    val_w_idxs = val_seq_ds.eligible[:, 0]
    for wallet_idx, start, count in zip(*np.unique(val_w_idxs, return_index=True, return_counts=True)):
        val_scores_by_wid[int(val_unique_wids[wallet_idx])] = val_composite_ref[start:start + count]

    warm_states: Dict[int, Tuple[float, float, int]] = {}
    ew_alpha = 0.05
    for wallet_id in set(train_scores_by_wid) | set(val_scores_by_wid):
        ew_mean = 0.0
        ew_var = 0.0
        n_seen = 0
        for scores in [train_scores_by_wid.get(wallet_id), val_scores_by_wid.get(wallet_id)]:
            if scores is None:
                continue
            for score in scores:
                n_seen += 1
                score_value = float(score)
                if n_seen == 1:
                    ew_mean = score_value
                    ew_var = 0.0
                else:
                    delta = score_value - ew_mean
                    ew_mean = (1 - ew_alpha) * ew_mean + ew_alpha * score_value
                    ew_var = (1 - ew_alpha) * (ew_var + ew_alpha * delta * delta)
        warm_states[wallet_id] = (ew_mean, ew_var, n_seen)

    unique_test_wallets = np.unique(test_ds.eligible[:, 0])
    n_test_wallets = len(unique_test_wallets)
    n_warmable = sum(1 for wallet_idx in unique_test_wallets if int(test_unique_wids[wallet_idx]) in warm_states)

    return {
        "train_metrics": {
            "loss": float(train_loss),
            "heads": {k: float(v) for k, v in train_heads.items()},
            "diag": {k: float(v) for k, v in train_diag.items()},
            "n_targets": int(len(train_seq_ds)),
        },
        "val_metrics": {
            "loss": float(val_loss),
            "heads": {k: float(v) for k, v in val_heads.items()},
            "diag": {k: float(v) for k, v in val_diag.items()},
            "n_targets": int(len(val_seq_ds)),
        },
        "warm_states": warm_states,
        "test_wallet_ids": test_unique_wids,
        "summary": {
            "warm_states": int(len(warm_states)),
            "train_only_wallets": int(len(train_scores_by_wid.keys() - val_scores_by_wid.keys())),
            "val_only_wallets": int(len(val_scores_by_wid.keys() - train_scores_by_wid.keys())),
            "both_wallets": int(len(train_scores_by_wid.keys() & val_scores_by_wid.keys())),
            "test_wallets_warmable": int(n_warmable),
            "test_wallets_total": int(n_test_wallets),
            "test_wallets_warmable_pct": float(100.0 * n_warmable / max(n_test_wallets, 1)),
        },
    }


def compute_wallet_composite(
    z_composite: np.ndarray,
    band_idx: np.ndarray,
    ref_band_stats: Dict[str, Tuple[float, float]],
    warm_states: Dict[int, Tuple[float, float, int]],
    test_wallet_ids: np.ndarray,
    test_ds: ArrayGRUDataset,
    ew_alpha: float = 0.05,
    shrinkage_k: int = 20,
) -> Dict[str, Any]:
    wallet_ids = test_ds.eligible[:, 0]
    unique_wallets, wallet_starts, wallet_counts = np.unique(wallet_ids, return_index=True, return_counts=True)
    wallet_composite = np.empty_like(z_composite)
    n_calibrated = 0
    n_warm = 0

    for wallet_idx, start, count in zip(unique_wallets, wallet_starts, wallet_counts):
        scores = z_composite[start:start + count]
        bands = band_idx[start:start + count]
        wallet_id = int(test_wallet_ids[wallet_idx])
        if wallet_id in warm_states:
            ew_mean, ew_var, n_seen = warm_states[wallet_id]
            n_warm += 1
        else:
            ew_mean, ew_var, n_seen = 0.0, 0.0, 0
        had_prior = n_seen >= 2

        for target_idx in range(count):
            band_label = BAND_LABELS[bands[target_idx]]
            band_mean, band_std = ref_band_stats[band_label]
            if n_seen < 2:
                base_mean, base_std = band_mean, band_std
            else:
                had_prior = True
                alpha_shrink = n_seen / (n_seen + shrinkage_k)
                ew_std = max(math.sqrt(ew_var), STD_FLOOR)
                base_mean = alpha_shrink * ew_mean + (1 - alpha_shrink) * band_mean
                base_std = alpha_shrink * ew_std + (1 - alpha_shrink) * band_std
            wallet_composite[start + target_idx] = (scores[target_idx] - base_mean) / base_std
            n_seen += 1
            if n_seen == 1:
                ew_mean = float(scores[target_idx])
                ew_var = 0.0
            else:
                delta = float(scores[target_idx]) - ew_mean
                ew_mean = (1 - ew_alpha) * ew_mean + ew_alpha * float(scores[target_idx])
                ew_var = (1 - ew_alpha) * (ew_var + ew_alpha * delta * delta)
        if had_prior:
            n_calibrated += 1

    per_band = {}
    for band_index, label in enumerate(BAND_LABELS):
        mask = band_idx == band_index
        if mask.sum() == 0:
            continue
        wallet_values = wallet_composite[mask]
        per_band[label] = {
            "wallet_mean": float(wallet_values.mean()),
            "wallet_p99": float(np.percentile(wallet_values, 99)),
        }

    return {
        "wallet_composite": wallet_composite.astype(np.float32),
        "summary": {
            "total_wallets": int(len(unique_wallets)),
            "warm_started_wallets": int(n_warm),
            "warm_started_wallets_pct": float(100.0 * n_warm / max(len(unique_wallets), 1)),
            "calibrated_wallets": int(n_calibrated),
            "calibrated_wallets_pct": float(100.0 * n_calibrated / max(len(unique_wallets), 1)),
            "ew_alpha": float(ew_alpha),
            "shrinkage_k": int(shrinkage_k),
            "wallet_composite": summarize_distribution(wallet_composite),
            "per_band": per_band,
        },
    }


def compute_cadence_summary(
    test_ds: ArrayGRUDataset,
    band_idx: np.ndarray,
) -> Dict[str, Any]:
    cadence_subscore = compute_cadence_subscore(
        cont_mmap=test_ds.cont,
        offsets=test_ds.offsets,
        eligible=test_ds.eligible,
        ew_alpha=0.05,
    ).astype(np.float32)
    per_band = {}
    for band_index, label in enumerate(BAND_LABELS):
        mask = band_idx == band_index
        if mask.sum() == 0:
            continue
        values = cadence_subscore[mask]
        per_band[label] = {
            "mean": float(values.mean()),
            "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)),
        }
    return {
        "cadence_subscore": cadence_subscore,
        "summary": {
            "targets": int(len(cadence_subscore)),
            "stats": summarize_distribution(cadence_subscore),
            "zero_count": int((cadence_subscore == 0).sum()),
            "zero_pct": float(100.0 * (cadence_subscore == 0).mean()),
            "per_band": per_band,
        },
    }


def plot_split_diagnostics(
    train_metrics: Dict[str, Any],
    val_metrics: Dict[str, Any],
    test_eval: TestEvalResult,
    figure_path: Path,
) -> Dict[str, Any]:
    head_names = list(train_metrics["heads"].keys())
    train_vals = [train_metrics["heads"][key] for key in head_names]
    val_vals = [val_metrics["heads"][key] for key in head_names]
    test_vals = [test_eval.heads[key] for key in head_names]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    ax = axes[0]
    x = np.arange(len(head_names))
    width = 0.25
    ax.bar(x - width, train_vals, width, label="Train", color="tab:blue", alpha=0.8)
    ax.bar(x, val_vals, width, label="Val", color="tab:orange", alpha=0.8)
    ax.bar(x + width, test_vals, width, label="Test", color="tab:green", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(head_names, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Loss")
    ax.set_title("Per-Head Loss by Split")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    metric_names = ["Total Loss", "AF Acc"]
    train_agg = [train_metrics["loss"], train_metrics["diag"]["af_acc1"]]
    val_agg = [val_metrics["loss"], val_metrics["diag"]["af_acc1"]]
    test_agg = [test_eval.test_loss, test_eval.diag["af_acc1"]]
    x2 = np.arange(len(metric_names))
    ax.bar(x2 - width, train_agg, width, label="Train", color="tab:blue", alpha=0.8)
    ax.bar(x2, val_agg, width, label="Val", color="tab:orange", alpha=0.8)
    ax.bar(x2 + width, test_agg, width, label="Test", color="tab:green", alpha=0.8)
    ax.set_xticks(x2)
    ax.set_xticklabels(metric_names, fontsize=10)
    ax.set_title("Aggregate Metrics by Split")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    for index, (train_value, test_value) in enumerate(zip(train_agg, test_agg)):
        gap = train_value - test_value
        sign = "+" if gap > 0 else ""
        ax.text(index, max(train_value, test_value) + 0.02, f"{sign}{gap:.3f}", ha="center", fontsize=8, color="gray")

    plt.tight_layout()
    ensure_dir(figure_path.parent)
    plt.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "figure_path": str(figure_path),
        "train": train_metrics,
        "val": val_metrics,
        "test": {
            "loss": float(test_eval.test_loss),
            "heads": test_eval.heads,
            "diag": test_eval.diag,
            "n_targets": int(test_eval.n_targets),
        },
    }


def run_topk_analysis(
    duckdb_path: str,
    test_ds: ArrayGRUDataset,
    composite: np.ndarray,
    band_composite: np.ndarray,
    wallet_composite: np.ndarray,
    all_components: Dict[str, np.ndarray],
    cadence_subscore: Optional[np.ndarray],
    top_k_tx: int,
    top_k_wallets: int,
    rank_by: str,
    tx_figure_path: Path,
    wallet_figure_path: Path,
) -> Dict[str, Any]:
    top_k_tx = min(int(top_k_tx), int(len(composite)))
    ranking_scores = wallet_composite if rank_by == "wallet" else band_composite
    rank_label = "wallet-EW" if rank_by == "wallet" else "band-norm"

    topk_idxs = np.argsort(ranking_scores)[-top_k_tx:][::-1]
    topk_rank_scores = ranking_scores[topk_idxs]
    topk_band_scores = band_composite[topk_idxs]
    topk_wallet_scores = wallet_composite[topk_idxs]
    topk_raw_scores = composite[topk_idxs]

    eligible = test_ds.eligible
    topk_wallet_idxs = eligible[topk_idxs, 0].astype(np.int64)
    topk_local_offsets = eligible[topk_idxs, 1].astype(np.int64)

    con = duckdb.connect(duckdb_path, read_only=True)
    unique_wids = con.execute(
        """
        SELECT DISTINCT wallet_id
        FROM tx_mat_sorted WHERE split <= 2
        ORDER BY wallet_id
        """
    ).fetchnumpy()["wallet_id"].astype(np.int64)
    topk_wallet_ids = unique_wids[topk_wallet_idxs]
    topk_rns = topk_local_offsets + 1
    keys_df = pd.DataFrame(
        {"wallet_id": topk_wallet_ids, "rn": topk_rns, "rank": np.arange(top_k_tx, dtype=np.int64)}
    )
    con.execute("CREATE TEMP TABLE topk_keys AS SELECT * FROM keys_df")
    topk_detail = con.execute(
        """
        SELECT
            tk.rank,
            tk.wallet_id,
            tk.rn,
            LOWER(w.from_address) AS from_address,
            t.observed_timestamp,
            CAST(t.nonce AS BIGINT) AS nonce
        FROM topk_keys tk
        JOIN tx_mat_sorted t ON tk.wallet_id = t.wallet_id AND tk.rn = t.rn
        JOIN wallet_map w ON tk.wallet_id = w.wallet_id
        ORDER BY tk.rank
        """
    ).fetchdf()
    con.close()

    topk_detail["band_composite"] = topk_band_scores[: len(topk_detail)]
    topk_detail["wallet_composite"] = topk_wallet_scores[: len(topk_detail)]
    topk_detail["composite"] = topk_raw_scores[: len(topk_detail)]
    for key in SCORE_KEYS:
        topk_detail[key] = all_components[key][topk_idxs[: len(topk_detail)]]
    if cadence_subscore is not None:
        topk_detail["cadence_subscore"] = cadence_subscore[topk_idxs[: len(topk_detail)]]

    comp_stds = {key: max(float(all_components[key].std()), 1e-8) for key in SCORE_KEYS}
    weighted_df = pd.DataFrame({key: topk_detail[key] / comp_stds[key] for key in SCORE_KEYS})
    topk_detail["dominant_head"] = weighted_df.idxmax(axis=1)

    wallet_counts = topk_detail["from_address"].value_counts()
    dominant_counts = topk_detail["dominant_head"].value_counts()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    ax = axes[0]
    sorted_idx = topk_detail.sort_values("wallet_composite" if rank_by == "wallet" else "band_composite", ascending=False).index
    x = np.arange(len(sorted_idx))
    bottom = np.zeros(len(sorted_idx))
    colors = ["tab:green", "tab:orange", "tab:red", "tab:purple"]
    for key, color in zip(SCORE_KEYS, colors):
        values = (topk_detail.loc[sorted_idx, key] / comp_stds[key]).values
        ax.bar(x, values, bottom=bottom, color=color, width=1.0, label=key.replace("_nll", "").replace("_error", ""), edgecolor="none")
        bottom += values
    ax.set_xlabel(f"Transaction (sorted by {rank_label}, n={top_k_tx})")
    ax.set_ylabel("Inv-Var Component Score")
    ax.set_title(f"Top-{top_k_tx} Component Breakdown")
    ax.legend(fontsize=7, loc="upper right")

    ax = axes[1]
    top_wallets = wallet_counts.head(20)
    addr_labels = [f"..{address[-6:]}" for address in top_wallets.index]
    ax.barh(range(len(top_wallets)), top_wallets.values, color="tab:blue", alpha=0.7)
    ax.set_yticks(range(len(top_wallets)))
    ax.set_yticklabels(addr_labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"# Transactions in Top-{top_k_tx}")
    ax.set_title("Wallet Concentration (top-20)")

    ax = axes[2]
    color_map = {
        "action_family": "tab:green",
        "dest": "tab:orange",
        "spender": "tab:red",
        "tx_profile": "tab:purple",
    }
    pie_labels = [name.replace("_nll", "").replace("_error", "") for name in dominant_counts.index]
    pie_colors = [color_map.get(label, "gray") for label in pie_labels]
    ax.pie(dominant_counts.values, labels=pie_labels, colors=pie_colors, autopct="%1.0f%%", startangle=90, textprops={"fontsize": 9})
    ax.set_title("Dominant Alert Head")
    plt.tight_layout()
    ensure_dir(tx_figure_path.parent)
    plt.savefig(tx_figure_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    unique_w_idx, wallet_agg = aggregate_wallet_scores(wallet_composite, test_ds.eligible, agg_top_n=3)
    wallet_ranking = wallet_agg
    rank_method = "mean-of-top-3 wallet_composite"
    n_show_wallets = min(int(top_k_wallets), len(unique_w_idx))
    topk_w_order = np.argsort(wallet_ranking)[-n_show_wallets:][::-1]
    topk_w_scores = wallet_ranking[topk_w_order]

    con_w = duckdb.connect(duckdb_path, read_only=True)
    all_wids = con_w.execute(
        """
        SELECT DISTINCT wallet_id FROM tx_mat_sorted WHERE split <= 2 ORDER BY wallet_id
        """
    ).fetchnumpy()["wallet_id"].astype(np.int64)
    topk_wids = all_wids[unique_w_idx[topk_w_order]]
    wids_df = pd.DataFrame({"wallet_id": topk_wids})
    con_w.execute("CREATE TEMP TABLE topk_wids AS SELECT * FROM wids_df")
    w_addr_map = con_w.execute(
        """
        SELECT tw.wallet_id, LOWER(w.from_address) AS from_address
        FROM topk_wids tw JOIN wallet_map w ON tw.wallet_id = w.wallet_id
        """
    ).fetchdf()
    con_w.close()
    w_addr_dict = dict(zip(w_addr_map["wallet_id"], w_addr_map["from_address"]))

    tx_pctl_thr = np.percentile(wallet_composite, 95)
    _, inv_idx = np.unique(test_ds.eligible[:, 0], return_inverse=True)
    wallet_rows = []
    for rank_index, (wallet_order, wallet_score) in enumerate(zip(topk_w_order, topk_w_scores)):
        mask = inv_idx == wallet_order
        wallet_wc = wallet_composite[mask]
        wallet_raw = composite[mask]
        wallet_band = band_composite[mask]
        wallet_id = int(all_wids[unique_w_idx[wallet_order]])
        row = {
            "wallet_rank": rank_index + 1,
            "from_address": w_addr_dict.get(wallet_id, "unknown"),
            "wallet_id": wallet_id,
            "wallet_agg_score": float(wallet_score),
            "n_eligible_tx": int(len(wallet_wc)),
            "n_above_p95": int((wallet_wc > tx_pctl_thr).sum()),
            "max_wallet_composite": float(wallet_wc.max()),
            "mean_wallet_composite": float(wallet_wc.mean()),
            "max_band_composite": float(wallet_band.max()),
            "mean_raw_composite": float(wallet_raw.mean()),
        }
        if cadence_subscore is not None:
            wallet_cadence = cadence_subscore[mask]
            row["max_cadence"] = float(wallet_cadence.max())
            row["mean_cadence"] = float(wallet_cadence.mean())
        wallet_rows.append(row)
    wallet_summary_df = pd.DataFrame(wallet_rows)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    n_bars = min(n_show_wallets, 50)
    ax.bar(range(n_bars), topk_w_scores[:n_bars], color="tab:red", alpha=0.7, width=1.0)
    ax.set_xlabel(f"Wallet Rank (top-{n_bars})")
    ax.set_ylabel("Wallet Aggregate Score")
    ax.set_title(f"Top-{n_show_wallets} Wallets ({rank_method})")

    ax = axes[1]
    ax.scatter(wallet_summary_df["n_eligible_tx"], wallet_summary_df["wallet_agg_score"], s=15, alpha=0.6, color="tab:blue")
    ax.set_xlabel("# Eligible Tx")
    ax.set_ylabel("Wallet Aggregate Score")
    ax.set_title("Score vs Activity Level")
    ax.set_xscale("log")
    plt.tight_layout()
    ensure_dir(wallet_figure_path.parent)
    plt.savefig(wallet_figure_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    wallet_tx_rows = []
    for _, wallet_row in wallet_summary_df.iterrows():
        rank_pos = int(wallet_row["wallet_rank"]) - 1
        wallet_order = topk_w_order[rank_pos]
        mask = inv_idx == wallet_order
        eligible_idx = np.where(mask)[0]
        wallet_scores = wallet_composite[eligible_idx]
        above = wallet_scores > tx_pctl_thr
        if above.sum() > 0:
            show_idx = eligible_idx[above]
            order = np.argsort(wallet_composite[show_idx])[::-1]
            show_idx = show_idx[order[:10]]
        else:
            order = np.argsort(wallet_scores)[::-1][:10]
            show_idx = eligible_idx[order]
        for eligible_index in show_idx:
            row = {
                "wallet_rank": int(wallet_row["wallet_rank"]),
                "from_address": wallet_row["from_address"],
                "eligible_idx": int(eligible_index),
                "wallet_composite": float(wallet_composite[eligible_index]),
                "band_composite": float(band_composite[eligible_index]),
                "composite": float(composite[eligible_index]),
            }
            if cadence_subscore is not None:
                row["cadence_subscore"] = float(cadence_subscore[eligible_index])
            wallet_tx_rows.append(row)
    wallet_tx_df = pd.DataFrame(wallet_tx_rows)

    return {
        "topk_detail": topk_detail,
        "wallet_summary_df": wallet_summary_df,
        "wallet_tx_df": wallet_tx_df,
        "summary": {
            "rank_by": rank_by,
            "rank_label": rank_label,
            "top_k_tx": int(top_k_tx),
            "top_k_wallets": int(n_show_wallets),
            "unique_wallets_topk_tx": int(topk_detail["from_address"].nunique()),
            "tx_score_range": {
                "rank_min": float(topk_rank_scores[-1]),
                "rank_max": float(topk_rank_scores[0]),
                "raw_min": float(topk_raw_scores.min()),
                "raw_max": float(topk_raw_scores.max()),
            },
            "component_means_topk": {
                key: {
                    "topk_mean": float(topk_detail[key].mean()),
                    "population_mean": float(all_components[key].mean()),
                    "ratio": float(topk_detail[key].mean() / max(all_components[key].mean(), 1e-9)),
                }
                for key in SCORE_KEYS
            },
            "dominant_head_counts": {key: int(value) for key, value in dominant_counts.to_dict().items()},
            "wallet_concentration": {
                "top1_tx": int(wallet_counts.iloc[0]) if len(wallet_counts) > 0 else 0,
                "top5_tx": int(wallet_counts.iloc[:5].sum()) if len(wallet_counts) >= 5 else None,
                "top10_tx": int(wallet_counts.iloc[:10].sum()) if len(wallet_counts) >= 10 else None,
            },
            "tx_figure_path": str(tx_figure_path),
            "wallet_figure_path": str(wallet_figure_path),
        },
    }


def run_heavy_sender_audit(
    duckdb_path: str,
    topk_detail: pd.DataFrame,
    top_k_tx: int,
    rank_by: str,
    figure_path: Path,
) -> Dict[str, Any]:
    con = duckdb.connect(duckdb_path, read_only=True)
    keys_df = topk_detail[["rank", "wallet_id", "rn"]].copy()
    con.execute("CREATE TEMP TABLE topk_audit_keys AS SELECT * FROM keys_df")
    topk_sender_df = con.execute(
        """
        WITH wallet_totals AS (
            SELECT wallet_id, MAX(rn) AS wallet_total_tx
            FROM tx_mat_sorted
            GROUP BY wallet_id
        )
        SELECT
            tk.rank,
            CAST(ROUND(EXP(t.log_sender_tx_count) - 1) AS BIGINT) AS sender_tx_count_so_far,
            wt.wallet_total_tx
        FROM topk_audit_keys tk
        JOIN tx_mat_sorted t
          ON tk.wallet_id = t.wallet_id AND tk.rn = t.rn
        JOIN wallet_totals wt
          ON tk.wallet_id = wt.wallet_id
        ORDER BY tk.rank
        """
    ).fetchdf()
    con.close()

    topk_audit = topk_detail.merge(topk_sender_df, on="rank", how="left", validate="one_to_one")
    topk_audit["sender_tx_count_so_far"] = topk_audit["sender_tx_count_so_far"].fillna(-1).astype(np.int64)
    topk_audit["wallet_total_tx"] = topk_audit["wallet_total_tx"].fillna(-1).astype(np.int64)

    activity_bin_edges = [0, 10, 100, 1000, 3000, 5000, 10000, 25000, 50000, np.inf]
    activity_bin_labels = ["0-9", "10-99", "100-999", "1k-2.9k", "3k-4.9k", "5k-10k", "10k-25k", "25k-50k", "50k+"]
    topk_audit["sender_activity_band"] = pd.cut(
        topk_audit["sender_tx_count_so_far"].clip(lower=0),
        bins=activity_bin_edges,
        labels=activity_bin_labels,
        right=False,
        include_lowest=True,
    )

    band_summary = (
        topk_audit.groupby("sender_activity_band", dropna=False, observed=False)
        .agg(
            topk_tx=("rank", "size"),
            unique_wallets=("from_address", "nunique"),
            mean_band_score=("band_composite", "mean"),
            mean_wallet_score=("wallet_composite", "mean"),
            mean_raw_score=("composite", "mean"),
            median_band_score=("band_composite", "median"),
            median_wallet_score=("wallet_composite", "median"),
        )
        .reset_index()
    )
    band_summary["topk_pct"] = 100.0 * band_summary["topk_tx"] / len(topk_audit)

    def concentration_stats(frame: pd.DataFrame) -> Dict[str, Any]:
        if len(frame) == 0:
            return {
                "remaining_tx": 0,
                "unique_wallets": 0,
                "top1_pct": np.nan,
                "top5_pct": np.nan,
                "top10_pct": np.nan,
            }
        counts = frame["from_address"].value_counts()
        return {
            "remaining_tx": int(len(frame)),
            "unique_wallets": int(frame["from_address"].nunique()),
            "top1_pct": 100.0 * counts.iloc[0] / len(frame),
            "top5_pct": 100.0 * counts.iloc[:5].sum() / len(frame),
            "top10_pct": 100.0 * counts.iloc[:10].sum() / len(frame),
        }

    threshold_rows = []
    for threshold in [3000, 5000, 7500]:
        hit_mask = topk_audit["wallet_total_tx"] >= threshold
        hit = topk_audit.loc[hit_mask].copy()
        kept = topk_audit.loc[~hit_mask].copy()
        stats = concentration_stats(kept)
        threshold_rows.append(
            {
                "wallet_total_tx_threshold": threshold,
                "topk_tx_hit": int(hit_mask.sum()),
                "topk_tx_hit_pct": 100.0 * hit_mask.mean(),
                "wallets_hit": int(hit["from_address"].nunique()),
                "top1_pct_after_filter": stats["top1_pct"],
                "top5_pct_after_filter": stats["top5_pct"],
                "top10_pct_after_filter": stats["top10_pct"],
                "unique_wallets_after_filter": stats["unique_wallets"],
                "remaining_tx_after_filter": stats["remaining_tx"],
            }
        )
    threshold_summary = pd.DataFrame(threshold_rows)

    rank_label = "wallet-EW" if rank_by == "wallet" else "band-norm"
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    ax = axes[0]
    ax.bar(band_summary["sender_activity_band"].astype(str), band_summary["topk_tx"], color="tab:orange", alpha=0.8)
    ax.set_title(f"Top-{top_k_tx} by Sender Activity Band ({rank_label} ranking)")
    ax.set_xlabel("sender_tx_count_so_far band")
    ax.set_ylabel(f"# tx in Top-{top_k_tx}")
    ax.tick_params(axis="x", rotation=25)

    ax = axes[1]
    bars = ax.bar(threshold_summary["wallet_total_tx_threshold"].astype(str), threshold_summary["topk_tx_hit_pct"], color="tab:blue", alpha=0.8)
    for bar, value in zip(bars, threshold_summary["topk_tx_hit_pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{value:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(threshold_summary["topk_tx_hit_pct"].max() + 8, 10))
    ax.set_title(f"Top-K coverage by wallet-total cutoff ({rank_label} ranking)")
    ax.set_xlabel("wallet_total_tx threshold")
    ax.set_ylabel(f"% of Top-{top_k_tx} tx covered")
    plt.tight_layout()
    ensure_dir(figure_path.parent)
    plt.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "topk_audit": topk_audit,
        "band_summary": band_summary,
        "threshold_summary": threshold_summary,
        "summary": {
            "rank_label": rank_label,
            "top_k_tx": int(top_k_tx),
            "unique_wallets": int(topk_audit["from_address"].nunique()),
            "median_sender_tx_count_so_far": float(np.median(topk_audit["sender_tx_count_so_far"])),
            "median_wallet_total_tx": float(np.median(topk_audit["wallet_total_tx"])),
            "figure_path": str(figure_path),
        },
    }


def run_action_family_analysis(
    loaded: LoadedModelArtifacts,
    test_loader: DataLoader,
    max_batches: int,
    table_path: Path,
    confusion_path: Path,
    figure_path: Path,
) -> Dict[str, Any]:
    rows, confusion, summary = evaluate_action_family_per_class(
        loaded.model,
        test_loader,
        loaded.cfg,
        head_temperatures=loaded.head_temperatures,
        max_batches=max_batches,
    )
    frame = pd.DataFrame(
        [
            {
                "family_id": row["action_family_id"],
                "family": row["action_family"],
                "support": row["support"],
                "support_pct": 100.0 * row["support_pct"],
                "precision": 100.0 * row["precision"],
                "recall": 100.0 * row["recall"],
                "f1": 100.0 * row["f1"],
                "mean_nll": row["mean_nll"],
                "median_nll": row["median_nll"],
                "p95_nll": row["p95_nll"],
                "top_confusions": ", ".join(f"{item['pred_action_family']} ({item['count']})" for item in row["top_confusions"]),
            }
            for row in rows
        ]
    )
    write_dataframe(table_path, frame)
    np.save(confusion_path, confusion)

    cm_pct = confusion[1:, 1:].astype(float)
    row_sums = cm_pct.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm_pct, row_sums, out=np.zeros_like(cm_pct), where=row_sums > 0) * 100.0
    names = [ACTION_FAMILY_NAMES_SHIFTED.get(index, f"id_{index}") for index in range(1, cm_pct.shape[0] + 1)]

    fig = plt.figure(figsize=(12, 10))
    import seaborn as sns

    sns.heatmap(cm_pct, annot=True, fmt=".0f", cmap="Blues", xticklabels=names, yticklabels=names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Action Family Confusion Matrix (% of true class)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    ensure_dir(figure_path.parent)
    plt.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    focus_families = [
        "unknown_opaque",
        "value_transfer",
        "authorization",
        "swap_trade",
        "nft",
        "meta_execution",
    ]
    focus_frame = frame.loc[frame["family"].isin(focus_families)].sort_values("support", ascending=False).reset_index(drop=True)
    return {
        "frame": frame,
        "confusion": confusion,
        "summary": {
            "n_targets": int(summary["n_targets"]),
            "n_families_seen": int(summary["n_families_seen"]),
            "af_acc1": float(summary["af_acc1"]),
            "table_path": str(table_path),
            "confusion_path": str(confusion_path),
            "figure_path": str(figure_path),
            "focus_families": focus_frame.to_dict(orient="records"),
            "top_supported": frame.sort_values("support", ascending=False).head(10).to_dict(orient="records"),
        },
    }


def run_proxy_label_audit(
    bq_project: str,
    bq_table: str,
    duckdb_path: str,
    test_ds: ArrayGRUDataset,
    composite: np.ndarray,
    band_composite: np.ndarray,
    all_components: Dict[str, np.ndarray],
    figure_path: Path,
) -> Dict[str, Any]:
    from google.cloud import bigquery
    from sklearn.metrics import average_precision_score, roc_auc_score

    client = bigquery.Client(project=bq_project)
    query = f"""
    SELECT
      from_address,
      MAX(label_behavioral) AS has_behavioral,
      MAX(label_ofac) AS has_ofac,
      COUNT(*) AS n_test_tx
    FROM `{bq_table}`
    WHERE observed_timestamp > '2024-01-26 23:59:59 UTC'
    GROUP BY from_address
    """
    label_df = client.query(query).to_dataframe()

    behavioral_addrs = set(label_df[label_df["has_behavioral"] == 1]["from_address"].str.lower())
    normal_addrs = set(
        label_df[(label_df["has_behavioral"] == 0) & (label_df["has_ofac"] == 0)]["from_address"].str.lower()
    )

    con = duckdb.connect(duckdb_path, read_only=True)
    wallet_rows = con.execute("SELECT wallet_id, LOWER(from_address) AS addr FROM wallet_map").fetchall()
    addr_to_wid = {addr: int(wallet_id) for wallet_id, addr in wallet_rows}
    unique_wids = con.execute(
        """
        SELECT DISTINCT wallet_id
        FROM tx_mat_sorted
        WHERE split <= 2
        ORDER BY wallet_id
        """
    ).fetchnumpy()["wallet_id"].astype(np.int64)
    con.close()

    wid_to_idx = {int(wallet_id): idx for idx, wallet_id in enumerate(unique_wids)}
    behavioral_widxs = [wid_to_idx[wid] for addr in behavioral_addrs if (wid := addr_to_wid.get(addr)) is not None and wid in wid_to_idx]
    normal_widxs = [wid_to_idx[wid] for addr in normal_addrs if (wid := addr_to_wid.get(addr)) is not None and wid in wid_to_idx]

    def collect_scores(wallet_indices: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        idx_list: List[int] = []
        for wallet_idx in wallet_indices:
            start = int(test_ds.elig_w_offsets[wallet_idx])
            end = int(test_ds.elig_w_offsets[wallet_idx + 1])
            if end > start:
                idx_list.extend(range(start, end))
        idx_arr = np.array(idx_list, dtype=np.int64)
        return composite[idx_arr], band_composite[idx_arr], {key: all_components[key][idx_arr] for key in SCORE_KEYS}

    behav_composite, behav_band, behav_components = collect_scores(behavioral_widxs)
    normal_composite, normal_band, normal_components = collect_scores(normal_widxs)

    if len(behav_composite) == 0 or len(normal_composite) == 0:
        raise ValueError(
            "Proxy audit requires both behavioral and normal wallet groups in the exported test population."
        )

    pop_p95 = np.percentile(composite, 95)
    pop_p99 = np.percentile(composite, 99)
    all_scores = np.concatenate([behav_composite, normal_composite])
    all_labels = np.concatenate([np.ones(len(behav_composite)), np.zeros(len(normal_composite))])
    all_band_scores = np.concatenate([behav_band, normal_band])

    roc_auc = roc_auc_score(all_labels, all_scores)
    pr_auc = average_precision_score(all_labels, all_scores)
    roc_auc_band = roc_auc_score(all_labels, all_band_scores)
    pr_auc_band = average_precision_score(all_labels, all_band_scores)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax = axes[0]
    clip_val = max(np.percentile(behav_composite, 99.5), np.percentile(normal_composite, 99.5))
    bins = np.linspace(0, clip_val, 80)
    ax.hist(normal_composite, bins=bins, alpha=0.5, color="tab:blue", density=True, label=f"Normal (n={len(normal_composite):,})", edgecolor="none")
    ax.hist(behav_composite, bins=bins, alpha=0.6, color="tab:red", density=True, label=f"Behavioral (n={len(behav_composite):,})", edgecolor="none")
    ax.axvline(pop_p95, color="gray", ls=":", lw=1.2, label=f"Pop P95={pop_p95:.2f}")
    ax.axvline(np.median(normal_composite), color="tab:blue", ls="--", lw=1.2, label=f"Normal med={np.median(normal_composite):.2f}")
    ax.axvline(np.median(behav_composite), color="tab:red", ls="--", lw=1.2, label=f"Behav med={np.median(behav_composite):.2f}")
    ax.set_xlabel("Composite Anomaly Score")
    ax.set_ylabel("Density")
    ax.set_title("Behavioral vs Normal Score Distribution")
    ax.legend(fontsize=7)

    ax = axes[1]
    bp = ax.boxplot([normal_composite, behav_composite], labels=["Normal", "Behavioral"], patch_artist=True, showfliers=False, widths=0.5)
    bp["boxes"][0].set_facecolor("tab:blue")
    bp["boxes"][0].set_alpha(0.5)
    bp["boxes"][1].set_facecolor("tab:red")
    bp["boxes"][1].set_alpha(0.6)
    ax.axhline(pop_p95, color="gray", ls=":", lw=1, label="Pop P95")
    ax.set_ylabel("Composite Anomaly Score")
    ax.set_title("Score Comparison (no outliers)")
    ax.legend(fontsize=8)

    ax = axes[2]
    lifts = []
    short_labels = ["action\nfamily", "dest", "spender", "tx_profile"]
    for key in SCORE_KEYS:
        lifts.append(float(behav_components[key].mean() / max(normal_components[key].mean(), 1e-9)))
    colors = ["tab:red" if value > 1.2 else "tab:orange" if value > 1.05 else "tab:gray" for value in lifts]
    bars = ax.bar(short_labels, lifts, color=colors, edgecolor="none", alpha=0.8)
    ax.axhline(1.0, color="black", ls="-", lw=0.8)
    ax.set_ylabel("Behavioral / Normal (lift)")
    ax.set_title("Per-Component Lift")
    for bar, lift_value in zip(bars, lifts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{lift_value:.2f}x", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    ensure_dir(figure_path.parent)
    plt.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "labels": label_df,
        "summary": {
            "behavioral_wallets": int((label_df["has_behavioral"] == 1).sum()),
            "ofac_wallets": int((label_df["has_ofac"] == 1).sum()),
            "normal_wallets": int(((label_df["has_behavioral"] == 0) & (label_df["has_ofac"] == 0)).sum()),
            "behavioral_targets": int(len(behav_composite)),
            "normal_targets": int(len(normal_composite)),
            "raw_composite": {
                "roc_auc": float(roc_auc),
                "pr_auc": float(pr_auc),
                "prevalence": float(all_labels.mean()),
            },
            "band_composite": {
                "roc_auc": float(roc_auc_band),
                "pr_auc": float(pr_auc_band),
            },
            "above_population_thresholds": {
                "behavioral_above_p95_pct": float((behav_composite > pop_p95).mean() * 100),
                "normal_above_p95_pct": float((normal_composite > pop_p95).mean() * 100),
                "behavioral_above_p99_pct": float((behav_composite > pop_p99).mean() * 100),
                "normal_above_p99_pct": float((normal_composite > pop_p99).mean() * 100),
            },
            "component_lifts": {key: float(behav_components[key].mean() / max(normal_components[key].mean(), 1e-9)) for key in SCORE_KEYS},
            "figure_path": str(figure_path),
        },
    }
