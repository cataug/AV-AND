#!/usr/bin/env python3
from __future__ import annotations

import os

# Conservative BLAS settings. Each worker uses one BLAS thread unless overridden.
_BLAS_THREADS = os.environ.get("AVAND_BLAS_THREADS", "1")
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_name, _BLAS_THREADS)

import argparse
import csv
import gc
import json
import math
import multiprocessing as mp
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FEATURES = DATA / "features"
MANIFESTS = DATA / "manifests"
CACHE = DATA / "cache"
OUTPUTS = ROOT / "outputs"
MODELS = OUTPUTS / "models"
TUNING = OUTPUTS / "tuning"
TASK_RESULTS = OUTPUTS / "task_results"
CLEAN_REFS = OUTPUTS / "clean_refs"
REPORTS = OUTPUTS / "reports"

VISUAL_H5 = FEATURES / "visual_feature.h5"
AUDIO_H5 = FEATURES / "audio_feature.h5"
LABELS_H5 = ROOT / "external" / "AVE-ECCV18" / "data" / "labels.h5"
MANIFEST_CSV = MANIFESTS / "ave_manifest_group_disjoint.csv"

CACHE_VISUAL = CACHE / "visual_pooled.npy"
CACHE_AUDIO = CACHE / "audio.npy"
CACHE_LABELS = CACHE / "labels.npy"
CACHE_CLASS = CACHE / "clip_class.npy"
CACHE_META = CACHE / "cache_meta.json"

N_CLASSES = 29
BACKGROUND_ID = 28
PROTOCOLS = ("official", "group")
MODALITIES = ("audio", "visual", "concat")
METHODS = (
    "audio_only",
    "visual_only",
    "concat",
    "average",
    "max_confidence",
    "product",
    "entropy_weighted",
    "avand_geometric",
    "avand_js",
    "avand_gate",
    "avand_full",
)

TEMPERATURE_GRID = (0.50, 0.75, 1.00, 1.25, 1.50)
LAMBDA_GRID = (0.00, 0.25, 0.50, 1.00)
RIDGE_GRID = (0.1, 1.0, 10.0, 100.0)
THRESHOLD_CANDIDATES = (
    (0.20, 0.20, 0.20),
    (0.30, 0.30, 0.30),
    (0.40, 0.40, 0.40),
    (0.50, 0.50, 0.50),
    (0.60, 0.60, 0.60),
    (0.30, 0.30, 0.50),
    (0.40, 0.40, 0.60),
)


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------

def log(message: str) -> None:
    print(message, flush=True)


def ensure_dirs() -> None:
    for path in (CACHE, OUTPUTS, MODELS, TUNING, TASK_RESULTS, CLEAN_REFS, REPORTS):
        path.mkdir(parents=True, exist_ok=True)


def read_available_ram_gib() -> float:
    try:
        values: dict[str, int] = {}
        with Path("/proc/meminfo").open(encoding="utf-8") as handle:
            for line in handle:
                key, value = line.split(":", 1)
                values[key] = int(value.strip().split()[0])
        return values.get("MemAvailable", 0) / 1024**2
    except Exception:
        return 8.0


def safe_worker_count(stage: str, requested: int = 0) -> int:
    cpu_total = os.cpu_count() or 1
    try:
        load_one = os.getloadavg()[0]
    except Exception:
        load_one = 0.0

    free_cpu_estimate = max(1, int(cpu_total - load_one))
    cpu_budget = max(1, min(cpu_total // 2, free_cpu_estimate // 2 or 1))
    ram_gib = read_available_ram_gib()

    if stage == "train":
        stage_cap = 2
        per_worker_gib = 2.5
    else:
        stage_cap = 6
        per_worker_gib = 1.0

    ram_budget = max(1, int(max(1.0, ram_gib - 4.0) // per_worker_gib))
    automatic = max(1, min(stage_cap, cpu_budget, ram_budget))

    if requested and requested > 0:
        return max(1, min(requested, stage_cap, cpu_budget, ram_budget))
    return automatic


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


def h5_dataset(handle: h5py.File) -> h5py.Dataset:
    if "avadataset" in handle:
        return handle["avadataset"]
    datasets: list[h5py.Dataset] = []

    def visitor(_name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset):
            datasets.append(obj)

    handle.visititems(visitor)
    if not datasets:
        raise RuntimeError(f"No dataset found in {handle.filename}")
    return datasets[0]


def softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    values = values - values.max(axis=-1, keepdims=True)
    exp_values = np.exp(values)
    denom = np.maximum(exp_values.sum(axis=-1, keepdims=True), 1e-12)
    return (exp_values / denom).astype(np.float32)


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    values = np.maximum(np.asarray(scores, dtype=np.float64), 1e-12)
    values /= np.maximum(values.sum(axis=-1, keepdims=True), 1e-12)
    return values.astype(np.float32)


def temperature_scale(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    clipped = np.clip(probabilities, 1e-9, 1.0)
    return softmax(np.log(clipped) / float(temperature))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (y_true.astype(np.int64), y_pred.astype(np.int64)), 1)
    return matrix


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1, N_CLASSES)
    pred = probs.argmax(axis=1)
    matrix = confusion_matrix(y, pred)

    tp = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )

    confidence = probs.max(axis=1)
    correct = (pred == y).astype(np.float64)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, 16)
    for left, right in zip(edges[:-1], edges[1:]):
        if right == 1.0:
            mask = (confidence >= left) & (confidence <= right)
        else:
            mask = (confidence >= left) & (confidence < right)
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))

    index = np.arange(y.size)
    nll = -float(np.mean(np.log(np.clip(probs[index, y], 1e-9, 1.0))))
    one_hot = np.zeros_like(probs)
    one_hot[index, y] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    return {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1.mean()),
        "event_macro_f1": float(f1[:BACKGROUND_ID].mean()),
        "balanced_accuracy": float(recall.mean()),
        "ece": float(ece),
        "brier": brier,
        "nll": nll,
        "event_prediction_rate": float((pred != BACKGROUND_ID).mean()),
    }


def macro_f1(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    return classification_metrics(y_true, probabilities)["macro_f1"]


# -----------------------------------------------------------------------------
# Data and manifests
# -----------------------------------------------------------------------------

def load_manifest() -> list[dict[str, str]]:
    require_file(MANIFEST_CSV)
    rows = read_csv(MANIFEST_CSV)
    rows.sort(key=lambda row: int(row["dataset_index"]))
    for expected, row in enumerate(rows):
        observed = int(row["dataset_index"])
        if observed != expected:
            raise RuntimeError(f"Manifest index mismatch at row {expected}: {observed}")
    return rows


def split_clip_indices(protocol: str, split: str, manifest: list[dict[str, str]]) -> np.ndarray:
    key = "official_split" if protocol == "official" else "group_split"
    return np.asarray(
        [int(row["dataset_index"]) for row in manifest if row[key] == split],
        dtype=np.int64,
    )


def cache_ready() -> bool:
    return all(path.is_file() for path in (CACHE_VISUAL, CACHE_AUDIO, CACHE_LABELS, CACHE_CLASS, CACHE_META))


def prepare_cache(force: bool = False) -> None:
    ensure_dirs()
    if cache_ready() and not force:
        log("[prepare] Cache already exists; skipping.")
        return

    for path in (VISUAL_H5, AUDIO_H5, LABELS_H5, MANIFEST_CSV):
        require_file(path)

    manifest = load_manifest()
    expected_n = len(manifest)

    log("[prepare] Pooling visual features to (N, 10, 512)...")
    with h5py.File(VISUAL_H5, "r") as handle:
        dataset = h5_dataset(handle)
        if tuple(dataset.shape[:2]) != (expected_n, 10):
            raise RuntimeError(f"Unexpected visual shape: {dataset.shape}")
        visual_out = np.lib.format.open_memmap(
            CACHE_VISUAL,
            mode="w+",
            dtype=np.float32,
            shape=(expected_n, 10, int(dataset.shape[-1])),
        )
        chunk = 32
        for start in range(0, expected_n, chunk):
            end = min(expected_n, start + chunk)
            block = np.asarray(dataset[start:end], dtype=np.float32)
            visual_out[start:end] = block.mean(axis=(2, 3), dtype=np.float32)
            del block
            if start == 0 or end == expected_n or end % 512 == 0:
                log(f"[prepare] visual {end}/{expected_n}")
        visual_out.flush()
        del visual_out

    log("[prepare] Copying audio features...")
    with h5py.File(AUDIO_H5, "r") as handle:
        dataset = h5_dataset(handle)
        if tuple(dataset.shape[:2]) != (expected_n, 10):
            raise RuntimeError(f"Unexpected audio shape: {dataset.shape}")
        audio_out = np.lib.format.open_memmap(
            CACHE_AUDIO,
            mode="w+",
            dtype=np.float32,
            shape=tuple(int(x) for x in dataset.shape),
        )
        chunk = 256
        for start in range(0, expected_n, chunk):
            end = min(expected_n, start + chunk)
            audio_out[start:end] = np.asarray(dataset[start:end], dtype=np.float32)
        audio_out.flush()
        del audio_out

    log("[prepare] Converting one-hot labels to integer labels...")
    with h5py.File(LABELS_H5, "r") as handle:
        dataset = h5_dataset(handle)
        if tuple(dataset.shape) != (expected_n, 10, N_CLASSES):
            raise RuntimeError(f"Unexpected label shape: {dataset.shape}")
        labels_out = np.lib.format.open_memmap(
            CACHE_LABELS,
            mode="w+",
            dtype=np.int16,
            shape=(expected_n, 10),
        )
        chunk = 256
        for start in range(0, expected_n, chunk):
            end = min(expected_n, start + chunk)
            labels_out[start:end] = np.asarray(dataset[start:end]).argmax(axis=2).astype(np.int16)
        labels_out.flush()
        del labels_out

    clip_class = np.asarray([int(row["class_id"]) for row in manifest], dtype=np.int16)
    np.save(CACHE_CLASS, clip_class)

    metadata = {
        "n_clips": expected_n,
        "segments_per_clip": 10,
        "visual_shape": list(np.load(CACHE_VISUAL, mmap_mode="r").shape),
        "audio_shape": list(np.load(CACHE_AUDIO, mmap_mode="r").shape),
        "labels_shape": list(np.load(CACHE_LABELS, mmap_mode="r").shape),
        "background_id": BACKGROUND_ID,
    }
    atomic_json(CACHE_META, metadata)
    log(f"[prepare] Cache created in {CACHE}")


def load_cache() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not cache_ready():
        raise RuntimeError("Cache is missing. Run stage 'prepare' first.")
    visual = np.load(CACHE_VISUAL, mmap_mode="r")
    audio = np.load(CACHE_AUDIO, mmap_mode="r")
    labels = np.load(CACHE_LABELS, mmap_mode="r")
    clip_class = np.load(CACHE_CLASS, mmap_mode="r")
    return audio, visual, labels, clip_class


# -----------------------------------------------------------------------------
# Ridge linear probes
# -----------------------------------------------------------------------------

def model_path(protocol: str, modality: str) -> Path:
    return MODELS / f"{protocol}_{modality}_ridge.npz"


def assemble_features(audio: np.ndarray, visual: np.ndarray, modality: str) -> np.ndarray:
    if modality == "audio":
        return np.asarray(audio, dtype=np.float32)
    if modality == "visual":
        return np.asarray(visual, dtype=np.float32)
    if modality == "concat":
        return np.concatenate(
            [np.asarray(audio, dtype=np.float32), np.asarray(visual, dtype=np.float32)],
            axis=-1,
        )
    raise ValueError(f"Unknown modality: {modality}")


def fit_ridge_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> dict[str, Any]:
    x_train = np.asarray(x_train, dtype=np.float32).reshape(-1, x_train.shape[-1])
    x_val = np.asarray(x_val, dtype=np.float32).reshape(-1, x_val.shape[-1])
    y_train = np.asarray(y_train, dtype=np.int64).reshape(-1)
    y_val = np.asarray(y_val, dtype=np.int64).reshape(-1)

    mean = x_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = x_train.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    x_train_std = (x_train - mean) / std
    x_val_std = (x_val - mean) / std

    x_train_bias = np.concatenate(
        [x_train_std, np.ones((x_train_std.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    x_val_bias = np.concatenate(
        [x_val_std, np.ones((x_val_std.shape[0], 1), dtype=np.float32)],
        axis=1,
    )

    counts = np.bincount(y_train, minlength=N_CLASSES).astype(np.float64)
    class_weights = y_train.size / np.maximum(N_CLASSES * counts, 1.0)
    class_weights = np.clip(class_weights, 0.25, 4.0)
    sample_weights = np.sqrt(class_weights[y_train]).astype(np.float32)

    x_weighted = x_train_bias * sample_weights[:, None]
    targets = np.zeros((y_train.size, N_CLASSES), dtype=np.float32)
    targets[np.arange(y_train.size), y_train] = 1.0
    targets *= sample_weights[:, None]

    gram = (x_weighted.T @ x_weighted).astype(np.float64)
    rhs = (x_weighted.T @ targets).astype(np.float64)
    ridge_identity = np.eye(gram.shape[0], dtype=np.float64)
    ridge_identity[-1, -1] = 0.0

    candidates: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for ridge in RIDGE_GRID:
        weights = np.linalg.solve(gram + float(ridge) * ridge_identity, rhs)
        probabilities = softmax(x_val_bias @ weights)
        metrics = classification_metrics(y_val, probabilities)
        row = {"ridge": float(ridge), **metrics, "weights": weights}
        candidates.append(row)
        if best is None:
            best = row
        elif (row["macro_f1"], -row["nll"]) > (best["macro_f1"], -best["nll"]):
            best = row

    assert best is not None
    return {
        "mean": mean,
        "std": std,
        "weights": np.asarray(best["weights"], dtype=np.float32),
        "ridge": float(best["ridge"]),
        "val_metrics": {key: float(best[key]) for key in classification_metrics(y_val, softmax(x_val_bias @ best["weights"]))},
        "ridge_candidates": [
            {key: float(row[key]) for key in ("ridge", "accuracy", "macro_f1", "event_macro_f1", "nll")}
            for row in candidates
        ],
    }


def save_model(path: Path, model: dict[str, Any], protocol: str, modality: str) -> None:
    np.savez_compressed(
        path,
        mean=model["mean"],
        std=model["std"],
        weights=model["weights"],
        ridge=np.asarray([model["ridge"]], dtype=np.float64),
        protocol=np.asarray([protocol]),
        modality=np.asarray([modality]),
        val_metrics=np.asarray([json.dumps(model["val_metrics"], sort_keys=True)]),
        ridge_candidates=np.asarray([json.dumps(model["ridge_candidates"], sort_keys=True)]),
    )


def load_model(protocol: str, modality: str) -> dict[str, Any]:
    path = model_path(protocol, modality)
    require_file(path)
    with np.load(path, allow_pickle=False) as data:
        return {
            "mean": data["mean"].astype(np.float32),
            "std": data["std"].astype(np.float32),
            "weights": data["weights"].astype(np.float32),
            "ridge": float(data["ridge"][0]),
            "protocol": str(data["protocol"][0]),
            "modality": str(data["modality"][0]),
            "val_metrics": json.loads(str(data["val_metrics"][0])),
        }


def predict_probe(model: dict[str, Any], audio: np.ndarray, visual: np.ndarray) -> np.ndarray:
    features = assemble_features(audio, visual, model["modality"])
    shape = features.shape[:-1]
    flat = features.reshape(-1, features.shape[-1]).astype(np.float32)
    standardized = (flat - model["mean"]) / model["std"]
    with_bias = np.concatenate(
        [standardized, np.ones((standardized.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    probabilities = softmax(with_bias @ model["weights"])
    return probabilities.reshape(*shape, N_CLASSES)


def train_one_probe(protocol: str, modality: str, force: bool = False) -> dict[str, Any]:
    ensure_dirs()
    output = model_path(protocol, modality)
    if output.is_file() and not force:
        model = load_model(protocol, modality)
        return {
            "protocol": protocol,
            "modality": modality,
            "status": "skipped_existing",
            "seconds": 0.0,
            "ridge": model["ridge"],
            **{f"val_{key}": value for key, value in model["val_metrics"].items()},
        }

    start_time = time.time()
    manifest = load_manifest()
    audio, visual, labels, _clip_class = load_cache()
    train_idx = split_clip_indices(protocol, "train", manifest)
    val_idx = split_clip_indices(protocol, "val", manifest)

    x_train = assemble_features(audio[train_idx], visual[train_idx], modality)
    x_val = assemble_features(audio[val_idx], visual[val_idx], modality)
    y_train = np.asarray(labels[train_idx], dtype=np.int16)
    y_val = np.asarray(labels[val_idx], dtype=np.int16)

    model = fit_ridge_probe(x_train, y_train, x_val, y_val)
    save_model(output, model, protocol, modality)
    elapsed = time.time() - start_time

    del x_train, x_val, y_train, y_val
    gc.collect()

    return {
        "protocol": protocol,
        "modality": modality,
        "status": "trained",
        "seconds": round(elapsed, 3),
        "ridge": model["ridge"],
        **{f"val_{key}": value for key, value in model["val_metrics"].items()},
    }


def _train_worker(args: tuple[str, str, bool]) -> dict[str, Any]:
    return train_one_probe(*args)


def train_all(max_workers: int = 0, force: bool = False) -> None:
    ensure_dirs()
    workers = safe_worker_count("train", max_workers)
    tasks = [(protocol, modality, force) for protocol in PROTOCOLS for modality in MODALITIES]
    log(f"[train] {len(tasks)} probe tasks; workers={workers}; BLAS threads/worker={_BLAS_THREADS}")

    rows: list[dict[str, Any]] = []
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        futures = {executor.submit(_train_worker, task): task for task in tasks}
        for future in as_completed(futures):
            protocol, modality, _ = futures[future]
            try:
                row = future.result()
                rows.append(row)
                log(
                    f"[train] done {protocol}/{modality}: status={row['status']} "
                    f"macro_f1={float(row.get('val_macro_f1', float('nan'))):.4f} "
                    f"seconds={row['seconds']}"
                )
            except Exception as exc:
                log(f"[train] FAILED {protocol}/{modality}: {type(exc).__name__}: {exc}")
                raise

    rows.sort(key=lambda row: (row["protocol"], row["modality"]))
    write_csv(REPORTS / "training_summary.csv", rows)


# -----------------------------------------------------------------------------
# AV-AND fusion and tuning
# -----------------------------------------------------------------------------

def geometric_fusion(pa: np.ndarray, pv: np.ndarray) -> np.ndarray:
    return normalize_scores(np.sqrt(np.clip(pa, 1e-9, 1.0) * np.clip(pv, 1e-9, 1.0)))


def js_fusion(pa: np.ndarray, pv: np.ndarray, coefficient: float) -> np.ndarray:
    pa_safe = np.clip(pa, 1e-9, 1.0)
    pv_safe = np.clip(pv, 1e-9, 1.0)
    midpoint = 0.5 * (pa_safe + pv_safe)
    classwise_js = 0.5 * (
        pa_safe * np.log(pa_safe / midpoint) + pv_safe * np.log(pv_safe / midpoint)
    )
    score = np.sqrt(pa_safe * pv_safe) * np.exp(-float(coefficient) * N_CLASSES * classwise_js)
    return normalize_scores(score)


def apply_gate(
    joint: np.ndarray,
    pa: np.ndarray,
    pv: np.ndarray,
    thresholds: tuple[float, float, float] | list[float],
) -> np.ndarray:
    tau_a, tau_v, tau_joint = [float(value) for value in thresholds]
    keep = (
        (pa.max(axis=-1) >= tau_a)
        & (pv.max(axis=-1) >= tau_v)
        & (joint.max(axis=-1) >= tau_joint)
    )
    output = np.asarray(joint, dtype=np.float32).copy()
    rejected = ~keep
    output[rejected] = 0.0
    output[..., BACKGROUND_ID][rejected] = 1.0
    return output


def entropy_weighted_fusion(pa: np.ndarray, pv: np.ndarray) -> np.ndarray:
    pa_safe = np.clip(pa, 1e-9, 1.0)
    pv_safe = np.clip(pv, 1e-9, 1.0)
    normalizer = math.log(N_CLASSES)
    wa = 1.0 - (-np.sum(pa_safe * np.log(pa_safe), axis=-1) / normalizer)
    wv = 1.0 - (-np.sum(pv_safe * np.log(pv_safe), axis=-1) / normalizer)
    denom = np.maximum(wa + wv, 1e-9)
    combined = (wa[..., None] * pa + wv[..., None] * pv) / denom[..., None]
    return normalize_scores(combined)


def max_confidence_fusion(pa: np.ndarray, pv: np.ndarray) -> np.ndarray:
    choose_audio = pa.max(axis=-1) >= pv.max(axis=-1)
    return np.where(choose_audio[..., None], pa, pv).astype(np.float32)


def leakage_rate(y_true: np.ndarray, clean_probs: np.ndarray, changed_probs: np.ndarray) -> float:
    y = y_true.reshape(-1)
    clean_pred = clean_probs.reshape(-1, N_CLASSES).argmax(axis=1)
    changed_pred = changed_probs.reshape(-1, N_CLASSES).argmax(axis=1)
    mask = (y != BACKGROUND_ID) & (clean_pred == y)
    if not mask.any():
        return float("nan")
    return float((changed_pred[mask] == clean_pred[mask]).mean())


def select_threshold_candidate(
    rows: list[dict[str, Any]],
    tolerance: float = 0.01,
) -> dict[str, Any]:
    best_f1 = max(float(row["val_macro_f1"]) for row in rows)
    eligible = [row for row in rows if float(row["val_macro_f1"]) >= best_f1 - tolerance]
    eligible.sort(key=lambda row: (float(row["avg_ulr"]), -float(row["val_macro_f1"])))
    return eligible[0]


def tune_official(force: bool = False) -> None:
    ensure_dirs()
    params_path = TUNING / "avand_params.json"
    tuning_csv = TUNING / "tuning_configs.csv"
    if params_path.is_file() and tuning_csv.is_file() and not force:
        log("[tune] Existing tuning outputs found; skipping.")
        return

    manifest = load_manifest()
    audio, visual, labels, _clip_class = load_cache()
    val_idx = split_clip_indices("official", "val", manifest)
    a = np.asarray(audio[val_idx], dtype=np.float32)
    v = np.asarray(visual[val_idx], dtype=np.float32)
    y = np.asarray(labels[val_idx], dtype=np.int16)

    model_a = load_model("official", "audio")
    model_v = load_model("official", "visual")
    pa = predict_probe(model_a, a, v)
    pv = predict_probe(model_v, a, v)

    removed_a = np.broadcast_to(model_a["mean"], a.shape).copy().astype(np.float32)
    removed_v = np.broadcast_to(model_v["mean"], v.shape).copy().astype(np.float32)
    pa_audio_removed = predict_probe(model_a, removed_a, v)
    pv_audio_removed = predict_probe(model_v, removed_a, v)
    pa_visual_removed = predict_probe(model_a, a, removed_v)
    pv_visual_removed = predict_probe(model_v, a, removed_v)

    rows: list[dict[str, Any]] = []

    best_ta = None
    best_ta_nll = float("inf")
    for temperature in TEMPERATURE_GRID:
        calibrated = temperature_scale(pa, temperature)
        metrics = classification_metrics(y, calibrated)
        rows.append({
            "logical_config": len(rows) + 1,
            "stage": "temperature_audio",
            "candidate": temperature,
            "val_macro_f1": metrics["macro_f1"],
            "val_nll": metrics["nll"],
            "avg_ulr": "",
        })
        if metrics["nll"] < best_ta_nll:
            best_ta_nll = metrics["nll"]
            best_ta = float(temperature)

    best_tv = None
    best_tv_nll = float("inf")
    for temperature in TEMPERATURE_GRID:
        calibrated = temperature_scale(pv, temperature)
        metrics = classification_metrics(y, calibrated)
        rows.append({
            "logical_config": len(rows) + 1,
            "stage": "temperature_visual",
            "candidate": temperature,
            "val_macro_f1": metrics["macro_f1"],
            "val_nll": metrics["nll"],
            "avg_ulr": "",
        })
        if metrics["nll"] < best_tv_nll:
            best_tv_nll = metrics["nll"]
            best_tv = float(temperature)

    assert best_ta is not None and best_tv is not None
    pa_cal = temperature_scale(pa, best_ta)
    pv_cal = temperature_scale(pv, best_tv)

    best_lambda = None
    best_lambda_key: tuple[float, float] | None = None
    for coefficient in LAMBDA_GRID:
        joint = js_fusion(pa_cal, pv_cal, coefficient)
        metrics = classification_metrics(y, joint)
        rows.append({
            "logical_config": len(rows) + 1,
            "stage": "lambda",
            "candidate": coefficient,
            "val_macro_f1": metrics["macro_f1"],
            "val_nll": metrics["nll"],
            "avg_ulr": "",
        })
        key = (metrics["macro_f1"], -metrics["nll"])
        if best_lambda_key is None or key > best_lambda_key:
            best_lambda_key = key
            best_lambda = float(coefficient)

    assert best_lambda is not None

    gate_rows: list[dict[str, Any]] = []
    clean_geo = geometric_fusion(pa, pv)
    removed_audio_geo = geometric_fusion(pa_audio_removed, pv_audio_removed)
    removed_visual_geo = geometric_fusion(pa_visual_removed, pv_visual_removed)
    for thresholds in THRESHOLD_CANDIDATES:
        clean = apply_gate(clean_geo, pa, pv, thresholds)
        changed_a = apply_gate(removed_audio_geo, pa_audio_removed, pv_audio_removed, thresholds)
        changed_v = apply_gate(removed_visual_geo, pa_visual_removed, pv_visual_removed, thresholds)
        metrics = classification_metrics(y, clean)
        avg_ulr = float(np.nanmean([
            leakage_rate(y, clean, changed_a),
            leakage_rate(y, clean, changed_v),
        ]))
        row = {
            "logical_config": len(rows) + 1,
            "stage": "gate_threshold",
            "candidate": json.dumps(thresholds),
            "val_macro_f1": metrics["macro_f1"],
            "val_nll": metrics["nll"],
            "avg_ulr": avg_ulr,
            "thresholds": list(thresholds),
        }
        rows.append({key: value for key, value in row.items() if key != "thresholds"})
        gate_rows.append(row)
    selected_gate = select_threshold_candidate(gate_rows)

    full_rows: list[dict[str, Any]] = []
    pa_ar_cal = temperature_scale(pa_audio_removed, best_ta)
    pv_ar_cal = temperature_scale(pv_audio_removed, best_tv)
    pa_vr_cal = temperature_scale(pa_visual_removed, best_ta)
    pv_vr_cal = temperature_scale(pv_visual_removed, best_tv)
    clean_full_joint = js_fusion(pa_cal, pv_cal, best_lambda)
    removed_audio_full_joint = js_fusion(pa_ar_cal, pv_ar_cal, best_lambda)
    removed_visual_full_joint = js_fusion(pa_vr_cal, pv_vr_cal, best_lambda)
    for thresholds in THRESHOLD_CANDIDATES:
        clean = apply_gate(clean_full_joint, pa_cal, pv_cal, thresholds)
        changed_a = apply_gate(removed_audio_full_joint, pa_ar_cal, pv_ar_cal, thresholds)
        changed_v = apply_gate(removed_visual_full_joint, pa_vr_cal, pv_vr_cal, thresholds)
        metrics = classification_metrics(y, clean)
        avg_ulr = float(np.nanmean([
            leakage_rate(y, clean, changed_a),
            leakage_rate(y, clean, changed_v),
        ]))
        row = {
            "logical_config": len(rows) + 1,
            "stage": "full_threshold",
            "candidate": json.dumps(thresholds),
            "val_macro_f1": metrics["macro_f1"],
            "val_nll": metrics["nll"],
            "avg_ulr": avg_ulr,
            "thresholds": list(thresholds),
        }
        rows.append({key: value for key, value in row.items() if key != "thresholds"})
        full_rows.append(row)
    selected_full = select_threshold_candidate(full_rows)

    if len(rows) != 28:
        raise RuntimeError(f"Expected 28 tuning configurations, found {len(rows)}")

    params = {
        "tuned_on": "official_validation",
        "reuse_on_group_split": True,
        "temperature_audio": best_ta,
        "temperature_visual": best_tv,
        "lambda_js": best_lambda,
        "gate_thresholds": selected_gate["thresholds"],
        "full_thresholds": selected_full["thresholds"],
        "logical_tuning_configs": len(rows),
    }
    write_csv(tuning_csv, rows)
    atomic_json(params_path, params)
    log(f"[tune] Completed 28 logical tuning configurations: {params}")


def load_params() -> dict[str, Any]:
    path = TUNING / "avand_params.json"
    require_file(path)
    return json.loads(path.read_text(encoding="utf-8"))


def all_method_probabilities(
    pa: np.ndarray,
    pv: np.ndarray,
    pconcat: np.ndarray,
    params: dict[str, Any],
) -> dict[str, np.ndarray]:
    average = normalize_scores(0.5 * (pa + pv))
    product = normalize_scores(pa * pv)
    geometric = geometric_fusion(pa, pv)
    js_joint = js_fusion(pa, pv, float(params["lambda_js"]))
    gated = apply_gate(geometric, pa, pv, params["gate_thresholds"])

    pa_cal = temperature_scale(pa, float(params["temperature_audio"]))
    pv_cal = temperature_scale(pv, float(params["temperature_visual"]))
    full_joint = js_fusion(pa_cal, pv_cal, float(params["lambda_js"]))
    full = apply_gate(full_joint, pa_cal, pv_cal, params["full_thresholds"])

    return {
        "audio_only": pa,
        "visual_only": pv,
        "concat": pconcat,
        "average": average,
        "max_confidence": max_confidence_fusion(pa, pv),
        "product": product,
        "entropy_weighted": entropy_weighted_fusion(pa, pv),
        "avand_geometric": geometric,
        "avand_js": js_joint,
        "avand_gate": gated,
        "avand_full": full,
    }


# -----------------------------------------------------------------------------
# Counterfactual conditions and evaluation
# -----------------------------------------------------------------------------

def condition_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {"name": "clean", "kind": "clean", "seed": None},
        {"name": "audio_remove", "kind": "audio_remove", "seed": None},
        {"name": "visual_remove", "kind": "visual_remove", "seed": None},
    ]
    for modality in ("audio", "visual"):
        for relation in ("cross", "same"):
            for seed in (42, 43, 44):
                specs.append({
                    "name": f"{modality}_swap_{relation}_s{seed}",
                    "kind": f"{modality}_swap_{relation}",
                    "seed": seed,
                })
    for shift in (1, 2, 3):
        specs.append({"name": f"audio_shift_{shift}", "kind": "audio_shift", "shift": shift, "seed": None})
    if len(specs) != 18:
        raise RuntimeError(f"Expected 18 conditions, found {len(specs)}")
    return specs


def donor_mapping(classes: np.ndarray, relation: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    classes = np.asarray(classes, dtype=np.int64)
    all_indices = np.arange(classes.size, dtype=np.int64)
    by_class: dict[int, np.ndarray] = {
        class_id: np.flatnonzero(classes == class_id)
        for class_id in np.unique(classes)
    }
    mapping = np.empty(classes.size, dtype=np.int64)
    for index, class_id in enumerate(classes):
        if relation == "same":
            candidates = by_class[int(class_id)]
            candidates = candidates[candidates != index]
        elif relation == "cross":
            candidates = all_indices[classes != class_id]
        else:
            raise ValueError(relation)
        if candidates.size == 0:
            mapping[index] = index
        else:
            mapping[index] = int(rng.choice(candidates))
    return mapping


def apply_condition(
    spec: dict[str, Any],
    audio: np.ndarray,
    visual: np.ndarray,
    clip_classes: np.ndarray,
    audio_mean: np.ndarray,
    visual_mean: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    kind = spec["kind"]
    a = np.asarray(audio, dtype=np.float32)
    v = np.asarray(visual, dtype=np.float32)
    destructive = False

    if kind == "clean":
        return a, v, destructive

    if kind == "audio_remove":
        destructive = True
        return np.broadcast_to(audio_mean, a.shape).copy().astype(np.float32), v, destructive

    if kind == "visual_remove":
        destructive = True
        return a, np.broadcast_to(visual_mean, v.shape).copy().astype(np.float32), destructive

    if kind.startswith("audio_swap_"):
        relation = kind.rsplit("_", 1)[-1]
        mapping = donor_mapping(clip_classes, relation, int(spec["seed"]))
        destructive = relation == "cross"
        return np.asarray(a[mapping], dtype=np.float32), v, destructive

    if kind.startswith("visual_swap_"):
        relation = kind.rsplit("_", 1)[-1]
        mapping = donor_mapping(clip_classes, relation, int(spec["seed"]))
        destructive = relation == "cross"
        return a, np.asarray(v[mapping], dtype=np.float32), destructive

    if kind == "audio_shift":
        shift = int(spec["shift"])
        shifted = np.broadcast_to(audio_mean, a.shape).copy().astype(np.float32)
        shifted[:, shift:, :] = a[:, :-shift, :]
        return shifted, v, destructive

    raise ValueError(f"Unknown condition: {spec}")


def clean_ref_path(protocol: str) -> Path:
    return CLEAN_REFS / f"{protocol}_clean_predictions.npz"


def result_path(protocol: str, condition_name: str) -> Path:
    return TASK_RESULTS / f"{protocol}__{condition_name}.csv"


def compute_clean_reference(protocol: str, methods: dict[str, np.ndarray]) -> None:
    arrays = {method: methods[method].argmax(axis=-1).astype(np.int16) for method in METHODS}
    np.savez_compressed(clean_ref_path(protocol), **arrays)


def load_clean_reference(protocol: str) -> dict[str, np.ndarray]:
    path = clean_ref_path(protocol)
    require_file(path)
    with np.load(path, allow_pickle=False) as data:
        return {method: data[method].astype(np.int16) for method in METHODS}


def evaluate_one_condition(protocol: str, spec: dict[str, Any], force: bool = False) -> dict[str, Any]:
    ensure_dirs()
    output = result_path(protocol, spec["name"])
    can_skip = output.is_file() and not force
    if spec["kind"] == "clean" and not clean_ref_path(protocol).is_file():
        can_skip = False
    if can_skip:
        return {
            "protocol": protocol,
            "condition": spec["name"],
            "status": "skipped_existing",
            "logical_runs": len(METHODS),
            "seconds": 0.0,
        }

    started = time.time()
    manifest = load_manifest()
    audio_all, visual_all, labels_all, class_all = load_cache()
    test_idx = split_clip_indices(protocol, "test", manifest)

    audio = np.asarray(audio_all[test_idx], dtype=np.float32)
    visual = np.asarray(visual_all[test_idx], dtype=np.float32)
    labels = np.asarray(labels_all[test_idx], dtype=np.int16)
    classes = np.asarray(class_all[test_idx], dtype=np.int16)

    model_a = load_model(protocol, "audio")
    model_v = load_model(protocol, "visual")
    model_c = load_model(protocol, "concat")
    params = load_params()

    changed_audio, changed_visual, destructive = apply_condition(
        spec,
        audio,
        visual,
        classes,
        model_a["mean"],
        model_v["mean"],
    )

    pa = predict_probe(model_a, changed_audio, changed_visual)
    pv = predict_probe(model_v, changed_audio, changed_visual)
    pc = predict_probe(model_c, changed_audio, changed_visual)
    method_probs = all_method_probabilities(pa, pv, pc, params)

    if spec["kind"] == "clean":
        compute_clean_reference(protocol, method_probs)
        clean_refs = {method: method_probs[method].argmax(axis=-1) for method in METHODS}
    else:
        clean_refs = load_clean_reference(protocol)

    y_flat = labels.reshape(-1)
    rows: list[dict[str, Any]] = []
    for method in METHODS:
        probs = method_probs[method]
        pred = probs.argmax(axis=-1)
        metrics = classification_metrics(labels, probs)
        clean_pred = clean_refs[method]

        clean_correct_event = (
            (labels != BACKGROUND_ID)
            & (clean_pred == labels)
        )
        if clean_correct_event.any():
            clean_correct_retention = float((pred[clean_correct_event] == clean_pred[clean_correct_event]).mean())
        else:
            clean_correct_retention = float("nan")

        prediction_retention = float((pred == clean_pred).mean())
        rejection_accuracy = float((pred == BACKGROUND_ID).mean()) if destructive else float("nan")
        cf_fpr = float((pred != BACKGROUND_ID).mean()) if destructive else float("nan")
        if destructive and clean_correct_event.any():
            cf_fpr_on_clean_events = float((pred[clean_correct_event] != BACKGROUND_ID).mean())
        else:
            cf_fpr_on_clean_events = float("nan")

        is_removal = spec["kind"] in ("audio_remove", "visual_remove")
        is_same_swap = "swap_same" in spec["kind"]
        is_cross_swap = "swap_cross" in spec["kind"]
        is_shift = spec["kind"] == "audio_shift"

        row = {
            "protocol": protocol,
            "condition": spec["name"],
            "condition_kind": spec["kind"],
            "seed": "" if spec.get("seed") is None else spec["seed"],
            "shift": "" if spec.get("shift") is None else spec["shift"],
            "method": method,
            "n_clips": int(test_idx.size),
            "n_segments": int(y_flat.size),
            **metrics,
            "prediction_retention": prediction_retention if spec["kind"] != "clean" else float("nan"),
            "clean_correct_event_retention": clean_correct_retention if spec["kind"] != "clean" else float("nan"),
            "unimodal_leakage_rate": clean_correct_retention if is_removal else float("nan"),
            "same_class_retention": clean_correct_retention if is_same_swap else float("nan"),
            "shift_retention": clean_correct_retention if is_shift else float("nan"),
            "cf_rejection_accuracy": rejection_accuracy,
            "cf_fpr": cf_fpr if (is_removal or is_cross_swap) else float("nan"),
            "cf_fpr_on_clean_events": cf_fpr_on_clean_events if (is_removal or is_cross_swap) else float("nan"),
            "destructive": int(destructive),
        }
        rows.append(row)

    write_csv(output, rows)
    elapsed = time.time() - started
    return {
        "protocol": protocol,
        "condition": spec["name"],
        "status": "completed",
        "logical_runs": len(rows),
        "seconds": round(elapsed, 3),
    }


def _eval_worker(args: tuple[str, dict[str, Any], bool]) -> dict[str, Any]:
    return evaluate_one_condition(*args)


def run_task_batch(
    tasks: list[tuple[str, dict[str, Any], bool]],
    workers: int,
    label: str,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        futures = {executor.submit(_eval_worker, task): task for task in tasks}
        total = len(futures)
        completed = 0
        for future in as_completed(futures):
            protocol, spec, _force = futures[future]
            try:
                row = future.result()
                results.append(row)
                completed += 1
                log(
                    f"[{label}] {completed}/{total} {protocol}/{spec['name']} "
                    f"status={row['status']} logical={row['logical_runs']} seconds={row['seconds']}"
                )
            except Exception as exc:
                log(f"[{label}] FAILED {protocol}/{spec['name']}: {type(exc).__name__}: {exc}")
                raise
    return results


def evaluate_all(max_workers: int = 0, force: bool = False) -> None:
    ensure_dirs()
    specs = condition_specs()
    workers = safe_worker_count("eval", max_workers)
    log(f"[evaluate] 2 protocols x 18 conditions x 11 methods = 396 logical runs")
    log(f"[evaluate] physical condition tasks=36; workers={workers}; BLAS threads/worker={_BLAS_THREADS}")

    clean_spec = next(spec for spec in specs if spec["name"] == "clean")
    clean_tasks = [(protocol, clean_spec, force) for protocol in PROTOCOLS]
    clean_results = run_task_batch(clean_tasks, min(workers, 2), "clean")

    remaining = [spec for spec in specs if spec["name"] != "clean"]
    tasks = [(protocol, spec, force) for protocol in PROTOCOLS for spec in remaining]
    other_results = run_task_batch(tasks, workers, "evaluate")

    physical_rows = clean_results + other_results
    physical_rows.sort(key=lambda row: (row["protocol"], row["condition"]))
    write_csv(REPORTS / "physical_task_summary.csv", physical_rows)


# -----------------------------------------------------------------------------
# Collection and paper-facing summaries
# -----------------------------------------------------------------------------

def float_or_nan(value: str | float | int) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def nanmean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(array)) if array.size and not np.all(np.isnan(array)) else float("nan")


def nanmin(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(np.nanmin(array)) if array.size and not np.all(np.isnan(array)) else float("nan")


def summarize_results() -> None:
    ensure_dirs()
    specs = condition_specs()
    missing = [
        result_path(protocol, spec["name"])
        for protocol in PROTOCOLS
        for spec in specs
        if not result_path(protocol, spec["name"]).is_file()
    ]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} task result files; first missing: {missing[0]}")

    rows: list[dict[str, str]] = []
    for protocol in PROTOCOLS:
        for spec in specs:
            rows.extend(read_csv(result_path(protocol, spec["name"])))

    rows.sort(key=lambda row: (row["protocol"], row["method"], row["condition"]))
    write_csv(REPORTS / "all_results.csv", rows)

    expected = len(PROTOCOLS) * len(specs) * len(METHODS)
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} logical result rows, found {len(rows)}")

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["protocol"], row["method"])].append(row)

    summary_rows: list[dict[str, Any]] = []
    for (protocol, method), group in sorted(grouped.items()):
        by_condition = {row["condition"]: row for row in group}
        clean = by_condition["clean"]
        audio_remove = by_condition["audio_remove"]
        visual_remove = by_condition["visual_remove"]
        cross_rows = [row for row in group if "swap_cross" in row["condition_kind"]]
        same_rows = [row for row in group if "swap_same" in row["condition_kind"]]
        shift_rows = [row for row in group if row["condition_kind"] == "audio_shift"]
        nondestructive_rows = [
            row for row in group
            if row["condition_kind"] in ("clean", "audio_shift") or "swap_same" in row["condition_kind"]
        ]
        destructive_rows = [row for row in group if int(row["destructive"]) == 1]

        summary_rows.append({
            "protocol": protocol,
            "method": method,
            "clean_accuracy": float_or_nan(clean["accuracy"]),
            "clean_macro_f1": float_or_nan(clean["macro_f1"]),
            "clean_event_macro_f1": float_or_nan(clean["event_macro_f1"]),
            "clean_balanced_accuracy": float_or_nan(clean["balanced_accuracy"]),
            "clean_ece": float_or_nan(clean["ece"]),
            "clean_brier": float_or_nan(clean["brier"]),
            "audio_removal_ulr": float_or_nan(audio_remove["unimodal_leakage_rate"]),
            "visual_removal_ulr": float_or_nan(visual_remove["unimodal_leakage_rate"]),
            "mean_ulr": nanmean([
                float_or_nan(audio_remove["unimodal_leakage_rate"]),
                float_or_nan(visual_remove["unimodal_leakage_rate"]),
            ]),
            "cross_swap_cf_fpr": nanmean([float_or_nan(row["cf_fpr"]) for row in cross_rows]),
            "cross_swap_cf_fpr_on_clean_events": nanmean([
                float_or_nan(row["cf_fpr_on_clean_events"]) for row in cross_rows
            ]),
            "same_class_retention": nanmean([
                float_or_nan(row["same_class_retention"]) for row in same_rows
            ]),
            "shift_retention": nanmean([
                float_or_nan(row["shift_retention"]) for row in shift_rows
            ]),
            "shift_macro_f1_min": nanmin([float_or_nan(row["macro_f1"]) for row in shift_rows]),
            "worst_nondestructive_macro_f1": nanmin([
                float_or_nan(row["macro_f1"]) for row in nondestructive_rows
            ]),
            "mean_destructive_rejection_accuracy": nanmean([
                float_or_nan(row["cf_rejection_accuracy"]) for row in destructive_rows
            ]),
        })

    write_csv(REPORTS / "main_summary.csv", summary_rows)

    run_manifest: list[dict[str, Any]] = []
    run_id = 0
    for protocol in PROTOCOLS:
        for spec in specs:
            for method in METHODS:
                run_id += 1
                run_manifest.append({
                    "logical_run_id": run_id,
                    "protocol": protocol,
                    "condition": spec["name"],
                    "method": method,
                    "status": "completed",
                })
    write_csv(REPORTS / "run_manifest.csv", run_manifest)

    report = {
        "probe_training_tasks": len(PROTOCOLS) * len(MODALITIES),
        "logical_evaluation_runs": expected,
        "logical_tuning_configs": int(load_params()["logical_tuning_configs"]),
        "logical_total": len(PROTOCOLS) * len(MODALITIES) + expected + int(load_params()["logical_tuning_configs"]),
        "physical_condition_tasks": len(PROTOCOLS) * len(specs),
        "protocols": list(PROTOCOLS),
        "methods": list(METHODS),
        "conditions": [spec["name"] for spec in specs],
    }
    atomic_json(REPORTS / "experiment_counts.json", report)

    log("[summarize] Completed.")
    log(f"[summarize] probe training tasks: {report['probe_training_tasks']}")
    log(f"[summarize] logical evaluation runs: {report['logical_evaluation_runs']}")
    log(f"[summarize] logical tuning configs: {report['logical_tuning_configs']}")
    log(f"[summarize] logical total: {report['logical_total']}")
    log(f"[summarize] main table: {REPORTS / 'main_summary.csv'}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def print_plan(max_workers: int) -> None:
    train_workers = safe_worker_count("train", max_workers)
    eval_workers = safe_worker_count("eval", max_workers)
    log("=== AV-AND CPU PLAN ===")
    log(f"root: {ROOT}")
    log(f"CPU count: {os.cpu_count() or 1}")
    log(f"available RAM: {read_available_ram_gib():.1f} GiB")
    try:
        log(f"1-minute load average: {os.getloadavg()[0]:.2f}")
    except Exception:
        pass
    log(f"safe train workers: {train_workers}")
    log(f"safe evaluation workers: {eval_workers}")
    log(f"BLAS threads per worker: {_BLAS_THREADS}")
    log("training tasks: 6")
    log("tuning configurations: 28")
    log("evaluation: 2 protocols x 18 conditions x 11 methods = 396")
    log("logical total: 430")
    log("execution is foreground and resumable; existing outputs are skipped")


def main() -> None:
    parser = argparse.ArgumentParser(description="AV-AND CPU-only experiment pipeline")
    parser.add_argument(
        "--stage",
        choices=("all", "prepare", "train", "tune", "evaluate", "summarize", "plan"),
        default="plan",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=0,
        help="Upper bound; 0 selects a conservative value from CPU load and available RAM.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute outputs instead of resuming from existing files.",
    )
    args = parser.parse_args()

    ensure_dirs()
    print_plan(args.max_workers)
    if args.stage == "plan":
        return

    try:
        if args.stage in ("all", "prepare"):
            prepare_cache(force=args.force)
        if args.stage in ("all", "train"):
            train_all(max_workers=args.max_workers, force=args.force)
        if args.stage in ("all", "tune"):
            tune_official(force=args.force)
        if args.stage in ("all", "evaluate"):
            evaluate_all(max_workers=args.max_workers, force=args.force)
        if args.stage in ("all", "summarize"):
            summarize_results()
    except KeyboardInterrupt:
        log("[stop] Interrupted safely. Completed cache, models, and task CSV files were preserved.")


if __name__ == "__main__":
    main()
