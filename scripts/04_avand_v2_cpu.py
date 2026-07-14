#!/usr/bin/env python3
from __future__ import annotations

import os

# Keep every worker single-threaded at the BLAS level. Parallelism is handled
# by the process pool, which avoids CPU oversubscription on shared machines.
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
import importlib.util
import json
import math
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np


# -----------------------------------------------------------------------------
# Project layout and v1 core
# -----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
V1_PATH = ROOT / "scripts" / "03_avand_cpu_pipeline.py"

V2_ROOT = ROOT / "outputs" / "v2"
V2_TUNING = V2_ROOT / "tuning"
V2_TASK_RESULTS = V2_ROOT / "task_results"
V2_CLEAN_REFS = V2_ROOT / "clean_refs"
V2_REPORTS = V2_ROOT / "reports"
V2_LOGS = V2_ROOT / "logs"

METHODS_V2 = (
    "avand_v2_full",
    "avand_v2_no_js",
    "avand_v2_no_agreement",
)

COVERAGE_TARGETS = (0.70, 0.80, 0.90, 0.95)
F1_TOLERANCE = 0.01
MIN_CONFLICT_REJECTION_GAIN = 0.10
TUNING_SEED = 42


def _load_v1_core() -> Any:
    if not V1_PATH.is_file():
        raise FileNotFoundError(
            f"Required v1 pipeline not found: {V1_PATH}\n"
            "Place 03_avand_cpu_pipeline.py in ~/AV-AND/scripts/."
        )
    spec = importlib.util.spec_from_file_location("avand_v1_core", V1_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import v1 core from {V1_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


v1 = _load_v1_core()


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------


def log(message: str) -> None:
    print(message, flush=True)


def ensure_dirs() -> None:
    for path in (
        V2_ROOT,
        V2_TUNING,
        V2_TASK_RESULTS,
        V2_CLEAN_REFS,
        V2_REPORTS,
        V2_LOGS,
    ):
        path.mkdir(parents=True, exist_ok=True)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> None:
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def float_or_nan(value: str | float | int) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def nanmean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or np.all(np.isnan(array)):
        return float("nan")
    return float(np.nanmean(array))


def nanmin(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or np.all(np.isnan(array)):
        return float("nan")
    return float(np.nanmin(array))


def safe_eval_workers(requested: int = 0) -> int:
    # Reuse the tested dynamic policy from v1, then cap v2 at four workers.
    automatic = int(v1.safe_worker_count("eval", requested))
    return max(1, min(4, automatic))


def require_v1_assets() -> None:
    required = [
        v1.CACHE_AUDIO,
        v1.CACHE_VISUAL,
        v1.CACHE_LABELS,
        v1.CACHE_CLASS,
        v1.MANIFEST_CSV,
        v1.TUNING / "avand_params.json",
    ]
    for protocol in v1.PROTOCOLS:
        for modality in v1.MODALITIES:
            required.append(v1.model_path(protocol, modality))
    missing = [path for path in required if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(
            "V2 reuses the completed v1 cache and probes. Missing files:\n"
            + "\n".join(str(path) for path in missing[:20])
        )


# -----------------------------------------------------------------------------
# AV-AND v2 reliability and coverage-constrained event gate
# -----------------------------------------------------------------------------


def global_js_divergence(pa: np.ndarray, pv: np.ndarray) -> np.ndarray:
    pa_safe = np.clip(np.asarray(pa, dtype=np.float64), 1e-9, 1.0)
    pv_safe = np.clip(np.asarray(pv, dtype=np.float64), 1e-9, 1.0)
    midpoint = 0.5 * (pa_safe + pv_safe)
    divergence = 0.5 * np.sum(
        pa_safe * np.log(pa_safe / midpoint)
        + pv_safe * np.log(pv_safe / midpoint),
        axis=-1,
    )
    # Jensen-Shannon divergence is bounded by ln(2).
    return np.clip(divergence / math.log(2.0), 0.0, 1.0).astype(np.float32)


def calibrated_modalities(
    pa: np.ndarray,
    pv: np.ndarray,
    base_params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    pa_cal = v1.temperature_scale(pa, float(base_params["temperature_audio"]))
    pv_cal = v1.temperature_scale(pv, float(base_params["temperature_visual"]))
    return pa_cal, pv_cal


def joint_and_reliability(
    pa: np.ndarray,
    pv: np.ndarray,
    variant: str,
    base_params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    if variant not in METHODS_V2:
        raise ValueError(f"Unknown v2 variant: {variant}")

    pa_cal, pv_cal = calibrated_modalities(pa, pv, base_params)

    if variant == "avand_v2_no_js":
        joint = v1.geometric_fusion(pa_cal, pv_cal)
    else:
        joint = v1.js_fusion(
            pa_cal,
            pv_cal,
            float(base_params["lambda_js"]),
        )

    predicted_class = joint.argmax(axis=-1)
    gather_index = predicted_class[..., None]
    support_a = np.take_along_axis(pa_cal, gather_index, axis=-1)[..., 0]
    support_v = np.take_along_axis(pv_cal, gather_index, axis=-1)[..., 0]
    bilateral_support = np.sqrt(
        np.clip(support_a, 1e-12, 1.0)
        * np.clip(support_v, 1e-12, 1.0)
    )
    joint_confidence = joint.max(axis=-1)

    # The score is used only for ranking event decisions, so a monotone,
    # bounded reliability score is sufficient.
    reliability = (
        0.55 * bilateral_support
        + 0.45 * joint_confidence
    ).astype(np.float32)

    if variant != "avand_v2_no_js":
        js_norm = global_js_divergence(pa_cal, pv_cal)
        reliability *= np.exp(-2.0 * js_norm).astype(np.float32)

    if variant != "avand_v2_no_agreement":
        top_audio = pa_cal.argmax(axis=-1)
        top_visual = pv_cal.argmax(axis=-1)
        agreement_factor = np.where(
            top_audio == top_visual,
            1.0,
            0.35,
        ).astype(np.float32)
        reliability *= agreement_factor

    return joint.astype(np.float32), np.clip(reliability, 0.0, 1.0)


def event_decision_mask(probabilities: np.ndarray) -> np.ndarray:
    return probabilities.argmax(axis=-1) != v1.BACKGROUND_ID


def threshold_for_coverage(
    joint: np.ndarray,
    reliability: np.ndarray,
    target_coverage: float,
) -> float:
    event_mask = event_decision_mask(joint)
    event_scores = np.asarray(reliability[event_mask], dtype=np.float64)
    if event_scores.size == 0:
        return float("inf")
    quantile = max(0.0, min(1.0, 1.0 - float(target_coverage)))
    return float(np.quantile(event_scores, quantile, method="lower"))


def apply_event_gate(
    joint: np.ndarray,
    reliability: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, dict[str, float]]:
    output = np.asarray(joint, dtype=np.float32).copy()
    predicted = output.argmax(axis=-1)
    event_mask = predicted != v1.BACKGROUND_ID
    accepted_event = event_mask & (reliability >= float(threshold))
    rejected_event = event_mask & ~accepted_event

    output[rejected_event] = 0.0
    output[..., v1.BACKGROUND_ID][rejected_event] = 1.0

    event_count = int(event_mask.sum())
    accepted_count = int(accepted_event.sum())
    coverage = (
        float(accepted_count / event_count)
        if event_count > 0
        else 1.0
    )
    return output, {
        "event_decisions_before_gate": event_count,
        "event_decisions_accepted": accepted_count,
        "event_coverage": coverage,
        "event_rejection_rate": 1.0 - coverage,
    }


def clean_correct_event_mask(
    labels: np.ndarray,
    clean_ungated: np.ndarray,
) -> np.ndarray:
    pred = clean_ungated.argmax(axis=-1)
    return (labels != v1.BACKGROUND_ID) & (pred == labels)


def rejection_on_mask(probabilities: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return float("nan")
    pred = probabilities.argmax(axis=-1)
    return float((pred[mask] == v1.BACKGROUND_ID).mean())


def retention_on_mask(
    clean_probabilities: np.ndarray,
    changed_probabilities: np.ndarray,
    mask: np.ndarray,
) -> float:
    if not mask.any():
        return float("nan")
    clean_pred = clean_probabilities.argmax(axis=-1)
    changed_pred = changed_probabilities.argmax(axis=-1)
    return float((changed_pred[mask] == clean_pred[mask]).mean())


# -----------------------------------------------------------------------------
# V2 tuning: 2 protocols x 3 variants x 4 coverages = 24 logical configs
# -----------------------------------------------------------------------------


def tuning_condition_specs() -> list[dict[str, Any]]:
    return [
        {"name": "clean", "kind": "clean", "seed": None},
        {"name": "audio_remove", "kind": "audio_remove", "seed": None},
        {"name": "visual_remove", "kind": "visual_remove", "seed": None},
        {
            "name": f"audio_swap_cross_s{TUNING_SEED}",
            "kind": "audio_swap_cross",
            "seed": TUNING_SEED,
        },
        {
            "name": f"visual_swap_cross_s{TUNING_SEED}",
            "kind": "visual_swap_cross",
            "seed": TUNING_SEED,
        },
    ]


def predict_modalities_for_condition(
    spec: dict[str, Any],
    audio: np.ndarray,
    visual: np.ndarray,
    classes: np.ndarray,
    model_a: dict[str, Any],
    model_v: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    changed_audio, changed_visual, _destructive = v1.apply_condition(
        spec,
        audio,
        visual,
        classes,
        model_a["mean"],
        model_v["mean"],
    )
    pa = v1.predict_probe(model_a, changed_audio, changed_visual)
    pv = v1.predict_probe(model_v, changed_audio, changed_visual)
    return pa, pv


def tune_protocol(protocol: str, force: bool = False) -> dict[str, Any]:
    ensure_dirs()
    output_csv = V2_TUNING / f"{protocol}_tuning_configs.csv"
    output_json = V2_TUNING / f"{protocol}_selected_params.json"

    if output_csv.is_file() and output_json.is_file() and not force:
        payload = json.loads(output_json.read_text(encoding="utf-8"))
        return {
            "protocol": protocol,
            "status": "skipped_existing",
            "logical_configs": 12,
            "stop_rule_passed": bool(payload["protocol_stop_rule_passed"]),
            "seconds": 0.0,
        }

    started = time.time()
    manifest = v1.load_manifest()
    audio_all, visual_all, labels_all, class_all = v1.load_cache()
    val_idx = v1.split_clip_indices(protocol, "val", manifest)

    audio = np.asarray(audio_all[val_idx], dtype=np.float32)
    visual = np.asarray(visual_all[val_idx], dtype=np.float32)
    labels = np.asarray(labels_all[val_idx], dtype=np.int16)
    classes = np.asarray(class_all[val_idx], dtype=np.int16)

    model_a = v1.load_model(protocol, "audio")
    model_v = v1.load_model(protocol, "visual")
    base_params = v1.load_params()

    predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for spec in tuning_condition_specs():
        predictions[spec["name"]] = predict_modalities_for_condition(
            spec,
            audio,
            visual,
            classes,
            model_a,
            model_v,
        )

    rows: list[dict[str, Any]] = []
    selected: dict[str, Any] = {}

    for variant in METHODS_V2:
        pa_clean, pv_clean = predictions["clean"]
        clean_joint, clean_reliability = joint_and_reliability(
            pa_clean,
            pv_clean,
            variant,
            base_params,
        )
        baseline_metrics = v1.classification_metrics(labels, clean_joint)
        base_event_f1 = float(baseline_metrics["event_macro_f1"])
        reference_mask = clean_correct_event_mask(labels, clean_joint)

        condition_ungated: dict[str, np.ndarray] = {}
        condition_reliability: dict[str, np.ndarray] = {}
        for condition_name, (pa_changed, pv_changed) in predictions.items():
            joint_changed, reliability_changed = joint_and_reliability(
                pa_changed,
                pv_changed,
                variant,
                base_params,
            )
            condition_ungated[condition_name] = joint_changed
            condition_reliability[condition_name] = reliability_changed

        cross_names = [
            f"audio_swap_cross_s{TUNING_SEED}",
            f"visual_swap_cross_s{TUNING_SEED}",
        ]
        removal_names = ["audio_remove", "visual_remove"]

        baseline_cross_rejection = nanmean([
            rejection_on_mask(condition_ungated[name], reference_mask)
            for name in cross_names
        ])
        baseline_removal_rejection = nanmean([
            rejection_on_mask(condition_ungated[name], reference_mask)
            for name in removal_names
        ])

        variant_rows: list[dict[str, Any]] = []
        for target in COVERAGE_TARGETS:
            threshold = threshold_for_coverage(
                clean_joint,
                clean_reliability,
                target,
            )
            clean_gated, gate_stats = apply_event_gate(
                clean_joint,
                clean_reliability,
                threshold,
            )
            clean_metrics = v1.classification_metrics(labels, clean_gated)

            changed_gated: dict[str, np.ndarray] = {}
            for condition_name in predictions:
                gated, _stats = apply_event_gate(
                    condition_ungated[condition_name],
                    condition_reliability[condition_name],
                    threshold,
                )
                changed_gated[condition_name] = gated

            cross_rejection = nanmean([
                rejection_on_mask(changed_gated[name], reference_mask)
                for name in cross_names
            ])
            removal_rejection = nanmean([
                rejection_on_mask(changed_gated[name], reference_mask)
                for name in removal_names
            ])
            cross_gain = cross_rejection - baseline_cross_rejection
            removal_gain = removal_rejection - baseline_removal_rejection

            f1_floor = base_event_f1 - F1_TOLERANCE
            f1_constraint_passed = (
                float(clean_metrics["event_macro_f1"]) >= f1_floor
            )
            coverage_constraint_passed = (
                float(gate_stats["event_coverage"]) >= float(target) - 0.02
            )
            stop_rule_passed = (
                f1_constraint_passed
                and coverage_constraint_passed
                and cross_gain >= MIN_CONFLICT_REJECTION_GAIN
            )

            row = {
                "protocol": protocol,
                "variant": variant,
                "target_event_coverage": float(target),
                "threshold": float(threshold),
                "observed_event_coverage": float(gate_stats["event_coverage"]),
                "clean_accuracy": float(clean_metrics["accuracy"]),
                "clean_macro_f1": float(clean_metrics["macro_f1"]),
                "clean_event_macro_f1": float(clean_metrics["event_macro_f1"]),
                "ungated_event_macro_f1": base_event_f1,
                "event_macro_f1_floor": f1_floor,
                "event_macro_f1_delta": float(clean_metrics["event_macro_f1"]) - base_event_f1,
                "clean_ece": float(clean_metrics["ece"]),
                "baseline_cross_rejection_on_clean_events": baseline_cross_rejection,
                "cross_rejection_on_clean_events": cross_rejection,
                "cross_rejection_gain": cross_gain,
                "baseline_removal_rejection_on_clean_events": baseline_removal_rejection,
                "removal_rejection_on_clean_events": removal_rejection,
                "removal_rejection_gain": removal_gain,
                "f1_constraint_passed": int(f1_constraint_passed),
                "coverage_constraint_passed": int(coverage_constraint_passed),
                "stop_rule_passed": int(stop_rule_passed),
                "selected": 0,
            }
            rows.append(row)
            variant_rows.append(row)

        passed = [row for row in variant_rows if int(row["stop_rule_passed"]) == 1]
        safe = [
            row for row in variant_rows
            if int(row["f1_constraint_passed"]) == 1
            and int(row["coverage_constraint_passed"]) == 1
        ]

        if passed:
            chosen = max(
                passed,
                key=lambda row: (
                    float(row["cross_rejection_gain"]),
                    float(row["removal_rejection_gain"]),
                    float(row["clean_event_macro_f1"]),
                    float(row["observed_event_coverage"]),
                ),
            )
            selection_status = "stop_rule_passed"
        elif safe:
            chosen = max(
                safe,
                key=lambda row: (
                    float(row["cross_rejection_gain"]),
                    float(row["removal_rejection_gain"]),
                    float(row["clean_event_macro_f1"]),
                ),
            )
            selection_status = "safe_fallback_no_0p10_gain"
        else:
            chosen = max(
                variant_rows,
                key=lambda row: (
                    float(row["clean_event_macro_f1"]),
                    float(row["observed_event_coverage"]),
                ),
            )
            selection_status = "fallback_f1_constraint_failed"

        chosen["selected"] = 1
        selected[variant] = {
            "threshold": float(chosen["threshold"]),
            "target_event_coverage": float(chosen["target_event_coverage"]),
            "observed_event_coverage": float(chosen["observed_event_coverage"]),
            "clean_event_macro_f1": float(chosen["clean_event_macro_f1"]),
            "ungated_event_macro_f1": float(chosen["ungated_event_macro_f1"]),
            "event_macro_f1_delta": float(chosen["event_macro_f1_delta"]),
            "cross_rejection_gain": float(chosen["cross_rejection_gain"]),
            "removal_rejection_gain": float(chosen["removal_rejection_gain"]),
            "stop_rule_passed": bool(int(chosen["stop_rule_passed"])),
            "selection_status": selection_status,
        }

    if len(rows) != 12:
        raise RuntimeError(
            f"Expected 12 v2 tuning configs for {protocol}, found {len(rows)}"
        )

    protocol_stop_rule_passed = any(
        bool(params["stop_rule_passed"])
        for params in selected.values()
    )
    payload = {
        "protocol": protocol,
        "tuning_seed": TUNING_SEED,
        "coverage_targets": list(COVERAGE_TARGETS),
        "f1_tolerance": F1_TOLERANCE,
        "minimum_conflict_rejection_gain": MIN_CONFLICT_REJECTION_GAIN,
        "logical_tuning_configs": 12,
        "protocol_stop_rule_passed": protocol_stop_rule_passed,
        "base_v1_params": base_params,
        "selected": selected,
    }

    write_csv(output_csv, rows)
    atomic_json(output_json, payload)

    return {
        "protocol": protocol,
        "status": "completed",
        "logical_configs": 12,
        "stop_rule_passed": protocol_stop_rule_passed,
        "seconds": round(time.time() - started, 3),
    }


def _tune_worker(args: tuple[str, bool]) -> dict[str, Any]:
    return tune_protocol(*args)


def combine_tuning_outputs() -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    protocols_payload: dict[str, Any] = {}
    for protocol in v1.PROTOCOLS:
        csv_path = V2_TUNING / f"{protocol}_tuning_configs.csv"
        json_path = V2_TUNING / f"{protocol}_selected_params.json"
        if not csv_path.is_file() or not json_path.is_file():
            raise RuntimeError(f"Missing tuning output for {protocol}")
        rows.extend(read_csv(csv_path))
        protocols_payload[protocol] = json.loads(
            json_path.read_text(encoding="utf-8")
        )

    if len(rows) != 24:
        raise RuntimeError(f"Expected 24 total tuning rows, found {len(rows)}")

    write_csv(V2_TUNING / "tuning_configs.csv", rows)

    global_stop_rule_passed = all(
        bool(protocols_payload[protocol]["protocol_stop_rule_passed"])
        for protocol in v1.PROTOCOLS
    )
    combined = {
        "logical_tuning_configs": 24,
        "global_stop_rule_passed": global_stop_rule_passed,
        "rule": (
            "At least one v2 variant per protocol must preserve validation "
            "event macro-F1 within 0.01 and improve cross-conflict rejection "
            "by at least 0.10."
        ),
        "protocols": protocols_payload,
    }
    atomic_json(V2_TUNING / "selected_params.json", combined)
    return combined


def tune_all(max_workers: int = 0, force: bool = False) -> dict[str, Any]:
    ensure_dirs()
    workers = min(2, safe_eval_workers(max_workers))
    log(
        "[v2 tune] 2 protocols x 3 variants x 4 coverage targets "
        "= 24 logical tuning configs"
    )
    log(f"[v2 tune] physical protocol tasks=2; workers={workers}")

    tasks = [(protocol, force) for protocol in v1.PROTOCOLS]
    results: list[dict[str, Any]] = []
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        futures = {executor.submit(_tune_worker, task): task for task in tasks}
        for future in as_completed(futures):
            protocol, _force = futures[future]
            try:
                row = future.result()
                results.append(row)
                log(
                    f"[v2 tune] {protocol}: status={row['status']} "
                    f"stop_rule={row['stop_rule_passed']} "
                    f"seconds={row['seconds']}"
                )
            except Exception as exc:
                log(
                    f"[v2 tune] FAILED {protocol}: "
                    f"{type(exc).__name__}: {exc}"
                )
                raise

    results.sort(key=lambda row: row["protocol"])
    write_csv(V2_REPORTS / "tuning_task_summary.csv", results)
    combined = combine_tuning_outputs()
    log(
        "[v2 tune] global stop rule: "
        f"{combined['global_stop_rule_passed']}"
    )
    return combined


def load_selected_params() -> dict[str, Any]:
    path = V2_TUNING / "selected_params.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run --stage tune first: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


# -----------------------------------------------------------------------------
# Evaluation: 2 protocols x 18 conditions x 3 variants = 108 logical runs
# -----------------------------------------------------------------------------


def v2_result_path(protocol: str, condition_name: str) -> Path:
    return V2_TASK_RESULTS / f"{protocol}__{condition_name}.csv"


def v2_clean_ref_path(protocol: str) -> Path:
    return V2_CLEAN_REFS / f"{protocol}_clean_predictions.npz"


def method_probabilities_v2(
    pa: np.ndarray,
    pv: np.ndarray,
    protocol: str,
    selected_payload: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    base_params = selected_payload["protocols"][protocol]["base_v1_params"]
    selected = selected_payload["protocols"][protocol]["selected"]

    probabilities: dict[str, np.ndarray] = {}
    gate_stats: dict[str, dict[str, float]] = {}
    for variant in METHODS_V2:
        joint, reliability = joint_and_reliability(
            pa,
            pv,
            variant,
            base_params,
        )
        threshold = float(selected[variant]["threshold"])
        gated, stats = apply_event_gate(joint, reliability, threshold)
        probabilities[variant] = gated
        gate_stats[variant] = {
            **stats,
            "threshold": threshold,
            "mean_reliability": float(np.mean(reliability)),
        }
    return probabilities, gate_stats


def save_clean_refs(
    protocol: str,
    method_probs: dict[str, np.ndarray],
) -> None:
    arrays = {
        method: method_probs[method].argmax(axis=-1).astype(np.int16)
        for method in METHODS_V2
    }
    np.savez_compressed(v2_clean_ref_path(protocol), **arrays)


def load_clean_refs(protocol: str) -> dict[str, np.ndarray]:
    path = v2_clean_ref_path(protocol)
    if not path.is_file():
        raise FileNotFoundError(f"Missing v2 clean reference: {path}")
    with np.load(path, allow_pickle=False) as data:
        return {
            method: data[method].astype(np.int16)
            for method in METHODS_V2
        }


def evaluate_one_condition_v2(
    protocol: str,
    spec: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    ensure_dirs()
    output = v2_result_path(protocol, spec["name"])
    can_skip = output.is_file() and not force
    if spec["kind"] == "clean" and not v2_clean_ref_path(protocol).is_file():
        can_skip = False
    if can_skip:
        return {
            "protocol": protocol,
            "condition": spec["name"],
            "status": "skipped_existing",
            "logical_runs": len(METHODS_V2),
            "seconds": 0.0,
        }

    started = time.time()
    manifest = v1.load_manifest()
    audio_all, visual_all, labels_all, class_all = v1.load_cache()
    test_idx = v1.split_clip_indices(protocol, "test", manifest)

    audio = np.asarray(audio_all[test_idx], dtype=np.float32)
    visual = np.asarray(visual_all[test_idx], dtype=np.float32)
    labels = np.asarray(labels_all[test_idx], dtype=np.int16)
    classes = np.asarray(class_all[test_idx], dtype=np.int16)

    model_a = v1.load_model(protocol, "audio")
    model_v = v1.load_model(protocol, "visual")
    selected_payload = load_selected_params()

    changed_audio, changed_visual, destructive = v1.apply_condition(
        spec,
        audio,
        visual,
        classes,
        model_a["mean"],
        model_v["mean"],
    )
    pa = v1.predict_probe(model_a, changed_audio, changed_visual)
    pv = v1.predict_probe(model_v, changed_audio, changed_visual)
    method_probs, method_gate_stats = method_probabilities_v2(
        pa,
        pv,
        protocol,
        selected_payload,
    )

    if spec["kind"] == "clean":
        save_clean_refs(protocol, method_probs)
        clean_refs = {
            method: method_probs[method].argmax(axis=-1)
            for method in METHODS_V2
        }
    else:
        clean_refs = load_clean_refs(protocol)

    rows: list[dict[str, Any]] = []
    for method in METHODS_V2:
        probs = method_probs[method]
        pred = probs.argmax(axis=-1)
        metrics = v1.classification_metrics(labels, probs)
        clean_pred = clean_refs[method]

        clean_correct_event = (
            (labels != v1.BACKGROUND_ID)
            & (clean_pred == labels)
        )
        if clean_correct_event.any():
            clean_correct_retention = float(
                (pred[clean_correct_event] == clean_pred[clean_correct_event]).mean()
            )
        else:
            clean_correct_retention = float("nan")

        prediction_retention = float((pred == clean_pred).mean())
        rejection_accuracy = (
            float((pred == v1.BACKGROUND_ID).mean())
            if destructive
            else float("nan")
        )
        cf_fpr = (
            float((pred != v1.BACKGROUND_ID).mean())
            if destructive
            else float("nan")
        )
        if destructive and clean_correct_event.any():
            cf_fpr_on_clean_events = float(
                (pred[clean_correct_event] != v1.BACKGROUND_ID).mean()
            )
        else:
            cf_fpr_on_clean_events = float("nan")

        is_removal = spec["kind"] in ("audio_remove", "visual_remove")
        is_same_swap = "swap_same" in spec["kind"]
        is_cross_swap = "swap_cross" in spec["kind"]
        is_shift = spec["kind"] == "audio_shift"
        stats = method_gate_stats[method]

        rows.append({
            "protocol": protocol,
            "condition": spec["name"],
            "condition_kind": spec["kind"],
            "seed": "" if spec.get("seed") is None else spec["seed"],
            "shift": "" if spec.get("shift") is None else spec["shift"],
            "method": method,
            "n_clips": int(test_idx.size),
            "n_segments": int(labels.size),
            **metrics,
            "threshold": float(stats["threshold"]),
            "event_coverage": float(stats["event_coverage"]),
            "event_rejection_rate": float(stats["event_rejection_rate"]),
            "mean_reliability": float(stats["mean_reliability"]),
            "prediction_retention": (
                prediction_retention
                if spec["kind"] != "clean"
                else float("nan")
            ),
            "clean_correct_event_retention": (
                clean_correct_retention
                if spec["kind"] != "clean"
                else float("nan")
            ),
            "unimodal_leakage_rate": (
                clean_correct_retention
                if is_removal
                else float("nan")
            ),
            "same_class_retention": (
                clean_correct_retention
                if is_same_swap
                else float("nan")
            ),
            "shift_retention": (
                clean_correct_retention
                if is_shift
                else float("nan")
            ),
            "cf_rejection_accuracy": rejection_accuracy,
            "cf_fpr": (
                cf_fpr
                if (is_removal or is_cross_swap)
                else float("nan")
            ),
            "cf_fpr_on_clean_events": (
                cf_fpr_on_clean_events
                if (is_removal or is_cross_swap)
                else float("nan")
            ),
            "destructive": int(destructive),
        })

    write_csv(output, rows)
    return {
        "protocol": protocol,
        "condition": spec["name"],
        "status": "completed",
        "logical_runs": len(rows),
        "seconds": round(time.time() - started, 3),
    }


def _eval_worker(args: tuple[str, dict[str, Any], bool]) -> dict[str, Any]:
    return evaluate_one_condition_v2(*args)


def run_eval_batch(
    tasks: list[tuple[str, dict[str, Any], bool]],
    workers: int,
    label: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        futures = {executor.submit(_eval_worker, task): task for task in tasks}
        total = len(futures)
        completed = 0
        for future in as_completed(futures):
            protocol, spec, _force = futures[future]
            try:
                row = future.result()
                rows.append(row)
                completed += 1
                log(
                    f"[{label}] {completed}/{total} "
                    f"{protocol}/{spec['name']} "
                    f"status={row['status']} "
                    f"logical={row['logical_runs']} "
                    f"seconds={row['seconds']}"
                )
            except Exception as exc:
                log(
                    f"[{label}] FAILED {protocol}/{spec['name']}: "
                    f"{type(exc).__name__}: {exc}"
                )
                raise
    return rows


def evaluate_all_v2(
    max_workers: int = 0,
    force: bool = False,
    evaluate_even_if_stop_fails: bool = False,
) -> bool:
    ensure_dirs()
    selected = load_selected_params()
    stop_passed = bool(selected["global_stop_rule_passed"])
    if not stop_passed and not evaluate_even_if_stop_fails:
        log(
            "[v2 evaluate] STOP RULE FAILED. Full 108-run evaluation was not "
            "started. Inspect outputs/v2/tuning/tuning_configs.csv."
        )
        log(
            "[v2 evaluate] To evaluate safe fallback candidates anyway, rerun "
            "with --evaluate-even-if-stop-fails."
        )
        return False

    specs = v1.condition_specs()
    workers = safe_eval_workers(max_workers)
    log(
        "[v2 evaluate] 2 protocols x 18 conditions x 3 methods "
        "= 108 logical evaluation runs"
    )
    log(
        f"[v2 evaluate] physical condition tasks=36; workers={workers}; "
        f"BLAS threads/worker={_BLAS_THREADS}"
    )

    clean_spec = next(spec for spec in specs if spec["name"] == "clean")
    clean_tasks = [
        (protocol, clean_spec, force)
        for protocol in v1.PROTOCOLS
    ]
    clean_rows = run_eval_batch(
        clean_tasks,
        min(workers, 2),
        "v2 clean",
    )

    remaining_specs = [
        spec for spec in specs if spec["name"] != "clean"
    ]
    tasks = [
        (protocol, spec, force)
        for protocol in v1.PROTOCOLS
        for spec in remaining_specs
    ]
    other_rows = run_eval_batch(tasks, workers, "v2 evaluate")

    physical_rows = clean_rows + other_rows
    physical_rows.sort(key=lambda row: (row["protocol"], row["condition"]))
    write_csv(V2_REPORTS / "physical_task_summary.csv", physical_rows)
    return True


# -----------------------------------------------------------------------------
# Summaries and accounting
# -----------------------------------------------------------------------------


def summarize_v2(require_complete: bool = True) -> None:
    ensure_dirs()
    specs = v1.condition_specs()
    missing = [
        v2_result_path(protocol, spec["name"])
        for protocol in v1.PROTOCOLS
        for spec in specs
        if not v2_result_path(protocol, spec["name"]).is_file()
    ]
    if missing:
        if require_complete:
            raise RuntimeError(
                f"Missing {len(missing)} v2 task files; first: {missing[0]}"
            )
        log(
            f"[v2 summarize] Evaluation incomplete; {len(missing)} task files "
            "are missing. Tuning outputs remain valid."
        )
        return

    rows: list[dict[str, str]] = []
    for protocol in v1.PROTOCOLS:
        for spec in specs:
            rows.extend(read_csv(v2_result_path(protocol, spec["name"])))

    rows.sort(key=lambda row: (row["protocol"], row["method"], row["condition"]))
    expected = len(v1.PROTOCOLS) * len(specs) * len(METHODS_V2)
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} v2 rows, found {len(rows)}")
    write_csv(V2_REPORTS / "all_results.csv", rows)

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["protocol"], row["method"])].append(row)

    selected_payload = load_selected_params()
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
            if row["condition_kind"] in ("clean", "audio_shift")
            or "swap_same" in row["condition_kind"]
        ]
        destructive_rows = [
            row for row in group if int(row["destructive"]) == 1
        ]
        selected_method = selected_payload["protocols"][protocol]["selected"][method]

        summary_rows.append({
            "protocol": protocol,
            "method": method,
            "selection_status": selected_method["selection_status"],
            "validation_stop_rule_passed": int(selected_method["stop_rule_passed"]),
            "selected_target_event_coverage": selected_method["target_event_coverage"],
            "selected_threshold": selected_method["threshold"],
            "clean_event_coverage": float_or_nan(clean["event_coverage"]),
            "clean_event_rejection_rate": float_or_nan(clean["event_rejection_rate"]),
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
            "cross_swap_cf_fpr": nanmean([
                float_or_nan(row["cf_fpr"])
                for row in cross_rows
            ]),
            "cross_swap_cf_fpr_on_clean_events": nanmean([
                float_or_nan(row["cf_fpr_on_clean_events"])
                for row in cross_rows
            ]),
            "same_class_retention": nanmean([
                float_or_nan(row["same_class_retention"])
                for row in same_rows
            ]),
            "shift_retention": nanmean([
                float_or_nan(row["shift_retention"])
                for row in shift_rows
            ]),
            "shift_macro_f1_min": nanmin([
                float_or_nan(row["macro_f1"])
                for row in shift_rows
            ]),
            "worst_nondestructive_macro_f1": nanmin([
                float_or_nan(row["macro_f1"])
                for row in nondestructive_rows
            ]),
            "mean_destructive_rejection_accuracy": nanmean([
                float_or_nan(row["cf_rejection_accuracy"])
                for row in destructive_rows
            ]),
        })

    write_csv(V2_REPORTS / "main_summary.csv", summary_rows)

    run_manifest: list[dict[str, Any]] = []
    run_id = 0
    for protocol in v1.PROTOCOLS:
        for spec in specs:
            for method in METHODS_V2:
                run_id += 1
                run_manifest.append({
                    "logical_run_id": run_id,
                    "protocol": protocol,
                    "condition": spec["name"],
                    "method": method,
                    "status": "completed",
                })
    write_csv(V2_REPORTS / "run_manifest.csv", run_manifest)

    counts = {
        "new_probe_training_tasks": 0,
        "logical_tuning_configs": 24,
        "logical_evaluation_runs": expected,
        "logical_total": 24 + expected,
        "physical_tuning_tasks": 2,
        "physical_condition_tasks": len(v1.PROTOCOLS) * len(specs),
        "protocols": list(v1.PROTOCOLS),
        "methods": list(METHODS_V2),
        "conditions": [spec["name"] for spec in specs],
        "global_stop_rule_passed": bool(
            selected_payload["global_stop_rule_passed"]
        ),
    }
    atomic_json(V2_REPORTS / "experiment_counts.json", counts)

    log("[v2 summarize] Completed.")
    log("[v2 summarize] new probe training tasks: 0")
    log("[v2 summarize] logical tuning configs: 24")
    log(f"[v2 summarize] logical evaluation runs: {expected}")
    log(f"[v2 summarize] logical total: {24 + expected}")
    log(f"[v2 summarize] main table: {V2_REPORTS / 'main_summary.csv'}")


def print_plan(max_workers: int) -> None:
    workers = safe_eval_workers(max_workers)
    log("=== AV-AND V2 CPU PLAN ===")
    log(f"root: {ROOT}")
    log(f"v1 core: {V1_PATH}")
    log(f"v2 outputs: {V2_ROOT}")
    log(f"CPU count: {os.cpu_count() or 1}")
    log(f"available RAM: {v1.read_available_ram_gib():.1f} GiB")
    try:
        log(f"1-minute load average: {os.getloadavg()[0]:.2f}")
    except Exception:
        pass
    log(f"safe evaluation workers: {workers}")
    log(f"BLAS threads per worker: {_BLAS_THREADS}")
    log("new probe training tasks: 0")
    log("tuning: 2 protocols x 3 variants x 4 coverages = 24")
    log("evaluation: 2 protocols x 18 conditions x 3 methods = 108")
    log("logical total: 132")
    log("execution is foreground, CPU-only, and resumable")
    log("v1 cache, probes, reports, and task files are never overwritten")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AV-AND v2 coverage-constrained CPU experiment pipeline"
    )
    parser.add_argument(
        "--stage",
        choices=("all", "tune", "evaluate", "summarize", "plan"),
        default="plan",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=0,
        help=(
            "Upper bound for worker processes. Zero chooses a conservative "
            "value from current CPU load and available RAM."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute v2 outputs instead of resuming existing v2 files.",
    )
    parser.add_argument(
        "--evaluate-even-if-stop-fails",
        action="store_true",
        help=(
            "Evaluate selected safe fallback candidates even when no protocol "
            "candidate reaches the required +0.10 conflict-rejection gain."
        ),
    )
    args = parser.parse_args()

    ensure_dirs()
    print_plan(args.max_workers)
    if args.stage == "plan":
        return

    try:
        require_v1_assets()

        if args.stage in ("all", "tune"):
            tune_all(max_workers=args.max_workers, force=args.force)

        evaluation_completed = True
        if args.stage in ("all", "evaluate"):
            evaluation_completed = evaluate_all_v2(
                max_workers=args.max_workers,
                force=args.force,
                evaluate_even_if_stop_fails=args.evaluate_even_if_stop_fails,
            )

        if args.stage == "summarize":
            summarize_v2(require_complete=True)
        elif args.stage == "all":
            summarize_v2(require_complete=evaluation_completed)

    except KeyboardInterrupt:
        log(
            "[v2 stop] Interrupted safely. Completed tuning JSON, clean "
            "references, and condition CSV files were preserved."
        )


if __name__ == "__main__":
    main()
