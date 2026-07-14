#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb, to_rgba
from matplotlib.patches import FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
V1_PATH = ROOT / "scripts" / "03_avand_cpu_pipeline.py"
V2_PATH = ROOT / "scripts" / "04_avand_v2_cpu.py"
OUT = ROOT / "outputs" / "qualitative_wow"
OUT.mkdir(parents=True, exist_ok=True)

BACKGROUND_ID = 28
N_SEGMENTS = 10

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 16,
    "axes.titlesize": 22,
    "axes.labelsize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "figure.titlesize": 26,
    "axes.linewidth": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


SHORT_NAMES = {
    "Church bell": "Bell",
    "Male speech, man speaking": "Male sp.",
    "Female speech, woman speaking": "Female sp.",
    "Fixed-wing aircraft, airplane": "Plane",
    "Race car, auto racing": "Race car",
    "Acoustic guitar": "Guitar",
    "Violin, fiddle": "Violin",
    "Motorcycle": "Motorbike",
    "Chainsaw": "Chainsaw",
    "Helicopter": "Heli",
    "Bark": "Bark",
    "Goat": "Goat",
    "Ukulele": "Ukulele",
    "Banjo": "Banjo",
    "Mandolin": "Mandolin",
}


@dataclass
class ConditionOutput:
    name: str
    kind: str
    audio: np.ndarray
    visual: np.ndarray
    pa: np.ndarray
    pv: np.ndarray
    concat: np.ndarray
    full: np.ndarray
    reliability: np.ndarray
    threshold: float
    donor_mapping: np.ndarray | None


@dataclass
class ProjectData:
    protocol: str
    manifest: list[dict[str, str]]
    test_indices: np.ndarray
    test_rows: list[dict[str, str]]
    audio: np.ndarray
    visual: np.ndarray
    labels: np.ndarray
    classes: np.ndarray
    class_names: dict[int, str]
    v1: Any
    v2: Any
    model_a: dict[str, Any]
    model_v: dict[str, Any]
    model_c: dict[str, Any]
    selected: dict[str, Any]


def load_module(name: str, path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required script not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_project(protocol: str) -> ProjectData:
    v1 = load_module("avand_qual_v1", V1_PATH)
    v2 = load_module("avand_qual_v2", V2_PATH)

    manifest = v1.load_manifest()
    test_indices = v1.split_clip_indices(protocol, "test", manifest)
    test_rows = [manifest[int(index)] for index in test_indices]

    audio_all, visual_all, labels_all, classes_all = v1.load_cache()
    audio = np.asarray(audio_all[test_indices], dtype=np.float32)
    visual = np.asarray(visual_all[test_indices], dtype=np.float32)
    labels = np.asarray(labels_all[test_indices], dtype=np.int16)
    classes = np.asarray(classes_all[test_indices], dtype=np.int16)

    class_names: dict[int, str] = {BACKGROUND_ID: "Background"}
    for row in manifest:
        class_id = int(row["class_id"])
        class_names.setdefault(class_id, row["class_name"])

    return ProjectData(
        protocol=protocol,
        manifest=manifest,
        test_indices=test_indices,
        test_rows=test_rows,
        audio=audio,
        visual=visual,
        labels=labels,
        classes=classes,
        class_names=class_names,
        v1=v1,
        v2=v2,
        model_a=v1.load_model(protocol, "audio"),
        model_v=v1.load_model(protocol, "visual"),
        model_c=v1.load_model(protocol, "concat"),
        selected=v2.load_selected_params(),
    )


def condition_spec(v1: Any, name: str) -> dict[str, Any]:
    for spec in v1.condition_specs():
        if spec["name"] == name:
            return spec
    raise KeyError(f"Unknown condition: {name}")


def infer_condition(data: ProjectData, name: str) -> ConditionOutput:
    spec = condition_spec(data.v1, name)
    changed_audio, changed_visual, _destructive = data.v1.apply_condition(
        spec,
        data.audio,
        data.visual,
        data.classes,
        data.model_a["mean"],
        data.model_v["mean"],
    )

    pa = data.v1.predict_probe(data.model_a, changed_audio, changed_visual)
    pv = data.v1.predict_probe(data.model_v, changed_audio, changed_visual)
    concat = data.v1.predict_probe(data.model_c, changed_audio, changed_visual)

    protocol_payload = data.selected["protocols"][data.protocol]
    base_params = protocol_payload["base_v1_params"]
    threshold = float(protocol_payload["selected"]["avand_v2_full"]["threshold"])

    joint, reliability = data.v2.joint_and_reliability(
        pa,
        pv,
        "avand_v2_full",
        base_params,
    )
    full, _stats = data.v2.apply_event_gate(joint, reliability, threshold)

    donor = None
    kind = str(spec["kind"])
    if kind.startswith("audio_swap_") or kind.startswith("visual_swap_"):
        relation = kind.rsplit("_", 1)[-1]
        donor = data.v1.donor_mapping(
            data.classes,
            relation,
            int(spec["seed"]),
        )

    return ConditionOutput(
        name=name,
        kind=kind,
        audio=np.asarray(changed_audio, dtype=np.float32),
        visual=np.asarray(changed_visual, dtype=np.float32),
        pa=pa,
        pv=pv,
        concat=concat,
        full=full,
        reliability=reliability,
        threshold=threshold,
        donor_mapping=donor,
    )


def short_name(name: str, max_chars: int = 9) -> str:
    if name in SHORT_NAMES:
        return SHORT_NAMES[name]
    first = name.split(",")[0].strip()
    if len(first) <= max_chars:
        return first
    return first[: max_chars - 1] + "…"


def class_color(class_id: int) -> tuple[float, float, float, float]:
    if class_id == BACKGROUND_ID:
        return (0.72, 0.75, 0.80, 1.0)
    hue = (0.61803398875 * (int(class_id) + 1)) % 1.0
    rgb = hsv_to_rgb((hue, 0.55, 0.88))
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)


def normalized_energy(array: np.ndarray) -> np.ndarray:
    values = np.linalg.norm(np.asarray(array, dtype=np.float64), axis=-1)
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if maximum - minimum < 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return (values - minimum) / (maximum - minimum)


def diverse_top(
    scores: np.ndarray,
    rows: list[dict[str, str]],
    n: int,
    minimum: float = 0.0,
) -> list[int]:
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    chosen: list[int] = []
    used_classes: set[str] = set()

    for idx in order:
        idx = int(idx)
        if float(scores[idx]) < minimum:
            continue
        class_name = rows[idx]["class_name"]
        if class_name in used_classes:
            continue
        chosen.append(idx)
        used_classes.add(class_name)
        if len(chosen) == n:
            return chosen

    for idx in order:
        idx = int(idx)
        if idx in chosen or float(scores[idx]) < minimum:
            continue
        chosen.append(idx)
        if len(chosen) == n:
            break

    return chosen


def fallback_top(scores: np.ndarray, rows: list[dict[str, str]], n: int) -> list[int]:
    chosen = diverse_top(scores, rows, n, minimum=-float("inf"))
    if not chosen:
        chosen = list(range(min(n, len(rows))))
    return chosen


def select_cases(
    data: ProjectData,
    outputs: dict[str, ConditionOutput],
) -> dict[str, list[dict[str, Any]]]:
    y = data.labels
    event = y != BACKGROUND_ID

    clean = outputs["clean"]
    clean_c = clean.concat.argmax(axis=-1)
    clean_f = clean.full.argmax(axis=-1)

    selections: dict[str, list[dict[str, Any]]] = {}

    rescued = event & (clean_f == y) & (clean_c != y)
    harmed = event & (clean_c == y) & (clean_f != y)
    rescue_scores = rescued.sum(axis=1) - 0.35 * harmed.sum(axis=1)
    rescue_indices = diverse_top(rescue_scores, data.test_rows, 4, minimum=0.5)
    if len(rescue_indices) < 4:
        rescue_indices = fallback_top(rescue_scores, data.test_rows, 4)
    selections["clean_rescue"] = [
        {"index": idx, "condition": "clean", "score": float(rescue_scores[idx])}
        for idx in rescue_indices
    ]

    conflict_items: list[dict[str, Any]] = []
    for condition_name in ("audio_swap_cross_s42", "visual_swap_cross_s42"):
        condition = outputs[condition_name]
        pred_c = condition.concat.argmax(axis=-1)
        pred_f = condition.full.argmax(axis=-1)
        clean_correct = event & (clean_c == y) & (clean_f == y)
        rejected_by_full = clean_correct & (pred_c != BACKGROUND_ID) & (pred_f == BACKGROUND_ID)
        changed_wrong = clean_correct & (pred_c != y)
        scores = rejected_by_full.sum(axis=1) + 0.25 * changed_wrong.sum(axis=1)
        indices = diverse_top(scores, data.test_rows, 2, minimum=0.5)
        if len(indices) < 2:
            indices = fallback_top(scores, data.test_rows, 2)
        conflict_items.extend(
            {"index": idx, "condition": condition_name, "score": float(scores[idx])}
            for idx in indices
        )
    selections["conflict"] = conflict_items

    leakage_items: list[dict[str, Any]] = []
    for condition_name in ("audio_remove", "visual_remove"):
        condition = outputs[condition_name]
        pred_c = condition.concat.argmax(axis=-1)
        pred_f = condition.full.argmax(axis=-1)
        clean_correct = event & (clean_c == y) & (clean_f == y)
        concat_leaks = clean_correct & (pred_c == clean_c)
        full_rejects = clean_correct & (pred_f == BACKGROUND_ID)
        scores = (concat_leaks & full_rejects).sum(axis=1)
        indices = diverse_top(scores, data.test_rows, 2, minimum=0.5)
        if len(indices) < 2:
            indices = fallback_top(scores, data.test_rows, 2)
        leakage_items.extend(
            {"index": idx, "condition": condition_name, "score": float(scores[idx])}
            for idx in indices
        )
    selections["leakage"] = leakage_items

    shift = outputs["audio_shift_2"]
    shift_c = shift.concat.argmax(axis=-1)
    shift_f = shift.full.argmax(axis=-1)
    clean_correct = event & (clean_c == y) & (clean_f == y)
    shift_rescue = clean_correct & (shift_f == y) & (shift_c != y)
    shift_harm = clean_correct & (shift_c == y) & (shift_f != y)
    shift_scores = shift_rescue.sum(axis=1) - 0.25 * shift_harm.sum(axis=1)
    shift_indices = diverse_top(shift_scores, data.test_rows, 4, minimum=0.5)
    if len(shift_indices) < 4:
        shift_indices = fallback_top(shift_scores, data.test_rows, 4)
    selections["shift"] = [
        {"index": idx, "condition": "audio_shift_2", "score": float(shift_scores[idx])}
        for idx in shift_indices
    ]

    failure_mask = event & (clean_c == y) & (clean_f == BACKGROUND_ID)
    full_wrong = event & (clean_f != y)
    failure_scores = failure_mask.sum(axis=1) + 0.25 * full_wrong.sum(axis=1)
    failure_indices = diverse_top(failure_scores, data.test_rows, 4, minimum=0.5)
    if len(failure_indices) < 4:
        failure_indices = fallback_top(failure_scores, data.test_rows, 4)
    selections["failure"] = [
        {"index": idx, "condition": "clean", "score": float(failure_scores[idx])}
        for idx in failure_indices
    ]

    return selections


def gradient_background(ax: plt.Axes, top: str, bottom: str) -> None:
    top_rgba = np.asarray(to_rgba(top), dtype=np.float64)
    bottom_rgba = np.asarray(to_rgba(bottom), dtype=np.float64)
    image = np.zeros((256, 2, 4), dtype=np.float64)
    for i, fraction in enumerate(np.linspace(0.0, 1.0, 256)):
        image[i, :, :] = (1.0 - fraction) * top_rgba + fraction * bottom_rgba
    ax.imshow(
        image,
        extent=(-3.25, 10.35, 0.0, 6.25),
        origin="upper",
        aspect="auto",
        interpolation="bicubic",
        zorder=0,
    )


def add_card_frame(ax: plt.Axes) -> None:
    frame = FancyBboxPatch(
        (-3.16, 0.06),
        13.40,
        6.04,
        boxstyle="round,pad=0.025,rounding_size=0.14",
        facecolor=(1.0, 1.0, 1.0, 0.04),
        edgecolor=(0.08, 0.10, 0.16, 0.90),
        linewidth=1.5,
        zorder=1,
    )
    ax.add_patch(frame)


def draw_gradient_cell(
    ax: plt.Axes,
    x: float,
    y: float,
    class_id: int,
    confidence: float,
    text: str,
    correct: bool | None,
    height: float = 0.58,
) -> None:
    base = class_color(class_id)
    alpha = 0.28 + 0.58 * float(np.clip(confidence, 0.0, 1.0))

    patch = FancyBboxPatch(
        (x + 0.04, y - height / 2),
        0.92,
        height,
        boxstyle="round,pad=0.015,rounding_size=0.08",
        facecolor=(base[0], base[1], base[2], alpha),
        edgecolor=(0.04, 0.05, 0.08, 0.95),
        linewidth=1.15,
        zorder=4,
    )
    ax.add_patch(patch)

    n = 48
    gradient = np.zeros((2, n, 4), dtype=np.float64)
    for i, fraction in enumerate(np.linspace(0.0, 1.0, n)):
        gradient[:, i, :] = (
            base[0],
            base[1],
            base[2],
            (0.03 + 0.28 * fraction) * alpha,
        )
    image = ax.imshow(
        gradient,
        extent=(x + 0.05, x + 0.95, y - height / 2 + 0.02, y + height / 2 - 0.02),
        origin="lower",
        aspect="auto",
        interpolation="bicubic",
        zorder=4.1,
    )
    image.set_clip_path(patch)

    marker = ""
    marker_color = "#111827"
    if correct is True:
        marker = "✓"
        marker_color = "#065F46"
    elif correct is False:
        marker = "×"
        marker_color = "#991B1B"

    ax.text(
        x + 0.50,
        y + 0.055,
        text,
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#111827",
        zorder=6,
    )
    if marker:
        ax.text(
            x + 0.83,
            y + 0.18,
            marker,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=marker_color,
            zorder=7,
        )
    if correct is not None:
        ax.text(
            x + 0.50,
            y - 0.19,
            f"{confidence:.2f}",
            ha="center",
            va="center",
            fontsize=8.4,
            color="#374151",
            zorder=7,
        )


def draw_timeline(
    ax: plt.Axes,
    y: float,
    label: str,
    class_ids: np.ndarray,
    confidence: np.ndarray,
    target: np.ndarray,
    class_names: dict[int, str],
    is_ground_truth: bool = False,
) -> None:
    ax.text(
        -0.18,
        y,
        label,
        ha="right",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#111827",
        bbox=dict(
            boxstyle="round,pad=0.32",
            facecolor=(1, 1, 1, 0.88),
            edgecolor=(0.47, 0.51, 0.58, 0.95),
            linewidth=1.0,
        ),
        zorder=8,
    )

    for segment in range(N_SEGMENTS):
        class_id = int(class_ids[segment])
        name = class_names.get(class_id, f"C{class_id}")
        text = "BG" if class_id == BACKGROUND_ID else short_name(name)
        correct = None if is_ground_truth else bool(class_id == int(target[segment]))
        conf = 1.0 if is_ground_truth else float(confidence[segment])
        draw_gradient_cell(
            ax,
            float(segment),
            y,
            class_id,
            conf,
            text,
            correct,
        )


def draw_feature_trace(
    ax: plt.Axes,
    audio_clip: np.ndarray,
    visual_clip: np.ndarray,
    reliability: np.ndarray,
    threshold: float,
) -> None:
    x = np.arange(N_SEGMENTS, dtype=np.float64) + 0.5
    audio_energy = normalized_energy(audio_clip)
    visual_energy = normalized_energy(visual_clip)

    low = 4.70
    span = 0.50
    audio_y = low + span * audio_energy
    visual_y = low + span * visual_energy

    ax.fill_between(x, low, audio_y, alpha=0.18, color="#0EA5A4", zorder=2)
    ax.fill_between(x, low, visual_y, alpha=0.16, color="#F59E0B", zorder=2)
    ax.plot(x, audio_y, linewidth=2.0, color="#0F766E", marker="o", markersize=3.5, zorder=3)
    ax.plot(x, visual_y, linewidth=2.0, color="#B45309", marker="s", markersize=3.2, zorder=3)

    rel = np.asarray(reliability, dtype=np.float64)
    rel_y = 4.02 + 0.42 * rel
    threshold_y = 4.02 + 0.42 * float(threshold)
    ax.fill_between(x, 4.02, rel_y, alpha=0.20, color="#8B5CF6", zorder=2)
    ax.plot(x, rel_y, linewidth=2.1, color="#6D28D9", marker="D", markersize=3.2, zorder=3)
    ax.plot([0.18, 9.82], [threshold_y, threshold_y], linestyle="--", linewidth=1.2, color="#4C1D95", alpha=0.80, zorder=3)

    ax.text(
        -0.18,
        4.98,
        "Feature energy",
        ha="right",
        va="center",
        fontsize=11.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=(1,1,1,0.84), edgecolor="#94A3B8"),
        zorder=8,
    )
    ax.text(
        -0.18,
        4.23,
        "AV reliability",
        ha="right",
        va="center",
        fontsize=11.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=(1,1,1,0.84), edgecolor="#94A3B8"),
        zorder=8,
    )
    ax.text(9.88, threshold_y, f" τ={threshold:.3f}", ha="left", va="center", fontsize=9.5, color="#4C1D95", zorder=5)


def condition_display(name: str) -> str:
    mapping = {
        "clean": "Clean",
        "audio_remove": "Audio removed",
        "visual_remove": "Visual removed",
        "audio_swap_cross_s42": "Cross-class audio swap",
        "visual_swap_cross_s42": "Cross-class visual swap",
        "audio_shift_2": "Audio shifted by 2 s",
    }
    return mapping.get(name, name.replace("_", " "))


def panel_subtitle(data: ProjectData, condition: ConditionOutput, local_index: int) -> str:
    row = data.test_rows[local_index]
    parts = [
        f"video={row['video_id']}",
        f"index={row['dataset_index']}",
        f"condition={condition_display(condition.name)}",
    ]
    if condition.donor_mapping is not None:
        donor_local = int(condition.donor_mapping[local_index])
        donor_class = int(data.classes[donor_local])
        donor_name = data.class_names.get(donor_class, f"C{donor_class}")
        parts.append(f"donor={donor_name}")
    return "  •  ".join(parts)


def draw_case(
    ax: plt.Axes,
    data: ProjectData,
    clean: ConditionOutput,
    changed: ConditionOutput,
    local_index: int,
    story_label: str,
    score: float,
) -> None:
    ax.set_xlim(-3.25, 10.35)
    ax.set_ylim(0.0, 6.25)
    ax.axis("off")
    gradient_background(ax, top="#F7F8FF", bottom="#FFFFFF")
    add_card_frame(ax)

    row = data.test_rows[local_index]
    gt_class = int(data.classes[local_index])
    class_name = data.class_names.get(gt_class, row["class_name"])

    ax.text(
        -3.00,
        5.86,
        f"{story_label}: {class_name}",
        ha="left",
        va="center",
        fontsize=17.0,
        fontweight="bold",
        color="#111827",
        bbox=dict(
            boxstyle="round,pad=0.38",
            facecolor=(1, 1, 1, 0.91),
            edgecolor=(0.17, 0.20, 0.28, 0.95),
            linewidth=1.3,
        ),
        zorder=9,
    )
    ax.text(
        10.00,
        5.86,
        f"case score {score:.2f}",
        ha="right",
        va="center",
        fontsize=11.2,
        color="#374151",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=(0.96,0.94,1.0,0.90), edgecolor="#8B5CF6"),
        zorder=9,
    )
    ax.text(
        -3.00,
        5.48,
        panel_subtitle(data, changed, local_index),
        ha="left",
        va="center",
        fontsize=10.8,
        color="#4B5563",
        zorder=9,
    )

    draw_feature_trace(
        ax,
        changed.audio[local_index],
        changed.visual[local_index],
        changed.reliability[local_index],
        changed.threshold,
    )

    target = data.labels[local_index]
    gt_conf = np.ones(N_SEGMENTS, dtype=np.float32)
    draw_timeline(
        ax,
        3.58,
        "Ground truth",
        target,
        gt_conf,
        target,
        data.class_names,
        is_ground_truth=True,
    )

    clean_concat_pred = clean.concat[local_index].argmax(axis=-1)
    clean_concat_conf = clean.concat[local_index].max(axis=-1)
    draw_timeline(
        ax,
        2.80,
        "Concat · clean",
        clean_concat_pred,
        clean_concat_conf,
        target,
        data.class_names,
    )

    clean_full_pred = clean.full[local_index].argmax(axis=-1)
    clean_full_conf = clean.full[local_index].max(axis=-1)
    draw_timeline(
        ax,
        2.02,
        "AV-AND · clean",
        clean_full_pred,
        clean_full_conf,
        target,
        data.class_names,
    )

    changed_concat_pred = changed.concat[local_index].argmax(axis=-1)
    changed_concat_conf = changed.concat[local_index].max(axis=-1)
    draw_timeline(
        ax,
        1.24,
        "Concat · changed",
        changed_concat_pred,
        changed_concat_conf,
        target,
        data.class_names,
    )

    changed_full_pred = changed.full[local_index].argmax(axis=-1)
    changed_full_conf = changed.full[local_index].max(axis=-1)
    draw_timeline(
        ax,
        0.46,
        "AV-AND · changed",
        changed_full_pred,
        changed_full_conf,
        target,
        data.class_names,
    )

    for segment in range(N_SEGMENTS + 1):
        ax.plot([segment, segment], [0.11, 3.92], color=(0.15, 0.18, 0.24, 0.11), linewidth=0.6, zorder=2)
    for segment in range(N_SEGMENTS):
        ax.text(segment + 0.5, 3.96, str(segment), ha="center", va="bottom", fontsize=8.8, color="#64748B")


def save_figure(fig: plt.Figure, stem: str, dpi: int) -> None:
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=dpi, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)
    print(f"[saved] {png}", flush=True)
    print(f"[saved] {pdf}", flush=True)


def create_case_figure(
    data: ProjectData,
    clean: ConditionOutput,
    outputs: dict[str, ConditionOutput],
    cases: list[dict[str, Any]],
    title: str,
    subtitle: str,
    stem: str,
    dpi: int,
) -> None:
    n = len(cases)
    if n == 0:
        print(f"[skip] no cases for {stem}", flush=True)
        return

    fig, axes = plt.subplots(nrows=n, ncols=1, figsize=(20, 6.2 * n), squeeze=False)
    fig.suptitle(title, y=0.997, fontsize=27, fontweight="bold")
    fig.text(
        0.5,
        0.981,
        subtitle,
        ha="center",
        va="top",
        fontsize=14.5,
        color="#374151",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=(1,1,1,0.90), edgecolor="#CBD5E1"),
    )

    for rank, case in enumerate(cases, start=1):
        changed = outputs[case["condition"]]
        draw_case(
            axes[rank - 1, 0],
            data,
            clean,
            changed,
            int(case["index"]),
            f"Case {rank}",
            float(case["score"]),
        )

    fig.subplots_adjust(top=0.955, bottom=0.015, hspace=0.18)
    save_figure(fig, stem, dpi)


def create_storyboard(
    data: ProjectData,
    clean: ConditionOutput,
    outputs: dict[str, ConditionOutput],
    selections: dict[str, list[dict[str, Any]]],
    dpi: int,
) -> None:
    stories = [
        ("Clean rescue", selections["clean_rescue"][0]),
        ("Conflict rejection", selections["conflict"][0]),
        ("Leakage reduction", selections["leakage"][0]),
        ("Known failure", selections["failure"][0]),
    ]

    fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(20, 24.8), squeeze=False)
    fig.suptitle("AV-AND qualitative decision audit", y=0.997, fontsize=28, fontweight="bold")
    fig.text(
        0.5,
        0.981,
        f"Representative timeline cases on the {data.protocol} test split. Tiles show class decisions and confidence; ×/✓ indicate segment correctness.",
        ha="center",
        va="top",
        fontsize=14.5,
        color="#374151",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=(1,1,1,0.90), edgecolor="#CBD5E1"),
    )

    for row_index, (story_name, case) in enumerate(stories):
        changed = outputs[case["condition"]]
        draw_case(
            axes[row_index, 0],
            data,
            clean,
            changed,
            int(case["index"]),
            story_name,
            float(case["score"]),
        )

    fig.subplots_adjust(top=0.955, bottom=0.015, hspace=0.18)
    save_figure(fig, "00_qualitative_storyboard", dpi)


def write_case_manifest(
    data: ProjectData,
    selections: dict[str, list[dict[str, Any]]],
    outputs: dict[str, ConditionOutput],
) -> None:
    rows: list[dict[str, Any]] = []
    for story, cases in selections.items():
        for rank, case in enumerate(cases, start=1):
            idx = int(case["index"])
            metadata = data.test_rows[idx]
            condition = outputs[case["condition"]]
            donor_index = ""
            donor_class = ""
            donor_video = ""
            if condition.donor_mapping is not None:
                donor_local = int(condition.donor_mapping[idx])
                donor_index = int(data.test_indices[donor_local])
                donor_class_id = int(data.classes[donor_local])
                donor_class = data.class_names.get(donor_class_id, f"C{donor_class_id}")
                donor_video = data.test_rows[donor_local]["video_id"]

            rows.append({
                "story": story,
                "rank": rank,
                "protocol": data.protocol,
                "local_test_index": idx,
                "dataset_index": metadata["dataset_index"],
                "video_id": metadata["video_id"],
                "class_name": metadata["class_name"],
                "condition": case["condition"],
                "score": case["score"],
                "donor_dataset_index": donor_index,
                "donor_video_id": donor_video,
                "donor_class_name": donor_class,
            })

    fields = list(rows[0].keys()) if rows else []
    path = OUT / "selected_qualitative_cases.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[saved] {path}", flush=True)


def write_readme(data: ProjectData) -> None:
    text = f"""# AV-AND qualitative figures

Protocol: `{data.protocol}`

The figures are generated from the completed AV-AND feature cache and trained
linear probes. No raw videos are required. Each card contains ten temporal
segments and compares clean and intervened decisions from early concatenation
and AV-AND v2 Full. Feature-energy traces summarize the precomputed audio and
visual embeddings; the purple curve is AV-AND reliability and the dashed line
is the validation-selected gate threshold.

Files:

- `00_qualitative_storyboard`: one representative case from each narrative.
- `01_clean_rescue_cases`: clean cases improved by AV-AND.
- `02_cross_modal_conflict_cases`: cross-class audio or visual swaps.
- `03_unimodal_leakage_cases`: audio/visual removal cases.
- `04_temporal_shift_cases`: two-second audio shift cases.
- `05_failure_cases`: clean cases rejected or harmed by the gate.
- `selected_qualitative_cases.csv`: reproducible case selection manifest.
"""
    path = OUT / "README.md"
    path.write_text(text, encoding="utf-8")
    print(f"[saved] {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create AV-AND qualitative timeline figures.")
    parser.add_argument("--protocol", choices=("official", "group"), default="group")
    parser.add_argument("--dpi", type=int, default=260)
    args = parser.parse_args()

    data = load_project(args.protocol)

    required_conditions = [
        "clean",
        "audio_remove",
        "visual_remove",
        "audio_swap_cross_s42",
        "visual_swap_cross_s42",
        "audio_shift_2",
    ]
    outputs: dict[str, ConditionOutput] = {}
    for name in required_conditions:
        print(f"[infer] {name}", flush=True)
        outputs[name] = infer_condition(data, name)

    selections = select_cases(data, outputs)
    clean = outputs["clean"]

    create_storyboard(data, clean, outputs, selections, args.dpi)
    create_case_figure(
        data,
        clean,
        outputs,
        selections["clean_rescue"],
        "Clean cases rescued by AV-AND",
        "Selected when AV-AND recovers event segments missed by early feature concatenation.",
        "01_clean_rescue_cases",
        args.dpi,
    )
    create_case_figure(
        data,
        clean,
        outputs,
        selections["conflict"],
        "Cross-modal conflict rejection",
        "Cross-class audio or visual substitutions; AV-AND should suppress unsupported event decisions.",
        "02_cross_modal_conflict_cases",
        args.dpi,
    )
    create_case_figure(
        data,
        clean,
        outputs,
        selections["leakage"],
        "Unimodal leakage under modality removal",
        "Cases where concatenation retains a clean event after removing one modality while AV-AND rejects it.",
        "03_unimodal_leakage_cases",
        args.dpi,
    )
    create_case_figure(
        data,
        clean,
        outputs,
        selections["shift"],
        "Temporal misalignment cases",
        "Audio is shifted by two temporal segments; the panel compares segment-level decision stability.",
        "04_temporal_shift_cases",
        args.dpi,
    )
    create_case_figure(
        data,
        clean,
        outputs,
        selections["failure"],
        "AV-AND failure and over-rejection cases",
        "Clean event segments correctly predicted by concatenation but rejected or misclassified by AV-AND.",
        "05_failure_cases",
        args.dpi,
    )

    write_case_manifest(data, selections, outputs)
    write_readme(data)

    summary = {
        "protocol": data.protocol,
        "n_test_clips": int(len(data.test_indices)),
        "conditions_recomputed": required_conditions,
        "figures": [
            "00_qualitative_storyboard",
            "01_clean_rescue_cases",
            "02_cross_modal_conflict_cases",
            "03_unimodal_leakage_cases",
            "04_temporal_shift_cases",
            "05_failure_cases",
        ],
        "output_directory": str(OUT),
    }
    (OUT / "qualitative_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(f"[saved] {OUT / 'qualitative_summary.json'}", flush=True)
    print(f"[done] qualitative figures: {OUT}", flush=True)


if __name__ == "__main__":
    main()
