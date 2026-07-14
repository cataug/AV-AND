#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figures_wow"
OUT.mkdir(parents=True, exist_ok=True)

V1 = ROOT / "outputs" / "reports" / "main_summary.csv"
V2 = ROOT / "outputs" / "v2" / "reports" / "main_summary.csv"


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 17,
    "axes.titlesize": 26,
    "axes.labelsize": 20,
    "axes.titleweight": "bold",
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 15,
    "figure.titlesize": 28,
    "axes.linewidth": 1.2,
    "savefig.dpi": 260,
})


DISPLAY = {
    "audio_only": "Audio only",
    "visual_only": "Visual only",
    "average": "Average",
    "product": "Product",
    "concat": "Concat",
    "max_confidence": "Max confidence",
    "entropy_weighted": "Entropy weighted",
    "avand_js": "AV-AND JS",
    "avand_v2_no_js": "AV-AND v2 no-JS",
    "avand_v2_no_agreement": "AV-AND v2 no-agreement",
    "avand_v2_full": "AV-AND v2 Full",
}

METHOD_ORDER = [
    "audio_only",
    "visual_only",
    "average",
    "product",
    "concat",
    "avand_js",
    "avand_v2_no_js",
    "avand_v2_no_agreement",
    "avand_v2_full",
]

METHOD_COLORS = {
    "audio_only": "#A7B0C0",
    "visual_only": "#8CC7A1",
    "average": "#6AAED6",
    "product": "#4F88C6",
    "concat": "#E6A23C",
    "avand_js": "#9B8AFB",
    "avand_v2_no_js": "#E978A8",
    "avand_v2_no_agreement": "#7A5AF8",
    "avand_v2_full": "#D946EF",
}

PROTOCOL_STYLES = {
    "official": {"label": "Official split", "alpha": 0.95, "edge": "#1f2937"},
    "group": {"label": "Group-disjoint split", "alpha": 0.75, "edge": "#111827"},
}


def maybe_float(x: str):
    if x is None:
        return np.nan
    x = str(x).strip()
    if x == "" or x.lower() == "nan":
        return np.nan
    try:
        return float(x)
    except Exception:
        return x


def read_csv(path: Path):
    if not path.exists():
        return []

    rows = []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            parsed = {}
            for k, v in row.items():
                parsed[k] = maybe_float(v)
            rows.append(parsed)
    return rows


def merge_results():
    rows = []
    rows.extend(read_csv(V1))
    rows.extend(read_csv(V2))

    keep = []
    for row in rows:
        method = row.get("method")
        protocol = row.get("protocol")
        if method in METHOD_ORDER and protocol in ("official", "group"):
            keep.append(row)
    return keep


def key(protocol, method):
    return f"{protocol}::{method}"


def as_map(rows):
    return {
        key(r["protocol"], r["method"]): r
        for r in rows
    }


def get_row(rows_map, protocol, method):
    return rows_map.get(key(protocol, method))


def gradient_background(ax, top="#F8FAFF", bottom="#FFFFFF", alpha=1.0):
    n = 256
    top_rgba = np.array(to_rgba(top, alpha))
    bottom_rgba = np.array(to_rgba(bottom, alpha))
    grad = np.zeros((n, 2, 4))
    for i, t in enumerate(np.linspace(0, 1, n)):
        grad[i, :, :] = (1 - t) * top_rgba + t * bottom_rgba

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    ax.imshow(
        grad,
        extent=[xmin, xmax, ymin, ymax],
        aspect="auto",
        zorder=0,
        interpolation="bicubic",
    )


def add_title_box(ax, title, subtitle):
    ax.set_title(title, pad=18)
    ax.text(
        0.0, 1.035, subtitle,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=14,
        color="#374151",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor=(1, 1, 1, 0.80),
            edgecolor=(0.75, 0.78, 0.84, 1.0),
            linewidth=1.0,
        ),
        zorder=10,
    )


def style_axis(ax):
    ax.grid(axis="x", linestyle="--", linewidth=0.8, alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def gradient_barh(ax, y, width, height, color, left=0.0, n=80, zorder=3):
    if np.isnan(width):
        return
    rgba = np.array(to_rgba(color, 1.0))
    for i, frac in enumerate(np.linspace(0.18, 1.00, n)):
        seg = width / n
        x0 = left + i * seg
        ax.barh(
            y,
            seg,
            height=height,
            left=x0,
            color=(rgba[0], rgba[1], rgba[2], frac * 0.95),
            edgecolor="none",
            zorder=zorder,
        )
    ax.barh(
        y,
        width,
        height=height,
        left=left,
        facecolor=(0, 0, 0, 0),
        edgecolor=(rgba[0] * 0.65, rgba[1] * 0.65, rgba[2] * 0.65, 0.95),
        linewidth=1.2,
        zorder=zorder + 0.2,
    )


def annotate_value(ax, x, y, text, color="#111827"):
    ax.text(
        x, y, text,
        ha="left",
        va="center",
        fontsize=13,
        color=color,
        bbox=dict(
            boxstyle="round,pad=0.20",
            facecolor=(1, 1, 1, 0.88),
            edgecolor=(0.78, 0.82, 0.88, 1.0),
            linewidth=0.8,
        ),
        zorder=6,
    )


def savefig(fig, name):
    png = OUT / f"{name}.png"
    pdf = OUT / f"{name}.pdf"
    fig.savefig(
        png,
        bbox_inches="tight",
        pad_inches=0.20,
        facecolor="white",
    )
    fig.savefig(
        pdf,
        bbox_inches="tight",
        pad_inches=0.20,
        facecolor="white",
    )
    plt.close(fig)
    print(f"[saved] {png}")
    print(f"[saved] {pdf}")


def plot_clean_event_macro_f1(rows_map):
    methods = [m for m in METHOD_ORDER if get_row(rows_map, "official", m) or get_row(rows_map, "group", m)]
    methods = sorted(
        methods,
        key=lambda m: (
            get_row(rows_map, "official", m)["clean_event_macro_f1"]
            if get_row(rows_map, "official", m) else -1
        )
    )

    fig, ax = plt.subplots(figsize=(16, 9))
    y = np.arange(len(methods))
    h = 0.34

    ax.set_xlim(0.0, 0.80)
    ax.set_ylim(-0.8, len(methods) - 0.2)
    gradient_background(ax, top="#F7F7FF", bottom="#FFFFFF")
    style_axis(ax)

    for i, method in enumerate(methods):
        color = METHOD_COLORS.get(method, "#6AAED6")
        off = get_row(rows_map, "official", method)
        grp = get_row(rows_map, "group", method)

        if off:
            gradient_barh(ax, y[i] - h/2, off["clean_event_macro_f1"], h, color)
            annotate_value(ax, off["clean_event_macro_f1"] + 0.008, y[i] - h/2, f'{off["clean_event_macro_f1"]:.3f}')

        if grp:
            gradient_barh(ax, y[i] + h/2, grp["clean_event_macro_f1"], h, color)
            annotate_value(ax, grp["clean_event_macro_f1"] + 0.008, y[i] + h/2, f'{grp["clean_event_macro_f1"]:.3f}')

    ax.set_yticks(y)
    ax.set_yticklabels([DISPLAY.get(m, m) for m in methods])
    ax.set_xlabel("Clean event macro-F1")
    ax.invert_yaxis()

    add_title_box(
        ax,
        "Clean event macro-F1 across methods",
        "Paired horizontal bars for official and group-disjoint protocols; larger is better.",
    )

    ax.text(
        0.68, 1.02, "Official",
        transform=ax.transAxes,
        ha="center", va="center",
        fontsize=14,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=(1,1,1,0.9), edgecolor="#9CA3AF"),
    )
    ax.text(
        0.84, 1.02, "Group-disjoint",
        transform=ax.transAxes,
        ha="center", va="center",
        fontsize=14,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=(1,1,1,0.9), edgecolor="#9CA3AF"),
    )

    # Small marker legend
    ax.plot([0.61, 0.66], [1.02, 1.02], transform=ax.transAxes, linewidth=9, alpha=0.95, color="#6366F1", solid_capstyle="round")
    ax.plot([0.77, 0.82], [1.02, 1.02], transform=ax.transAxes, linewidth=9, alpha=0.65, color="#6366F1", solid_capstyle="round")

    savefig(fig, "01_clean_event_macro_f1")


def plot_tradeoff(rows_map):
    fig, ax = plt.subplots(figsize=(14, 10))

    ax.set_xlim(0.45, 0.75)
    ax.set_ylim(0.15, 0.60)
    gradient_background(ax, top="#F4FBFF", bottom="#FFFFFF")
    style_axis(ax)

    add_title_box(
        ax,
        "Joint-reliance trade-off",
        "x: clean event macro-F1, y: 1 − mean ULR. Larger is better on both axes.",
    )

    for protocol in ("official", "group"):
        for method in METHOD_ORDER:
            row = get_row(rows_map, protocol, method)
            if not row:
                continue
            x = row["clean_event_macro_f1"]
            y = 1.0 - row["mean_ulr"]
            if np.isnan(x) or np.isnan(y):
                continue

            c = METHOD_COLORS.get(method, "#6AAED6")
            size = 260
            edge = PROTOCOL_STYLES[protocol]["edge"]
            face_alpha = 0.95 if protocol == "official" else 0.60

            ax.scatter(
                x, y,
                s=size,
                c=[to_rgba(c, face_alpha)],
                edgecolors=edge,
                linewidths=1.6,
                zorder=4,
            )

            label = f'{DISPLAY.get(method, method)} ({protocol[0].upper()})'
            ax.text(
                x + 0.004,
                y + 0.004,
                label,
                fontsize=12.2,
                ha="left",
                va="bottom",
                bbox=dict(
                    boxstyle="round,pad=0.25",
                    facecolor=(1, 1, 1, 0.82),
                    edgecolor=(0.78, 0.82, 0.88, 1.0),
                    linewidth=0.8,
                ),
                zorder=5,
            )

    ax.set_xlabel("Clean event macro-F1")
    ax.set_ylabel("Joint reliance score = 1 − mean ULR")

    ax.text(
        0.02, 0.04,
        "Upper-right is best.\nFilled = official, lighter = group-disjoint.",
        transform=ax.transAxes,
        fontsize=13,
        color="#374151",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=(1,1,1,0.88), edgecolor="#D1D5DB"),
    )

    savefig(fig, "02_tradeoff_eventF1_vs_joint_reliance")


def plot_conflict_rejection(rows_map):
    methods = ["concat", "average", "product", "avand_js", "avand_v2_no_js", "avand_v2_no_agreement", "avand_v2_full"]
    methods = [m for m in methods if get_row(rows_map, "official", m) or get_row(rows_map, "group", m)]

    fig, ax = plt.subplots(figsize=(16, 9))
    y = np.arange(len(methods))
    h = 0.34

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(-0.8, len(methods) - 0.2)
    gradient_background(ax, top="#FFF8FB", bottom="#FFFFFF")
    style_axis(ax)

    for i, method in enumerate(methods):
        c = METHOD_COLORS.get(method, "#6AAED6")
        off = get_row(rows_map, "official", method)
        grp = get_row(rows_map, "group", method)

        if off:
            score = 1.0 - off["cross_swap_cf_fpr"]
            gradient_barh(ax, y[i] - h/2, score, h, c)
            annotate_value(ax, score + 0.012, y[i] - h/2, f"{score:.3f}")

        if grp:
            score = 1.0 - grp["cross_swap_cf_fpr"]
            gradient_barh(ax, y[i] + h/2, score, h, c)
            annotate_value(ax, score + 0.012, y[i] + h/2, f"{score:.3f}")

    ax.set_yticks(y)
    ax.set_yticklabels([DISPLAY[m] for m in methods])
    ax.set_xlabel("Conflict rejection rate = 1 − cross-swap CF-FPR")
    ax.invert_yaxis()

    add_title_box(
        ax,
        "Cross-modal conflict rejection",
        "Measures how often the method rejects destructive cross-modal swaps; larger is better.",
    )

    savefig(fig, "03_conflict_rejection")


def plot_destructive_rejection(rows_map):
    methods = ["concat", "average", "product", "avand_js", "avand_v2_no_js", "avand_v2_no_agreement", "avand_v2_full"]
    methods = [m for m in methods if get_row(rows_map, "official", m) or get_row(rows_map, "group", m)]

    fig, ax = plt.subplots(figsize=(16, 9))
    y = np.arange(len(methods))
    h = 0.34

    ax.set_xlim(0.0, 0.62)
    ax.set_ylim(-0.8, len(methods) - 0.2)
    gradient_background(ax, top="#F7FFF8", bottom="#FFFFFF")
    style_axis(ax)

    for i, method in enumerate(methods):
        c = METHOD_COLORS.get(method, "#6AAED6")
        off = get_row(rows_map, "official", method)
        grp = get_row(rows_map, "group", method)

        if off:
            score = off["mean_destructive_rejection_accuracy"]
            gradient_barh(ax, y[i] - h/2, score, h, c)
            annotate_value(ax, score + 0.010, y[i] - h/2, f"{score:.3f}")

        if grp:
            score = grp["mean_destructive_rejection_accuracy"]
            gradient_barh(ax, y[i] + h/2, score, h, c)
            annotate_value(ax, score + 0.010, y[i] + h/2, f"{score:.3f}")

    ax.set_yticks(y)
    ax.set_yticklabels([DISPLAY[m] for m in methods])
    ax.set_xlabel("Mean destructive rejection accuracy")
    ax.invert_yaxis()

    add_title_box(
        ax,
        "Destructive-condition rejection",
        "Average accuracy of rejecting destructive interventions; larger is better.",
    )

    savefig(fig, "04_destructive_rejection_accuracy")


def plot_protocol_gap(rows_map):
    methods = ["audio_only", "visual_only", "average", "product", "concat", "avand_js", "avand_v2_no_agreement", "avand_v2_full"]
    methods = [m for m in methods if get_row(rows_map, "official", m) and get_row(rows_map, "group", m)]

    methods = sorted(
        methods,
        key=lambda m: get_row(rows_map, "official", m)["clean_event_macro_f1"],
        reverse=True,
    )

    fig, ax = plt.subplots(figsize=(14, 10))
    gradient_background(ax, top="#FFFDF5", bottom="#FFFFFF")
    style_axis(ax)

    ypos = np.arange(len(methods))[::-1]

    off_x = 0.0
    grp_x = 1.0
    ax.set_xlim(-0.20, 1.20)
    ax.set_ylim(-0.8, len(methods) - 0.2)

    for y, method in zip(ypos, methods):
        off = get_row(rows_map, "official", method)["clean_event_macro_f1"]
        grp = get_row(rows_map, "group", method)["clean_event_macro_f1"]
        color = METHOD_COLORS.get(method, "#6AAED6")

        ax.plot([off_x, grp_x], [y, y], color=(0.7, 0.72, 0.77, 0.55), linewidth=2.0, zorder=1)

        ax.scatter([off_x], [y], s=340, c=[to_rgba(color, 0.95)], edgecolors="#111827", linewidths=1.2, zorder=4)
        ax.scatter([grp_x], [y], s=340, c=[to_rgba(color, 0.65)], edgecolors="#111827", linewidths=1.2, zorder=4)

        ax.text(
            off_x - 0.03, y, f"{off:.3f}",
            ha="right", va="center",
            fontsize=13,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=(1,1,1,0.88), edgecolor="#D1D5DB"),
            zorder=5,
        )
        ax.text(
            grp_x + 0.03, y, f"{grp:.3f}",
            ha="left", va="center",
            fontsize=13,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=(1,1,1,0.88), edgecolor="#D1D5DB"),
            zorder=5,
        )

        ax.text(
            0.5, y + 0.18, DISPLAY[method],
            ha="center", va="center",
            fontsize=14,
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=(1,1,1,0.82), edgecolor="#CBD5E1"),
            zorder=5,
        )

    ax.set_xticks([off_x, grp_x])
    ax.set_xticklabels(["Official split", "Group-disjoint split"], fontsize=18)
    ax.set_yticks([])

    add_title_box(
        ax,
        "Protocol sensitivity of clean event macro-F1",
        "Slope-style comparison between the official and group-disjoint evaluation protocols.",
    )

    savefig(fig, "05_protocol_gap_event_macro_f1")


def plot_v2_focus(rows_map):
    methods = ["concat", "avand_v2_no_js", "avand_v2_no_agreement", "avand_v2_full"]
    metrics = [
        ("clean_event_macro_f1", "Clean event macro-F1"),
        ("mean_ulr", "Mean ULR ↓"),
        ("cross_swap_cf_fpr", "Cross-swap CF-FPR ↓"),
        ("mean_destructive_rejection_accuracy", "Destructive rejection ↑"),
    ]

    # Build normalized "higher is better" summary score
    fig, ax = plt.subplots(figsize=(16, 9))
    gradient_background(ax, top="#F8F5FF", bottom="#FFFFFF")
    style_axis(ax)

    bar_positions = []
    labels = []
    values = []
    colors = []
    x = 0

    for protocol in ("official", "group"):
        for method in methods:
            row = get_row(rows_map, protocol, method)
            if not row:
                continue

            components = []
            for metric, _ in metrics:
                value = row[metric]
                if metric in ("mean_ulr", "cross_swap_cf_fpr"):
                    value = 1.0 - value
                components.append(value)

            score = float(np.mean(components))
            bar_positions.append(x)
            labels.append(f'{DISPLAY[method]}\n{protocol}')
            values.append(score)
            colors.append(METHOD_COLORS.get(method, "#6AAED6"))
            x += 1

    ax.set_xlim(-0.8, len(bar_positions) - 0.2)
    ax.set_ylim(0.0, 0.82)

    for x, val, c in zip(bar_positions, values, colors):
        for frac in np.linspace(0.14, 1.0, 90):
            ax.bar(
                x,
                val / 90.0,
                bottom=val * (frac - 1/90.0),
                width=0.74,
                color=to_rgba(c, 0.10 + 0.85 * frac),
                edgecolor="none",
                zorder=3,
            )
        ax.bar(
            x, val, width=0.74,
            facecolor=(0,0,0,0),
            edgecolor=to_rgba(c, 0.95),
            linewidth=1.2,
            zorder=4,
        )
        ax.text(
            x, val + 0.018, f"{val:.3f}",
            ha="center", va="bottom",
            fontsize=13,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=(1,1,1,0.88), edgecolor="#D1D5DB"),
        )

    ax.set_xticks(bar_positions)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Composite higher-is-better summary score")

    add_title_box(
        ax,
        "Focused comparison of the strongest methods",
        "Composite score averages clean event F1, joint reliance, conflict rejection, and destructive rejection.",
    )

    savefig(fig, "06_v2_focus_composite")


def main():
    rows = merge_results()
    if not rows:
        raise SystemExit("No rows found in outputs/reports/main_summary.csv or outputs/v2/reports/main_summary.csv")

    rows_map = as_map(rows)

    plot_clean_event_macro_f1(rows_map)
    plot_tradeoff(rows_map)
    plot_conflict_rejection(rows_map)
    plot_destructive_rejection(rows_map)
    plot_protocol_gap(rows_map)
    plot_v2_focus(rows_map)

    print("\nDone. Figures are in:")
    print(OUT)


if __name__ == "__main__":
    main()
