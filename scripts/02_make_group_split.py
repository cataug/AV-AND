#!/usr/bin/env python3

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/manifests/ave_manifest.csv"
OUT = ROOT / "data/manifests"

SEED = 42
SPLITS = ("train", "val", "test")


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


with INPUT.open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

n_total = len(rows)
official_targets = Counter(row["split"] for row in rows)

if set(official_targets) != set(SPLITS):
    raise RuntimeError(
        f"Unexpected official splits: {dict(official_targets)}"
    )

ratios = {
    split: official_targets[split] / n_total
    for split in SPLITS
}

classes = sorted({row["class_name"] for row in rows})
class_total = Counter(row["class_name"] for row in rows)

groups = defaultdict(list)

for index, row in enumerate(rows):
    groups[row["video_id"]].append(index)

group_class_counts = {}

for video_id, indices in groups.items():
    group_class_counts[video_id] = Counter(
        rows[index]["class_name"]
        for index in indices
    )

rng = random.Random(SEED)
tie_break = {
    video_id: rng.random()
    for video_id in groups
}

group_items = list(groups.items())

group_items.sort(
    key=lambda item: (
        -len(item[1]),
        -sum(
            1.0 / class_total[rows[index]["class_name"]]
            for index in item[1]
        ),
        tie_break[item[0]],
    )
)

assigned = {}
current_size = Counter()
current_class = {
    split: Counter()
    for split in SPLITS
}


def state_cost(split, size=None, counts=None):
    if size is None:
        size = current_size[split]

    if counts is None:
        counts = current_class[split]

    target_size = official_targets[split]

    size_error = (
        (size - target_size) / max(target_size, 1)
    ) ** 2

    overflow = (
        max(0, size - target_size) / max(target_size, 1)
    ) ** 2

    class_error = 0.0

    for class_name in classes:
        target = class_total[class_name] * ratios[split]
        observed = counts[class_name]

        class_error += (
            (observed - target) / max(target, 1.0)
        ) ** 2

    class_error /= max(len(classes), 1)

    return (
        50.0 * size_error
        + class_error
        + 500.0 * overflow
    )


def add_group(video_id, split):
    indices = groups[video_id]

    assigned[video_id] = split
    current_size[split] += len(indices)
    current_class[split].update(
        group_class_counts[video_id]
    )


def remove_group(video_id, split):
    indices = groups[video_id]

    current_size[split] -= len(indices)
    current_class[split].subtract(
        group_class_counts[video_id]
    )


for video_id, indices in group_items:
    best_split = None
    best_cost = None
    group_counts = group_class_counts[video_id]

    for split in SPLITS:
        projected_counts = current_class[split].copy()
        projected_counts.update(group_counts)

        cost = state_cost(
            split,
            size=current_size[split] + len(indices),
            counts=projected_counts,
        )

        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_split = split

    add_group(video_id, best_split)


# Refine assignments while reducing the global objective.
for _ in range(20):
    changed = False
    video_ids = list(assigned)
    rng.shuffle(video_ids)

    for video_id in video_ids:
        source = assigned[video_id]
        indices = groups[video_id]
        group_counts = group_class_counts[video_id]

        best_destination = source
        best_delta = 0.0

        for destination in SPLITS:
            if destination == source:
                continue

            source_after = current_class[source].copy()
            source_after.subtract(group_counts)

            destination_after = current_class[destination].copy()
            destination_after.update(group_counts)

            before = (
                state_cost(source)
                + state_cost(destination)
            )

            after = (
                state_cost(
                    source,
                    size=current_size[source] - len(indices),
                    counts=source_after,
                )
                + state_cost(
                    destination,
                    size=current_size[destination] + len(indices),
                    counts=destination_after,
                )
            )

            delta = after - before

            if delta < best_delta:
                best_delta = delta
                best_destination = destination

        if best_destination != source:
            remove_group(video_id, source)
            add_group(video_id, best_destination)
            changed = True

    if not changed:
        break


# Final size correction using whole video groups.
for _ in range(10000):
    overfull = [
        split
        for split in SPLITS
        if current_size[split] > official_targets[split]
    ]

    underfull = [
        split
        for split in SPLITS
        if current_size[split] < official_targets[split]
    ]

    if not overfull or not underfull:
        break

    source = max(
        overfull,
        key=lambda split:
        current_size[split] - official_targets[split],
    )

    destination = max(
        underfull,
        key=lambda split:
        official_targets[split] - current_size[split],
    )

    source_excess = (
        current_size[source] - official_targets[source]
    )

    destination_deficit = (
        official_targets[destination]
        - current_size[destination]
    )

    candidates = []

    for video_id, split in assigned.items():
        if split != source:
            continue

        group_size = len(groups[video_id])

        if (
            group_size <= source_excess
            and group_size <= destination_deficit
        ):
            candidates.append(video_id)

    if not candidates:
        break

    def class_move_cost(video_id):
        group_counts = group_class_counts[video_id]

        source_after = current_class[source].copy()
        source_after.subtract(group_counts)

        destination_after = current_class[destination].copy()
        destination_after.update(group_counts)

        return (
            state_cost(
                source,
                size=current_size[source] - len(groups[video_id]),
                counts=source_after,
            )
            + state_cost(
                destination,
                size=current_size[destination]
                + len(groups[video_id]),
                counts=destination_after,
            )
        )

    selected = min(candidates, key=class_move_cost)

    remove_group(selected, source)
    add_group(selected, destination)


for row in rows:
    row["official_split"] = row["split"]
    row["group_split"] = assigned[row["video_id"]]


# Confirm that each video ID belongs to one group split.
group_splits_by_video = defaultdict(set)

for row in rows:
    group_splits_by_video[row["video_id"]].add(
        row["group_split"]
    )

group_overlap = {
    video_id: splits
    for video_id, splits in group_splits_by_video.items()
    if len(splits) > 1
}

if group_overlap:
    raise RuntimeError(
        f"Group split still contains overlap: {group_overlap}"
    )


# Identify overlap in the original official split.
official_by_video = defaultdict(list)

for row in rows:
    official_by_video[row["video_id"]].append(row)

official_overlap_rows = []

for video_id, video_rows in official_by_video.items():
    official_splits = sorted({
        row["official_split"]
        for row in video_rows
    })

    if len(official_splits) <= 1:
        continue

    official_overlap_rows.append(
        {
            "video_id": video_id,
            "official_splits": "|".join(official_splits),
            "dataset_indices": "|".join(
                row["dataset_index"]
                for row in video_rows
            ),
            "classes": "|".join(
                row["class_name"]
                for row in video_rows
            ),
            "group_split": assigned[video_id],
        }
    )


manifest_fields = list(rows[0].keys())

write_csv(
    OUT / "ave_manifest_group_disjoint.csv",
    rows,
    manifest_fields,
)

write_csv(
    OUT / "official_cross_split_duplicates.csv",
    official_overlap_rows,
    [
        "video_id",
        "official_splits",
        "dataset_indices",
        "classes",
        "group_split",
    ],
)


class_summary = []

for class_name in classes:
    result = {
        "class_name": class_name,
        "total": class_total[class_name],
    }

    for split in SPLITS:
        result[f"{split}_count"] = sum(
            1
            for row in rows
            if (
                row["class_name"] == class_name
                and row["group_split"] == split
            )
        )

        result[f"{split}_target"] = round(
            class_total[class_name] * ratios[split],
            3,
        )

    class_summary.append(result)

write_csv(
    OUT / "group_split_class_summary.csv",
    class_summary,
    [
        "class_name",
        "total",
        "train_count",
        "train_target",
        "val_count",
        "val_target",
        "test_count",
        "test_target",
    ],
)


for split in SPLITS:
    order = sorted(
        int(row["dataset_index"])
        for row in rows
        if row["group_split"] == split
    )

    with h5py.File(
        OUT / f"group_{split}_order.h5",
        "w",
    ) as h5:
        h5.create_dataset(
            "order",
            data=np.asarray(order, dtype=np.int64),
        )


group_counts = Counter(
    row["group_split"]
    for row in rows
)

summary_lines = [
    f"seed={SEED}",
    f"rows={n_total}",
    f"unique_video_ids={len(groups)}",
    f"official_split_counts={dict(official_targets)}",
    f"group_split_counts={dict(group_counts)}",
    (
        "official_video_ids_crossing_splits="
        f"{len(official_overlap_rows)}"
    ),
    "group_video_ids_crossing_splits=0",
    (
        "group_count_by_split="
        + str({
            split: len({
                row["video_id"]
                for row in rows
                if row["group_split"] == split
            })
            for split in SPLITS
        })
    ),
]

(OUT / "group_split_summary.txt").write_text(
    "\n".join(summary_lines) + "\n",
    encoding="utf-8",
)

print("=== GROUP-DISJOINT SPLIT CREATED ===")

for line in summary_lines:
    print(line)

print()
print("Created:")
print(OUT / "ave_manifest_group_disjoint.csv")
print(OUT / "official_cross_split_duplicates.csv")
print(OUT / "group_split_class_summary.csv")
print(OUT / "group_train_order.h5")
print(OUT / "group_val_order.h5")
print(OUT / "group_test_order.h5")
print(OUT / "group_split_summary.txt")
