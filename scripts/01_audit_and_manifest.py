#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FEATURES = DATA / "features"
OUT = DATA / "manifests"
OUT.mkdir(parents=True, exist_ok=True)

META_DIRS = [
    ROOT / "external" / "AVE-ECCV18" / "data",
    DATA / "official_metadata",
    DATA,
    FEATURES,
]


def rel(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def find_file(name: str, feature: bool = False) -> Path | None:
    directories = ([FEATURES, DATA] + META_DIRS) if feature else META_DIRS

    seen = set()
    for directory in directories:
        directory = directory.resolve()
        if directory in seen:
            continue
        seen.add(directory)

        path = directory / name
        if path.is_file():
            return path

    return None


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def h5_datasets(path: Path) -> tuple[list[dict], dict]:
    rows: list[dict] = []

    info = {
        "valid": False,
        "key": "",
        "shape": (),
        "dtype": "",
        "error": "",
        "sample_stats": [],
    }

    try:
        with h5py.File(path, "r") as h5:

            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    rows.append(
                        {
                            "file": rel(path),
                            "dataset": name,
                            "shape": json.dumps(
                                tuple(int(x) for x in obj.shape)
                            ),
                            "dtype": str(obj.dtype),
                            "chunks": (
                                json.dumps(obj.chunks)
                                if obj.chunks is not None
                                else ""
                            ),
                            "compression": obj.compression or "",
                        }
                    )

            h5.visititems(visit)

            if not rows:
                raise ValueError("HDF5 file contains no datasets")

            key = (
                "avadataset"
                if "avadataset" in h5
                else rows[0]["dataset"]
            )

            dataset = h5[key]

            info.update(
                valid=True,
                key=key,
                shape=tuple(int(x) for x in dataset.shape),
                dtype=str(dataset.dtype),
            )

            if dataset.ndim > 0 and dataset.shape[0] > 0:
                indices = sorted(
                    {
                        0,
                        int(dataset.shape[0]) - 1,
                    }
                )

                for index in indices:
                    sample = np.asarray(dataset[index])
                    finite = np.isfinite(sample)

                    info["sample_stats"].append(
                        {
                            "index": index,
                            "shape": tuple(
                                int(x) for x in sample.shape
                            ),
                            "finite_fraction": (
                                float(finite.mean())
                                if sample.size
                                else 1.0
                            ),
                            "min": (
                                float(np.nanmin(sample))
                                if sample.size
                                else None
                            ),
                            "max": (
                                float(np.nanmax(sample))
                                if sample.size
                                else None
                            ),
                            "mean": (
                                float(np.nanmean(sample))
                                if sample.size
                                else None
                            ),
                            "std": (
                                float(np.nanstd(sample))
                                if sample.size
                                else None
                            ),
                        }
                    )

    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"

    return rows, info


def load_h5(
    path: Path,
    preferred_key: str,
) -> tuple[np.ndarray | None, str, str]:

    try:
        with h5py.File(path, "r") as h5:
            keys: list[str] = []

            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    keys.append(name)

            h5.visititems(visit)

            if not keys:
                return None, "", "No datasets found"

            key = (
                preferred_key
                if preferred_key in h5
                else keys[0]
            )

            return np.asarray(h5[key][:]), key, ""

    except Exception as exc:
        return None, "", f"{type(exc).__name__}: {exc}"


def parse_annotations(
    path: Path,
) -> tuple[list[dict], list[str]]:

    rows: list[dict] = []
    errors: list[str] = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, raw_line in enumerate(file, 1):
            line = raw_line.strip()

            if not line:
                continue

            parts = [
                value.strip()
                for value in line.split("&")
            ]

            if len(parts) != 5:
                errors.append(
                    f"line {line_number}: "
                    f"expected 5 fields, found {len(parts)}"
                )
                continue

            (
                class_name,
                video_id,
                quality,
                start_raw,
                end_raw,
            ) = parts

            try:
                start = int(start_raw)
                end = int(end_raw)
            except ValueError:
                errors.append(
                    f"line {line_number}: invalid interval "
                    f"{start_raw}, {end_raw}"
                )
                continue

            if not 0 <= start < end <= 10:
                errors.append(
                    f"line {line_number}: "
                    f"interval [{start}, {end}) outside 0..10"
                )

            event_segments = "".join(
                "1" if start <= second < end else "0"
                for second in range(10)
            )

            rows.append(
                {
                    "dataset_index": len(rows),
                    "video_id": video_id,
                    "class_name": class_name,
                    "quality": quality,
                    "event_start_sec": start,
                    "event_end_sec": end,
                    "event_duration_sec": end - start,
                    "event_segments": event_segments,
                }
            )

    return rows, errors


def main() -> None:
    print("=== AV-AND dataset audit ===")
    print("Project root:", ROOT)
    print("Features:    ", FEATURES)
    print("Output:      ", OUT)
    print()

    file_rows = []

    if DATA.exists():
        for path in sorted(
            item
            for item in DATA.rglob("*")
            if item.is_file()
        ):
            size = path.stat().st_size

            file_rows.append(
                {
                    "path": rel(path),
                    "suffix": path.suffix.lower(),
                    "size_bytes": size,
                    "size_mib": round(size / 1024**2, 3),
                    "size_gib": round(size / 1024**3, 6),
                }
            )

    write_csv(
        OUT / "file_inventory.csv",
        file_rows,
        [
            "path",
            "suffix",
            "size_bytes",
            "size_mib",
            "size_gib",
        ],
    )

    all_h5_rows = []
    h5_info: dict[Path, dict] = {}

    if DATA.exists():
        h5_paths = sorted(DATA.rglob("*.h5"))
    else:
        h5_paths = []

    for path in h5_paths:
        dataset_rows, info = h5_datasets(path)

        all_h5_rows.extend(dataset_rows)
        h5_info[path.resolve()] = info

        if info["valid"]:
            print(
                f"OK  {rel(path)}\n"
                f"    key={info['key']}\n"
                f"    shape={info['shape']}\n"
                f"    dtype={info['dtype']}"
            )

            for stat in info["sample_stats"]:
                print(
                    f"    sample[{stat['index']}] "
                    f"shape={stat['shape']} "
                    f"finite={stat['finite_fraction']:.6f} "
                    f"mean={stat['mean']:.6f} "
                    f"std={stat['std']:.6f}"
                )
        else:
            print(
                f"BAD {rel(path)}: {info['error']}"
            )

    write_csv(
        OUT / "h5_inventory.csv",
        all_h5_rows,
        [
            "file",
            "dataset",
            "shape",
            "dtype",
            "chunks",
            "compression",
        ],
    )

    annotations_path = find_file("Annotations.txt")
    labels_path = find_file("labels.h5")

    visual_path = find_file(
        "visual_feature.h5",
        feature=True,
    )

    audio_path = find_file(
        "audio_feature.h5",
        feature=True,
    )

    summary = [
        f"annotations={rel(annotations_path) or 'MISSING'}",
        f"labels={rel(labels_path) or 'MISSING'}",
        f"visual={rel(visual_path) or 'MISSING'}",
        f"audio={rel(audio_path) or 'MISSING'}",
    ]

    if annotations_path is None:
        summary.append(
            "manifest_status=FAILED: Annotations.txt not found"
        )

        (OUT / "audit_summary.txt").write_text(
            "\n".join(summary) + "\n",
            encoding="utf-8",
        )

        print()
        print("Annotations.txt not found.")
        print("Checked locations:")

        for directory in META_DIRS:
            print(" ", directory / "Annotations.txt")

        print()
        print("HDF5 inventories were still created in:")
        print(OUT)
        return

    annotations, annotation_errors = parse_annotations(
        annotations_path
    )

    sample_count = len(annotations)

    split_by_index: dict[int, str] = {}
    split_position: dict[int, int] = {}

    split_counts = {}
    split_notes = []
    overlaps = []

    for split in ("train", "val", "test"):
        path = find_file(f"{split}_order.h5")

        if path is None:
            split_notes.append(f"{split}=MISSING")
            continue

        order, key, error = load_h5(path, "order")

        if order is None:
            split_notes.append(
                f"{split}=ERROR:{error}"
            )
            continue

        order = (
            np.asarray(order)
            .reshape(-1)
            .astype(np.int64)
        )

        index_base = "0-based"

        if (
            order.size
            and order.min() >= 1
            and order.max() == sample_count
        ):
            order = order - 1
            index_base = "converted-from-1-based"

        split_counts[split] = int(order.size)

        split_notes.append(
            f"{split}={order.size},"
            f"{index_base},key={key}"
        )

        for position, raw_index in enumerate(order.tolist()):
            index = int(raw_index)

            if not 0 <= index < sample_count:
                split_notes.append(
                    f"{split}:out-of-range={index}"
                )
                continue

            if index in split_by_index:
                overlaps.append(
                    (
                        index,
                        split_by_index[index],
                        split,
                    )
                )
                continue

            split_by_index[index] = split
            split_position[index] = position

    visual_info = {}

    if visual_path is not None:
        visual_info = h5_info.get(
            visual_path.resolve(),
            {},
        )

        if not visual_info:
            _, visual_info = h5_datasets(visual_path)

    audio_info = {}

    if audio_path is not None:
        audio_info = h5_info.get(
            audio_path.resolve(),
            {},
        )

        if not audio_info:
            _, audio_info = h5_datasets(audio_path)

    visual_valid = bool(
        visual_info.get("valid")
    )

    audio_valid = bool(
        audio_info.get("valid")
    )

    visual_count = (
        int(visual_info["shape"][0])
        if visual_valid
        else 0
    )

    audio_count = (
        int(audio_info["shape"][0])
        if audio_valid
        else 0
    )

    label_shape = ()
    label_key = ""
    label_error = ""
    label_ids = None
    background_id = ""

    class_votes: dict[str, list[int]] = defaultdict(list)

    event_class_ids = {}
    label_nonbackground_count = {}
    interval_match = {}

    if labels_path is not None:
        labels, label_key, label_error = load_h5(
            labels_path,
            "avadataset",
        )

        if labels is not None:
            label_shape = tuple(
                int(x) for x in labels.shape
            )

            if labels.ndim == 3:
                label_ids = (
                    labels
                    .argmax(axis=2)
                    .astype(np.int16)
                )

                background_id = int(
                    np.bincount(
                        label_ids.reshape(-1)
                    ).argmax()
                )

                usable_count = min(
                    sample_count,
                    label_ids.shape[0],
                )

                for index in range(usable_count):
                    ids = label_ids[index]

                    non_background = ids[
                        ids != background_id
                    ]

                    label_nonbackground_count[index] = int(
                        non_background.size
                    )

                    if non_background.size:
                        class_id = Counter(
                            non_background.tolist()
                        ).most_common(1)[0][0]

                        event_class_ids[index] = int(
                            class_id
                        )

                        class_votes[
                            annotations[index]["class_name"]
                        ].append(int(class_id))

                    expected_mask = np.array(
                        [
                            int(value)
                            for value in annotations[index][
                                "event_segments"
                            ]
                        ],
                        dtype=np.int8,
                    )

                    actual_mask = (
                        ids != background_id
                    ).astype(np.int8)

                    interval_match[index] = bool(
                        np.array_equal(
                            expected_mask,
                            actual_mask,
                        )
                    )

    class_to_id = {}

    for class_name, ids in class_votes.items():
        if ids:
            class_to_id[class_name] = (
                Counter(ids)
                .most_common(1)[0][0]
            )

    manifest = []

    for annotation in annotations:
        index = int(
            annotation["dataset_index"]
        )

        manifest.append(
            {
                **annotation,
                "class_id": class_to_id.get(
                    annotation["class_name"],
                    "",
                ),
                "split": split_by_index.get(
                    index,
                    "unknown",
                ),
                "split_position": split_position.get(
                    index,
                    "",
                ),
                "visual_available": int(
                    visual_valid
                    and index < visual_count
                ),
                "visual_file": rel(visual_path),
                "visual_key": visual_info.get(
                    "key",
                    "",
                ),
                "visual_index": (
                    index
                    if visual_valid
                    and index < visual_count
                    else ""
                ),
                "audio_available": int(
                    audio_valid
                    and index < audio_count
                ),
                "audio_file": rel(audio_path),
                "audio_key": audio_info.get(
                    "key",
                    "",
                ),
                "audio_index": (
                    index
                    if audio_valid
                    and index < audio_count
                    else ""
                ),
                "labels_available": int(
                    label_ids is not None
                    and index < label_ids.shape[0]
                ),
                "label_event_class_id": (
                    event_class_ids.get(index, "")
                ),
                "label_nonbackground_segments": (
                    label_nonbackground_count.get(
                        index,
                        "",
                    )
                ),
                "label_interval_matches_annotation": (
                    int(interval_match[index])
                    if index in interval_match
                    else ""
                ),
            }
        )

    manifest_fields = [
        "dataset_index",
        "video_id",
        "class_name",
        "class_id",
        "quality",
        "event_start_sec",
        "event_end_sec",
        "event_duration_sec",
        "event_segments",
        "split",
        "split_position",
        "visual_available",
        "visual_file",
        "visual_key",
        "visual_index",
        "audio_available",
        "audio_file",
        "audio_key",
        "audio_index",
        "labels_available",
        "label_event_class_id",
        "label_nonbackground_segments",
        "label_interval_matches_annotation",
    ]

    write_csv(
        OUT / "ave_manifest.csv",
        manifest,
        manifest_fields,
    )

    class_counts: dict[str, Counter] = defaultdict(
        Counter
    )

    for row in manifest:
        class_name = row["class_name"]
        split = row["split"]

        class_counts[class_name]["total"] += 1
        class_counts[class_name][split] += 1

    class_rows = []

    for class_name, counts in sorted(
        class_counts.items()
    ):
        class_rows.append(
            {
                "class_name": class_name,
                "class_id": class_to_id.get(
                    class_name,
                    "",
                ),
                "n_total": counts["total"],
                "n_train": counts["train"],
                "n_val": counts["val"],
                "n_test": counts["test"],
                "n_unknown": counts["unknown"],
            }
        )

    write_csv(
        OUT / "class_manifest.csv",
        class_rows,
        [
            "class_name",
            "class_id",
            "n_total",
            "n_train",
            "n_val",
            "n_test",
            "n_unknown",
        ],
    )

    unknown_split_count = sum(
        row["split"] == "unknown"
        for row in manifest
    )

    visual_shape = visual_info.get(
        "shape",
        (),
    )

    audio_shape = audio_info.get(
        "shape",
        (),
    )

    summary.extend(
        [
            f"annotation_rows={sample_count}",
            (
                "annotation_rows_expected_4143="
                f"{sample_count == 4143}"
            ),
            f"annotation_errors={len(annotation_errors)}",
            (
                "unique_video_ids="
                f"{len({row['video_id'] for row in annotations})}"
            ),
            f"unique_classes={len(class_rows)}",
            f"split_counts={split_counts}",
            f"split_assigned={len(split_by_index)}",
            f"split_unknown={unknown_split_count}",
            f"split_overlaps={len(overlaps)}",
            f"split_notes={split_notes}",
            f"visual_valid={visual_valid}",
            f"visual_shape={visual_shape}",
            (
                "visual_expected_shape="
                "(4143, 10, 7, 7, 512)"
            ),
            (
                "visual_shape_matches_expected="
                f"{visual_shape == (4143, 10, 7, 7, 512)}"
            ),
            f"audio_valid={audio_valid}",
            f"audio_shape={audio_shape}",
            f"labels_shape={label_shape}",
            f"labels_key={label_key}",
            f"labels_error={label_error}",
            f"background_class_id={background_id}",
            (
                "label_interval_matches="
                f"{sum(interval_match.values()) if interval_match else 0}"
            ),
            (
                "label_interval_mismatches="
                f"{sum(not value for value in interval_match.values()) if interval_match else 0}"
            ),
            "manifest_status=CREATED",
        ]
    )

    if annotation_errors:
        summary.append(
            "annotation_error_examples="
            f"{annotation_errors[:20]}"
        )

    if overlaps:
        summary.append(
            f"split_overlap_examples={overlaps[:20]}"
        )

    if visual_path is not None and not visual_valid:
        summary.append(
            f"visual_error={visual_info.get('error', '')}"
        )

    (OUT / "audit_summary.txt").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )

    print()
    print("=== RESULT ===")
    print(
        f"Annotations: {sample_count}; "
        f"classes: {len(class_rows)}"
    )
    print(
        f"Splits: {split_counts}; "
        f"unknown: {unknown_split_count}; "
        f"overlaps: {len(overlaps)}"
    )
    print(
        f"Visual: valid={visual_valid}; "
        f"shape={visual_shape}"
    )
    print(
        f"Audio: valid={audio_valid}; "
        f"shape={audio_shape}"
    )
    print(
        f"Labels: shape={label_shape or 'MISSING'}"
    )

    if interval_match:
        matching = sum(
            interval_match.values()
        )

        print(
            f"Label intervals: "
            f"{matching}/{len(interval_match)} match"
        )

    print()
    print("Created:")

    for name in [
        "file_inventory.csv",
        "h5_inventory.csv",
        "ave_manifest.csv",
        "class_manifest.csv",
        "audit_summary.txt",
    ]:
        print(" ", OUT / name)


if __name__ == "__main__":
    main()
