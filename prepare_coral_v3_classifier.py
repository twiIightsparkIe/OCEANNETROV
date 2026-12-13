
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import csv
import math
import re

import cv2
import yaml
import numpy as np


# ============================================================
# OCEAN-NET — CORAL V3 CLASSIFIER DATASET
# STEP 82.2.2
# ============================================================

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "dataset/coral"
OUTPUT = ROOT / "dataset/coral_classifier_v3"
REPORT = ROOT / "runs/coral_classifier_preparation_v3"

MODEL = ROOT / "runs/coral_model_v2-3/weights/best.pt"

EXPECTED_HASH = (
    "962fe01942cf01d657627cf37f48591a93"
    "c9e04b58393344848d1c68becbc330"
)

SPLITS = ["train", "valid", "test"]

ORIGINAL_CLASSES = [
    "Acropora Branching",
    "Acropora Tabulate",
    "Encrusting",
    "Foliose",
    "Massive",
    "Non-acropora branching",
    "Submassive",
    "mushroom",
]

CLASSES = [
    "branching",
    "encrusting",
    "foliose",
    "massive",
    "mushroom",
    "submassive",
    "tabulate",
]

MAPPING = {
    0: 0,
    1: 6,
    2: 1,
    3: 2,
    4: 3,
    5: 0,
    6: 5,
    7: 4,
}

EXCLUDED_VALIDATION = {
    "PB280008_JPG.rf.b3ff8f65d73e8ac5c191f601b46d409a.jpg"
}

CONTEXT_PADDING = 0.10
MIN_CROP_SIZE = 16

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png"
}


# ============================================================
# UTILITIES
# ============================================================

def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def snapshot_source():
    return {
        str(p.relative_to(SOURCE)): sha256_file(p)
        for p in sorted(SOURCE.rglob("*"))
        if p.is_file()
    }


def write_csv(path, rows, fields=None):

    if fields is None:
        fields = list(rows[0].keys()) if rows else []

    with open(
        path, "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8",
    )


def source_identifier(filename):

    name = filename.split(".rf.")[0]

    match = re.match(
        r"^([A-Za-z]+\d+)",
        name,
    )

    return (
        match.group(1).upper()
        if match else name.upper()
    )


def dhash(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    small = cv2.resize(gray, (9, 8))

    bits = (
        small[:, 1:] > small[:, :-1]
    ).flatten()

    value = 0

    for bit in bits:
        value = (value << 1) | int(bit)

    return value


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("OCEAN-NET — CORAL V3 CLASSIFIER PREPARATION")
    print("=" * 70)

    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError(
            "Output already exists. "
            "Existing data will not be overwritten."
        )

    model_hash = sha256_file(MODEL)

    if model_hash != EXPECTED_HASH:
        raise RuntimeError(
            "YOLO checkpoint integrity failure"
        )

    print("YOLO checkpoint integrity: PASS")

    config = yaml.safe_load(
        (SOURCE / "data.yaml").read_text()
    )

    if config["names"] != ORIGINAL_CLASSES:
        raise RuntimeError(
            "Original class mapping mismatch"
        )

    print("Original class mapping: PASS")

    source_snapshot = snapshot_source()

    records = []
    source_counts = Counter()
    object_counts = Counter()

    # ========================================================
    # INVENTORY AND ANNOTATION VALIDATION
    # ========================================================

    print("\n--- SOURCE INVENTORY ---")

    for split in SPLITS:

        image_dir = SOURCE / split / "images"
        label_dir = SOURCE / split / "labels"

        images = sorted(
            p for p in image_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )

        source_counts[split] = len(images)

        for path in images:

            image = cv2.imread(str(path))

            if image is None:
                raise RuntimeError(
                    f"Unreadable image: {path}"
                )

            label_path = (
                label_dir / f"{path.stem}.txt"
            )

            if not label_path.exists():
                raise FileNotFoundError(label_path)

            height, width = image.shape[:2]

            annotations = []

            for line_number, line in enumerate(
                label_path.read_text().splitlines(),
                start=1,
            ):

                if not line.strip():
                    continue

                parts = line.split()

                if len(parts) != 5:
                    raise RuntimeError(
                        f"Invalid YOLO box: {label_path}"
                    )

                cls = int(parts[0])

                if cls not in MAPPING:
                    raise RuntimeError(
                        f"Invalid class: {cls}"
                    )

                values = list(
                    map(float, parts[1:])
                )

                if not all(
                    math.isfinite(v)
                    for v in values
                ):
                    raise RuntimeError(
                        f"Non-finite box: {label_path}"
                    )

                xc, yc, bw, bh = values

                if (
                    not 0 <= xc <= 1
                    or not 0 <= yc <= 1
                    or not 0 < bw <= 1
                    or not 0 < bh <= 1
                ):
                    raise RuntimeError(
                        f"Invalid box geometry: {label_path}"
                    )

                annotations.append({
                    "line_number": line_number,
                    "class": cls,
                    "values": values,
                })

                object_counts[split] += 1

            records.append({
                "split": split,
                "path": path,
                "source_id": source_identifier(
                    path.name
                ),
                "image_sha256": sha256_file(path),
                "pixel_hash": hashlib.sha256(
                    str(image.shape).encode()
                    + image.tobytes()
                ).hexdigest(),
                "dhash": dhash(image),
                "width": width,
                "height": height,
                "annotations": annotations,
            })

        print(
            f"{split:5s} | "
            f"Images={source_counts[split]} | "
            f"Objects={object_counts[split]}"
        )

    if dict(source_counts) != {
        "train": 165,
        "valid": 55,
        "test": 55,
    }:
        raise RuntimeError(
            "Unexpected source image counts"
        )

    if dict(object_counts) != {
        "train": 2365,
        "valid": 791,
        "test": 798,
    }:
        raise RuntimeError(
            "Unexpected source annotation counts"
        )

    # ========================================================
    # CONSERVATIVE LEAKAGE EXCLUSION
    # ========================================================

    print("\n--- LEAKAGE SCREENING ---")

    source_groups = defaultdict(list)

    for record in records:
        source_groups[
            record["source_id"]
        ].append(record)

    excluded = {}
    source_id_matches = []

    priority = {
        "train": 0,
        "valid": 1,
        "test": 2,
    }

    for record in records:

        if (
            record["split"] == "valid"
            and record["path"].name
            in EXCLUDED_VALIDATION
        ):

            excluded[record["path"]] = (
                "previously_detected_near_duplicate"
            )

    # Screen repeated source filename identifiers.
    # Keep the highest-priority split, never move images.

    for source_id, group in source_groups.items():

        splits = {
            row["split"] for row in group
        }

        if len(splits) <= 1:
            continue

        preferred = min(
            splits,
            key=lambda s: priority[s],
        )

        for row in group:

            if row["split"] != preferred:

                excluded[row["path"]] = (
                    "cross_split_source_identifier"
                )

                source_id_matches.append({
                    "source_id": source_id,
                    "image": row["path"].name,
                    "excluded_split": row["split"],
                    "retained_split": preferred,
                })

    retained = [
        row for row in records
        if row["path"] not in excluded
    ]

    remaining_matches = []

    for i, a in enumerate(retained):

        for b in retained[i + 1:]:

            if a["split"] == b["split"]:
                continue

            exact = (
                a["image_sha256"] == b["image_sha256"]
                or a["pixel_hash"] == b["pixel_hash"]
            )

            distance = (
                a["dhash"] ^ b["dhash"]
            ).bit_count()

            if exact or distance <= 5:

                remaining_matches.append({
                    "image_a": a["path"].name,
                    "split_a": a["split"],
                    "image_b": b["path"].name,
                    "split_b": b["split"],
                    "distance": distance,
                })

    if remaining_matches:

        for match in remaining_matches:
            print(match)

        raise RuntimeError(
            "Unresolved cross-split image matches"
        )

    print(
        "Excluded source images:",
        len(excluded),
    )

    print(
        "Remaining cross-split hash matches: 0"
    )

    print(
        "Source-session independence: UNVERIFIED"
    )

    # ========================================================
    # CREATE OUTPUT DIRECTORIES
    # ========================================================

    OUTPUT.mkdir(parents=True)
    REPORT.mkdir(parents=True)

    for split in SPLITS:

        for name in CLASSES:

            (OUTPUT / split / name).mkdir(
                parents=True
            )

    manifest = []
    rejected_crops = []
    excluded_images = []

    crop_counts = defaultdict(Counter)
    retained_image_counts = Counter()

    # ========================================================
    # AUTOMATIC CORAL CROPPING
    # ========================================================

    print("\n--- GENERATING CORAL CROPS ---")

    for record in records:

        path = record["path"]
        split = record["split"]

        if path in excluded:

            excluded_images.append({
                "image": path.name,
                "split": split,
                "objects": len(
                    record["annotations"]
                ),
                "reason": excluded[path],
            })

            continue

        image = cv2.imread(str(path))

        height, width = image.shape[:2]

        retained_image_counts[split] += 1

        for annotation in record["annotations"]:

            original_cls = annotation["class"]
            mapped_cls = MAPPING[original_cls]

            class_name = CLASSES[mapped_cls]

            xc, yc, bw, bh = (
                annotation["values"]
            )

            box_width = bw * width
            box_height = bh * height

            # Reject extremely small original boxes.
            # Do not let context padding hide them.

            if (
                box_width < MIN_CROP_SIZE
                or box_height < MIN_CROP_SIZE
            ):

                rejected_crops.append({
                    "image": path.name,
                    "split": split,
                    "class": class_name,
                    "annotation_line": (
                        annotation["line_number"]
                    ),
                    "reason": "small_original_box",
                })

                continue

            padding_x = (
                box_width * CONTEXT_PADDING
            )

            padding_y = (
                box_height * CONTEXT_PADDING
            )

            x1 = max(
                0,
                math.floor(
                    (xc - bw / 2) * width
                    - padding_x
                ),
            )

            y1 = max(
                0,
                math.floor(
                    (yc - bh / 2) * height
                    - padding_y
                ),
            )

            x2 = min(
                width,
                math.ceil(
                    (xc + bw / 2) * width
                    + padding_x
                ),
            )

            y2 = min(
                height,
                math.ceil(
                    (yc + bh / 2) * height
                    + padding_y
                ),
            )

            crop = image[y1:y2, x1:x2]

            if (
                crop.size == 0
                or crop.shape[0] < MIN_CROP_SIZE
                or crop.shape[1] < MIN_CROP_SIZE
            ):

                rejected_crops.append({
                    "image": path.name,
                    "split": split,
                    "class": class_name,
                    "annotation_line": (
                        annotation["line_number"]
                    ),
                    "reason": "small_or_empty_crop",
                })

                continue

            crop_name = (
                f"{path.stem}"
                f"_obj{annotation['line_number']:04d}"
                ".png"
            )

            destination = (
                OUTPUT
                / split
                / class_name
                / crop_name
            )

            if destination.exists():
                raise RuntimeError(
                    f"Crop filename collision: {destination}"
                )

            if not cv2.imwrite(
                str(destination), crop
            ):
                raise RuntimeError(
                    f"Cannot save: {destination}"
                )

            crop_counts[split][class_name] += 1

            manifest.append({
                "split": split,
                "source_image": path.name,
                "source_identifier": (
                    record["source_id"]
                ),
                "source_image_sha256": (
                    record["image_sha256"]
                ),
                "annotation_line": (
                    annotation["line_number"]
                ),
                "original_class_id": original_cls,
                "original_class": (
                    ORIGINAL_CLASSES[original_cls]
                ),
                "mapped_class_id": mapped_cls,
                "mapped_class": class_name,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "crop_width": crop.shape[1],
                "crop_height": crop.shape[0],
                "crop_path": str(
                    destination.relative_to(ROOT)
                ),
                "crop_sha256": sha256_file(
                    destination
                ),
            })

    # ========================================================
    # CLASS DISTRIBUTION
    # ========================================================

    distribution = []

    for split in SPLITS:

        print(f"\n--- {split.upper()} ---")

        total = sum(
            crop_counts[split].values()
        )

        print(
            "Retained source images:",
            retained_image_counts[split],
        )

        print("Total coral crops:", total)

        for name in CLASSES:

            count = crop_counts[split][name]

            share = (
                count / total * 100
                if total else 0
            )

            print(
                f"{name:15s} | "
                f"Crops={count:4d} | "
                f"Share={share:6.2f}%"
            )

            distribution.append({
                "split": split,
                "class": name,
                "crops": count,
                "share_percent": share,
            })

    # ========================================================
    # CLASSIFIER TRAINING WEIGHTS
    # ========================================================

    train_total = sum(
        crop_counts["train"].values()
    )

    weights = {}

    for name in CLASSES:

        count = crop_counts["train"][name]

        if count == 0:
            raise RuntimeError(
                f"Missing training class: {name}"
            )

        weights[name] = (
            train_total
            / (len(CLASSES) * count)
        )

    print("\n--- CLASS BALANCING WEIGHTS ---")

    for name, weight in weights.items():

        print(
            f"{name:15s} | "
            f"Weight={weight:.6f}"
        )

    # ========================================================
    # CROP LEAKAGE AUDIT
    # ========================================================

    print("\n--- CROP INTEGRITY AUDIT ---")

    hash_splits = defaultdict(set)
    identifier_splits = defaultdict(set)

    for row in manifest:

        hash_splits[
            row["crop_sha256"]
        ].add(row["split"])

        identifier_splits[
            row["source_identifier"]
        ].add(row["split"])

    cross_split_crop_hashes = [
        h for h, splits in hash_splits.items()
        if len(splits) > 1
    ]

    cross_split_source_ids = [
        source_id
        for source_id, splits
        in identifier_splits.items()
        if len(splits) > 1
    ]

    print(
        "Cross-split identical crop hashes:",
        len(cross_split_crop_hashes),
    )

    print(
        "Cross-split source identifiers:",
        len(cross_split_source_ids),
    )

    # ========================================================
    # FINAL INTEGRITY VERIFICATION
    # ========================================================

    excluded_objects = sum(
        row["objects"]
        for row in excluded_images
    )

    accounted_objects = (
        len(manifest)
        + len(rejected_crops)
        + excluded_objects
    )

    if accounted_objects != 3954:
        raise RuntimeError(
            "Source annotation accounting mismatch"
        )

    if snapshot_source() != source_snapshot:
        raise RuntimeError(
            "Original dataset was modified"
        )

    if sha256_file(MODEL) != model_hash:
        raise RuntimeError(
            "Original model was modified"
        )

    ready = (
        len(cross_split_crop_hashes) == 0
        and len(cross_split_source_ids) == 0
        and all(
            crop_counts["valid"][name] > 0
            for name in CLASSES
        )
    )

    summary = {
        "system": "OCEAN-NET",
        "dataset": "coral_classifier_v3",
        "source_images": len(records),
        "source_objects": 3954,
        "excluded_source_images": len(excluded),
        "excluded_source_objects": excluded_objects,
        "rejected_small_crops": len(rejected_crops),
        "total_generated_crops": len(manifest),
        "retained_source_images": dict(
            retained_image_counts
        ),
        "crop_counts": {
            split: dict(crop_counts[split])
            for split in SPLITS
        },
        "classes": CLASSES,
        "class_mapping": MAPPING,
        "class_weights": weights,
        "context_padding_per_side": CONTEXT_PADDING,
        "minimum_crop_size": MIN_CROP_SIZE,
        "cross_split_crop_hashes": len(
            cross_split_crop_hashes
        ),
        "cross_split_source_identifiers": len(
            cross_split_source_ids
        ),
        "source_session_independence_verified": False,
        "historical_test_is_independent": False,
        "external_lini_used_for_training": False,
        "manual_annotation": False,
        "ai_inference": False,
        "retraining": False,
        "source_integrity": "PASS",
        "model_integrity": "PASS",
        "model_sha256": model_hash,
        "ready_for_training": ready,
    }

    write_csv(
        REPORT / "crop_manifest.csv",
        manifest,
    )

    write_csv(
        REPORT / "class_distribution.csv",
        distribution,
    )

    write_csv(
        REPORT / "excluded_images.csv",
        excluded_images,
        ["image", "split", "objects", "reason"],
    )

    write_csv(
        REPORT / "rejected_crops.csv",
        rejected_crops,
        [
            "image",
            "split",
            "class",
            "annotation_line",
            "reason",
        ],
    )

    write_csv(
        REPORT / "source_identifier_matches.csv",
        source_id_matches,
        [
            "source_id",
            "image",
            "excluded_split",
            "retained_split",
        ],
    )

    write_json(
        REPORT / "crop_leakage_audit.json",
        {
            "cross_split_crop_hashes": (
                cross_split_crop_hashes
            ),
            "cross_split_source_identifiers": (
                cross_split_source_ids
            ),
        },
    )

    write_json(
        REPORT / "preparation_summary.json",
        summary,
    )

    write_json(
        OUTPUT / "class_mapping.json",
        {
            "classes": CLASSES,
            "mapping": MAPPING,
            "class_weights": weights,
        },
    )

    print("\n" + "=" * 70)
    print("CLASSIFIER DATASET SUMMARY")
    print("=" * 70)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nOriginal dataset modification: NO")
    print("Original model modification: NO")
    print("Manual annotation: NO")
    print("AI inference: NO")

    print(
        "\nDataset:",
        OUTPUT.relative_to(ROOT),
    )

    print(
        "Reports:",
        REPORT.relative_to(ROOT),
    )

    if not ready:
        raise RuntimeError(
            "Dataset generated but not ready "
            "for classifier training. Review reports."
        )

    print("\nPREPARATION COMPLETED")


if __name__ == "__main__":
    main()
