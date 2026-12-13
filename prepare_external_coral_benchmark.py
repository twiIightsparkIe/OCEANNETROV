
from pathlib import Path
from collections import Counter
import hashlib
import shutil
import json
import csv
import math

import cv2
import yaml
import numpy as np


# ============================================================
# OCEAN-NET
# STEP 82.1.5 — EXTERNAL CORAL BENCHMARK PREPARATION
# ============================================================

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "dataset/external_coral_lini"

AUDIT = ROOT / "runs/external_coral_audit_v1"

OUTPUT = ROOT / "dataset/external_coral_lini_detection_v1"

REPORT = ROOT / "runs/external_coral_preparation_v1"

MODEL = ROOT / "runs/coral_model_v2-3/weights/best.pt"

EXPECTED_MODEL_HASH = (
    "962fe01942cf01d657627cf37f48591a93"
    "c9e04b58393344848d1c68becbc330"
)

SPLITS = ["train", "valid", "test"]

CLASSES = [
    "branching",
    "encrusting",
    "foliose",
    "massive",
    "mushroom",
    "submassive",
    "tabulate",
]

CLASS_MAPPING = {
    0: 0,
    1: 6,
    2: 1,
    3: 2,
    4: 3,
    5: 0,
    6: 5,
    7: 4,
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}

COLORS = [
    (70, 220, 70),
    (255, 180, 40),
    (220, 80, 220),
    (40, 180, 255),
    (255, 100, 100),
    (180, 220, 40),
    (80, 80, 255),
]


# ============================================================
# UTILITIES
# ============================================================

def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_csv(path):
    with open(path, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields):
    with open(
        path, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)


def snapshot_source():

    return {
        str(p.relative_to(SOURCE)): sha256_file(p)
        for p in sorted(SOURCE.rglob("*"))
        if p.is_file()
    }


# ============================================================
# POLYGON TO BOUNDING BOX
# ============================================================

def polygon_to_box(line):

    parts = line.split()

    if len(parts) < 7:
        raise ValueError(
            "Polygon needs at least three points"
        )

    cls = int(parts[0])

    if not 0 <= cls < len(CLASSES):
        raise ValueError("Invalid class ID")

    coordinates = list(map(float, parts[1:]))

    if len(coordinates) % 2 != 0:
        raise ValueError(
            "Uneven number of polygon coordinates"
        )

    if not all(
        math.isfinite(v)
        for v in coordinates
    ):
        raise ValueError("Non-finite coordinate")

    points = np.asarray(
        coordinates,
        dtype=np.float64,
    ).reshape(-1, 2)

    tolerance = 0.000001

    if (
        points.min() < -tolerance
        or points.max() > 1 + tolerance
    ):
        raise ValueError(
            "Polygon outside normalized image"
        )

    points = np.clip(points, 0, 1)

    if len(np.unique(points, axis=0)) < 3:
        raise ValueError(
            "Fewer than three distinct points"
        )

    area = cv2.contourArea(
        points.astype(np.float32)
    )

    if area <= 0:
        raise ValueError("Zero-area polygon")

    xmin, ymin = points.min(axis=0)
    xmax, ymax = points.max(axis=0)

    width = xmax - xmin
    height = ymax - ymin

    if width <= 0 or height <= 0:
        raise ValueError("Degenerate bounding box")

    xc = (xmin + xmax) / 2
    yc = (ymin + ymax) / 2

    box = [
        float(xc),
        float(yc),
        float(width),
        float(height),
    ]

    return cls, box, points


# ============================================================
# DUPLICATE POLICY
# ============================================================

def resolve_duplicate_candidates():

    rows = read_csv(
        AUDIT / "internal_external_matches.csv"
    )

    # Treat all flagged pairs as potentially redundant.
    # Retain one deterministic representative per component.
    # No claim that perceptual matches are proven duplicates.

    graph = {}

    for row in rows:

        a = (
            row["split_a"],
            row["image_a"],
        )

        b = (
            row["split_b"],
            row["image_b"],
        )

        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)

    visited = set()
    excluded = {}
    decisions = []

    for start in sorted(graph):

        if start in visited:
            continue

        component = set()
        stack = [start]

        while stack:

            node = stack.pop()

            if node in component:
                continue

            component.add(node)
            stack.extend(graph.get(node, []))

        visited.update(component)

        ordered = sorted(
            component,
            key=lambda x: (x[1], x[0]),
        )

        retained = ordered[0]

        for removed in ordered[1:]:

            excluded[removed] = retained

            decisions.append({
                "excluded_split": removed[0],
                "excluded_image": removed[1],
                "retained_split": retained[0],
                "retained_image": retained[1],
                "reason": (
                    "conservative_perceptual_"
                    "duplicate_screening"
                ),
                "confirmed_duplicate": False,
            })

    return excluded, decisions


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "OCEAN-NET — EXTERNAL CORAL "
        "BENCHMARK PREPARATION"
    )
    print("=" * 70)

    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError(
            "Output already exists. "
            "Existing results will not be overwritten."
        )

    model_hash = sha256_file(MODEL)

    if model_hash != EXPECTED_MODEL_HASH:
        raise RuntimeError(
            "Coral checkpoint hash mismatch"
        )

    print("\nModel integrity: PASS")

    with open(
        SOURCE / "data.yaml",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    if config["names"] != CLASSES:
        raise RuntimeError(
            "External class mapping mismatch"
        )

    print("External class mapping: PASS")

    source_snapshot = snapshot_source()

    audit_rows = read_csv(
        AUDIT / "image_manifest.csv"
    )

    external_audit = {
        (r["split"], r["image"]): r
        for r in audit_rows
        if r["dataset"] == "external"
    }

    cross_matches = read_csv(
        AUDIT / "cross_dataset_matches.csv"
    )

    if cross_matches:
        raise RuntimeError(
            "Unresolved cross-dataset matches"
        )

    excluded, duplicate_decisions = (
        resolve_duplicate_candidates()
    )

    print(
        "Potential duplicate exclusions:",
        len(excluded),
    )

    records = []
    converted_data = []
    errors = []
    observed_images = set()

    source_counts = Counter()
    retained_counts = Counter()

    total_polygons = 0

    print("\n--- CONVERTING POLYGONS ---")

    for split in SPLITS:

        image_dir = SOURCE / split / "images"
        label_dir = SOURCE / split / "labels"

        images = sorted(
            p for p in image_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        for image_path in images:

            key = (split, image_path.name)
            observed_images.add(key)

            label_path = (
                label_dir / f"{image_path.stem}.txt"
            )

            try:

                if key not in external_audit:
                    raise ValueError(
                        "Image absent from previous audit"
                    )

                image_hash = sha256_file(image_path)

                if image_hash != external_audit[key]["sha256"]:
                    raise ValueError(
                        "Image changed since previous audit"
                    )

                if not label_path.exists():
                    raise ValueError(
                        "Missing polygon annotation"
                    )

                image = cv2.imread(str(image_path))

                if image is None:
                    raise ValueError(
                        "Unreadable image"
                    )

                lines = [
                    line.strip()
                    for line in
                    label_path.read_text().splitlines()
                    if line.strip()
                ]

                annotations = []

                for line in lines:

                    cls, box, points = (
                        polygon_to_box(line)
                    )

                    annotations.append(
                        (cls, box, points)
                    )

                if not annotations:
                    raise ValueError(
                        "Empty annotation requires verification"
                    )

                for cls, _, _ in annotations:
                    source_counts[cls] += 1

                total_polygons += len(annotations)

                keep = key not in excluded

                if keep:
                    for cls, _, _ in annotations:
                        retained_counts[cls] += 1

                records.append({
                    "image": image_path.name,
                    "original_split": split,
                    "image_sha256": image_hash,
                    "polygon_label_sha256": sha256_file(
                        label_path
                    ),
                    "polygon_count": len(annotations),
                    "box_count": len(annotations),
                    "retained": keep,
                    "exclusion_reason": (
                        ""
                        if keep
                        else "potential_duplicate"
                    ),
                    "annotation_source": (
                        "LINI Foundation polygons"
                    ),
                })

                if keep:

                    converted_data.append({
                        "image_path": image_path,
                        "split": split,
                        "annotations": annotations,
                        "sha256": image_hash,
                    })

            except (ValueError, OSError) as error:

                errors.append({
                    "split": split,
                    "image": image_path.name,
                    "error": str(error),
                })

    if observed_images != set(external_audit):
        raise RuntimeError(
            "Dataset inventory changed since audit"
        )

    print("Source images:", len(observed_images))
    print("Valid polygons:", total_polygons)
    print("Conversion errors:", len(errors))

    if errors:

        for error in errors:
            print(error)

        raise RuntimeError(
            "Conversion stopped. "
            "No benchmark files created."
        )

    if not converted_data:
        raise RuntimeError(
            "No eligible benchmark images"
        )

    if any(
        retained_counts[i] == 0
        for i in range(len(CLASSES))
    ):
        raise RuntimeError(
            "At least one class has no retained objects"
        )

    filenames = [
        row["image_path"].name
        for row in converted_data
    ]

    if len(filenames) != len(set(filenames)):
        raise RuntimeError(
            "Duplicate destination filenames"
        )

    stems = [
        row["image_path"].stem
        for row in converted_data
    ]

    if len(stems) != len(set(stems)):
        raise RuntimeError(
            "Duplicate destination label filenames"
        )

    # All LINI splits are external to the original
    # OCEAN-NET development dataset.
    # Pool them into one external evaluation collection.

    image_output = OUTPUT / "test/images"
    label_output = OUTPUT / "test/labels"

    image_output.mkdir(parents=True)
    label_output.mkdir(parents=True)

    REPORT.mkdir(parents=True)

    preview_dir = REPORT / "conversion_previews"
    preview_dir.mkdir()

    previewed_classes = set()

    print("\n--- WRITING BENCHMARK ---")

    for row in converted_data:

        source_image = row["image_path"]

        destination = (
            image_output / source_image.name
        )

        shutil.copy2(
            source_image,
            destination,
        )

        if sha256_file(destination) != row["sha256"]:
            raise RuntimeError(
                "Copied image integrity failure"
            )

        box_lines = []

        for cls, box, points in row["annotations"]:

            box_lines.append(
                str(cls) + " " +
                " ".join(
                    f"{v:.10f}"
                    for v in box
                )
            )

        output_label = (
            label_output /
            f"{source_image.stem}.txt"
        )

        output_label.write_text(
            "\n".join(box_lines) + "\n"
        )

        # One automatic preview for each class.

        present = {
            cls
            for cls, _, _ in row["annotations"]
        }

        new_classes = present - previewed_classes

        if new_classes:

            image = cv2.imread(
                str(source_image)
            )

            h, w = image.shape[:2]

            left = image.copy()
            right = image.copy()

            for cls, box, points in row["annotations"]:

                color = COLORS[cls]

                polygon = np.rint(
                    points * [w - 1, h - 1]
                ).astype(np.int32)

                cv2.polylines(
                    left,
                    [polygon],
                    True,
                    color,
                    2,
                )

                xc, yc, bw, bh = box

                x1 = round(
                    (xc - bw / 2) * (w - 1)
                )

                y1 = round(
                    (yc - bh / 2) * (h - 1)
                )

                x2 = round(
                    (xc + bw / 2) * (w - 1)
                )

                y2 = round(
                    (yc + bh / 2) * (h - 1)
                )

                cv2.rectangle(
                    right,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2,
                )

                cv2.putText(
                    right,
                    CLASSES[cls],
                    (x1, max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                )

            comparison = np.hstack(
                [left, right]
            )

            for cls in sorted(new_classes):

                success = cv2.imwrite(
                    str(
                        preview_dir /
                        f"{cls}_{CLASSES[cls]}.jpg"
                    ),
                    comparison,
                )

                if not success:
                    raise RuntimeError(
                        "Preview writing failed"
                    )

                previewed_classes.add(cls)

    # ========================================================
    # DATA CONFIGURATION
    # ========================================================

    output_config = {
        "path": str(OUTPUT),
        "train": "test/images",
        "val": "test/images",
        "test": "test/images",
        "nc": len(CLASSES),
        "names": CLASSES,
        "roboflow": config.get("roboflow", {}),
    }

    with open(
        OUTPUT / "data.yaml",
        "w",
        encoding="utf-8",
    ) as file:

        yaml.safe_dump(
            output_config,
            file,
            sort_keys=False,
        )

    (OUTPUT / "EVALUATION_ONLY.txt").write_text(
        "External evaluation dataset only.\n"
        "Do not train, fine-tune or optimize on this dataset.\n"
        "The YAML train and val paths are compatibility aliases.\n"
        "Original annotations: LINI Foundation, CC BY 4.0.\n"
        "Derived annotations: polygon-enclosing bounding boxes.\n"
    )

    write_csv(
        REPORT / "conversion_manifest.csv",
        records,
        [
            "image",
            "original_split",
            "image_sha256",
            "polygon_label_sha256",
            "polygon_count",
            "box_count",
            "retained",
            "exclusion_reason",
            "annotation_source",
        ],
    )

    write_csv(
        REPORT / "duplicate_decisions.csv",
        duplicate_decisions,
        [
            "excluded_split",
            "excluded_image",
            "retained_split",
            "retained_image",
            "reason",
            "confirmed_duplicate",
        ],
    )

    assert snapshot_source() == source_snapshot

    assert sha256_file(MODEL) == model_hash

    output_images = list(
        image_output.iterdir()
    )

    output_labels = list(
        label_output.glob("*.txt")
    )

    assert len(output_images) == len(converted_data)
    assert len(output_labels) == len(converted_data)

    output_box_count = sum(
        len([
            line for line in
            p.read_text().splitlines()
            if line.strip()
        ])
        for p in output_labels
    )

    assert output_box_count == sum(
        retained_counts.values()
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n--- CLASS DISTRIBUTION ---")

    for cls, name in enumerate(CLASSES):

        print(
            f"{cls} | {name:15s} | "
            f"source={source_counts[cls]:4d} | "
            f"retained={retained_counts[cls]:4d}"
        )

    summary = {
        "system": "OCEAN-NET",
        "source_dataset": config.get("roboflow", {}),
        "source_images": len(observed_images),
        "source_polygons": total_polygons,
        "retained_images": len(converted_data),
        "retained_boxes": output_box_count,
        "potential_duplicate_exclusions": len(excluded),
        "conversion_errors": len(errors),
        "class_distribution": {
            name: retained_counts[i]
            for i, name in enumerate(CLASSES)
        },
        "model_class_mapping": CLASS_MAPPING,
        "source_annotation_format": "YOLO segmentation",
        "output_annotation_format": "YOLO detection",
        "conversion_method": "polygon_enclosing_bbox",
        "source_integrity": "PASS",
        "model_integrity": "PASS",
        "model_sha256": model_hash,
        "source_images_deleted": False,
        "source_labels_modified": False,
        "manual_annotation_performed": False,
        "ai_inference_performed": False,
        "retraining_performed": False,
        "evaluation_performed": False,
        "class_semantics_verified": False,
        "source_independence_confirmed": False,
        "annotation_completeness_verified": False,
        "augmentation_provenance_verified": False,
        "evaluation_only": True,
    }

    with open(
        REPORT / "preparation_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 70)
    print("BENCHMARK PREPARATION SUMMARY")
    print("=" * 70)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(
        "\nDataset:",
        OUTPUT.relative_to(ROOT),
    )

    print(
        "Reports:",
        REPORT.relative_to(ROOT),
    )

    print("\nSource modification: NO")
    print("Model modification: NO")
    print("Manual annotation: NO")

    print("\nPREPARATION COMPLETED")


if __name__ == "__main__":
    main()
