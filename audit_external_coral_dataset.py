
from pathlib import Path
from collections import Counter
from itertools import combinations
import hashlib
import json
import csv
import math

import cv2
import yaml
import numpy as np


# ============================================================
# OCEAN-NET
# STEP 82.1.3 — EXTERNAL CORAL DATASET AUDIT
# ============================================================

ROOT = Path(__file__).resolve().parent

ORIGINAL = ROOT / "dataset/coral"
EXTERNAL = ROOT / "dataset/external_coral_lini"

OUTPUT = ROOT / "runs/external_coral_audit_v1"

MODEL = ROOT / "runs/coral_model_v2-3/weights/best.pt"

EXPECTED_MODEL_HASH = (
    "962fe01942cf01d657627cf37f48591a93"
    "c9e04b58393344848d1c68becbc330"
)

SPLITS = ["train", "valid", "test"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

DHASH_THRESHOLD = 5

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

EXTERNAL_CLASSES = [
    "branching",
    "encrusting",
    "foliose",
    "massive",
    "mushroom",
    "submassive",
    "tabulate",
]


# ============================================================
# UTILITIES
# ============================================================

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_yaml(path):
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_names(config):
    names = config["names"]

    if isinstance(names, dict):
        return [
            names[k]
            for k in sorted(names, key=int)
        ]

    return names


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)


def dhash(image):
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    resized = cv2.resize(
        gray,
        (9, 8),
        interpolation=cv2.INTER_AREA,
    )

    difference = resized[:, 1:] > resized[:, :-1]

    result = 0

    for bit in difference.flatten():
        result = (result << 1) | int(bit)

    return result


def hash_distance(a, b):
    return (a ^ b).bit_count()


def source_name(filename):
    # Roboflow export filenames often contain .rf.HASH.
    return Path(filename).stem.split(".rf.")[0]


# ============================================================
# DATASET SCANNING
# ============================================================

def scan_dataset(root, dataset_name, class_count):

    records = []
    issues = []
    class_counts = Counter()

    for split in SPLITS:

        image_dir = root / split / "images"
        label_dir = root / split / "labels"

        if not image_dir.exists():
            raise FileNotFoundError(image_dir)

        if not label_dir.exists():
            raise FileNotFoundError(label_dir)

        images = sorted(
            p for p in image_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(
            f"{dataset_name:10s} | "
            f"{split:5s} | {len(images)} images"
        )

        image_stems = {p.stem for p in images}

        for label in label_dir.glob("*.txt"):
            if label.stem not in image_stems:
                issues.append({
                    "dataset": dataset_name,
                    "split": split,
                    "image": label.name,
                    "issue": "orphan_label",
                })

        for image_path in images:

            image = cv2.imread(str(image_path))

            if image is None:
                issues.append({
                    "dataset": dataset_name,
                    "split": split,
                    "image": image_path.name,
                    "issue": "unreadable_image",
                })
                continue

            height, width = image.shape[:2]

            label_path = (
                label_dir / f"{image_path.stem}.txt"
            )

            object_count = 0
            label_valid = True

            if not label_path.exists():

                label_valid = False

                issues.append({
                    "dataset": dataset_name,
                    "split": split,
                    "image": image_path.name,
                    "issue": "missing_label_file",
                })

            else:

                lines = (
                    label_path.read_text()
                    .strip()
                    .splitlines()
                )

                for line_number, line in enumerate(
                    lines, start=1
                ):

                    if not line.strip():
                        continue

                    try:
                        parts = line.split()

                        if len(parts) != 5:
                            raise ValueError(
                                "Expected YOLO detection box"
                            )

                        cls = int(parts[0])

                        x, y, w, h = map(
                            float,
                            parts[1:],
                        )

                        if not 0 <= cls < class_count:
                            raise ValueError(
                                "Invalid class ID"
                            )

                        if not all(
                            math.isfinite(v)
                            for v in (x, y, w, h)
                        ):
                            raise ValueError(
                                "Non-finite coordinate"
                            )

                        if not (
                            0 <= x <= 1
                            and 0 <= y <= 1
                            and 0 < w <= 1
                            and 0 < h <= 1
                        ):
                            raise ValueError(
                                "Invalid normalized box"
                            )

                        tolerance = 0.001

                        if (
                            x - w / 2 < -tolerance
                            or y - h / 2 < -tolerance
                            or x + w / 2 > 1 + tolerance
                            or y + h / 2 > 1 + tolerance
                        ):
                            raise ValueError(
                                "Box outside image"
                            )

                        class_counts[cls] += 1
                        object_count += 1

                    except ValueError as error:

                        label_valid = False

                        issues.append({
                            "dataset": dataset_name,
                            "split": split,
                            "image": image_path.name,
                            "issue": (
                                f"line {line_number}: {error}"
                            ),
                        })

            records.append({
                "dataset": dataset_name,
                "split": split,
                "image": image_path.name,
                "path": str(image_path.relative_to(ROOT)),
                "source_name": source_name(image_path.name),
                "width": width,
                "height": height,
                "objects": object_count,
                "label_valid": label_valid,
                "sha256": sha256_file(image_path),
                "pixel_sha256": hashlib.sha256(
                    np.asarray(
                        image.shape,
                        dtype=np.int64,
                    ).tobytes()
                    + image.tobytes()
                ).hexdigest(),
                "dhash": dhash(image),
                "dhash_flipped": dhash(
                    cv2.flip(image, 1)
                ),
            })

    return records, issues, class_counts


# ============================================================
# DUPLICATE AUDIT
# ============================================================

def compare_images(a, b):

    exact_file = a["sha256"] == b["sha256"]

    exact_pixels = (
        a["pixel_sha256"] == b["pixel_sha256"]
    )

    same_source_name = (
        a["source_name"].lower()
        == b["source_name"].lower()
    )

    distance = min(
        hash_distance(
            a["dhash"],
            b["dhash"],
        ),
        hash_distance(
            a["dhash"],
            b["dhash_flipped"],
        ),
    )

    if (
        exact_file
        or exact_pixels
        or same_source_name
        or distance <= DHASH_THRESHOLD
    ):

        return {
            "dataset_a": a["dataset"],
            "split_a": a["split"],
            "image_a": a["image"],
            "dataset_b": b["dataset"],
            "split_b": b["split"],
            "image_b": b["image"],
            "exact_file": exact_file,
            "exact_pixels": exact_pixels,
            "same_source_name": same_source_name,
            "dhash_distance": distance,
            "review_status": "PENDING",
        }

    return None


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("OCEAN-NET — EXTERNAL CORAL DATASET AUDIT")
    print("=" * 70)

    original_config = load_yaml(
        ORIGINAL / "data.yaml"
    )

    external_config = load_yaml(
        EXTERNAL / "data.yaml"
    )

    assert get_names(
        original_config
    ) == ORIGINAL_CLASSES

    assert get_names(
        external_config
    ) == EXTERNAL_CLASSES

    print("\nClass mapping: PASS")

    model_hash_before = sha256_file(MODEL)

    if model_hash_before != EXPECTED_MODEL_HASH:
        raise RuntimeError(
            "Coral checkpoint hash mismatch."
        )

    print("Coral checkpoint integrity: PASS")

    print("\n--- DATASET INVENTORY ---")

    original, original_issues, original_counts = (
        scan_dataset(
            ORIGINAL,
            "original",
            8,
        )
    )

    external, external_issues, external_counts = (
        scan_dataset(
            EXTERNAL,
            "external",
            7,
        )
    )

    issues = original_issues + external_issues

    print("\n--- CROSS-DATASET LEAKAGE AUDIT ---")

    cross_matches = []

    for a in original:
        for b in external:

            match = compare_images(a, b)

            if match:
                cross_matches.append(match)

    print(
        "Image pairs checked:",
        len(original) * len(external),
    )

    print(
        "Potential cross-dataset matches:",
        len(cross_matches),
    )

    print("\n--- INTERNAL EXTERNAL-DATASET AUDIT ---")

    internal_matches = []

    for a, b in combinations(external, 2):

        match = compare_images(a, b)

        if match:
            internal_matches.append(match)

    print(
        "Internal image pairs checked:",
        len(external) * (len(external) - 1) // 2,
    )

    print(
        "Potential internal duplicate pairs:",
        len(internal_matches),
    )

    print("\n--- EXTERNAL CLASS DISTRIBUTION ---")

    for class_id, name in enumerate(EXTERNAL_CLASSES):

        print(
            f"{class_id} | "
            f"{name:15s} | "
            f"{external_counts[class_id]} objects"
        )

    model_hash_after = sha256_file(MODEL)

    assert model_hash_before == model_hash_after

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    manifest_fields = [
        "dataset",
        "split",
        "image",
        "path",
        "source_name",
        "width",
        "height",
        "objects",
        "label_valid",
        "sha256",
        "pixel_sha256",
        "dhash",
        "dhash_flipped",
    ]

    duplicate_fields = [
        "dataset_a",
        "split_a",
        "image_a",
        "dataset_b",
        "split_b",
        "image_b",
        "exact_file",
        "exact_pixels",
        "same_source_name",
        "dhash_distance",
        "review_status",
    ]

    write_csv(
        OUTPUT / "image_manifest.csv",
        original + external,
        manifest_fields,
    )

    write_csv(
        OUTPUT / "cross_dataset_matches.csv",
        cross_matches,
        duplicate_fields,
    )

    write_csv(
        OUTPUT / "internal_external_matches.csv",
        internal_matches,
        duplicate_fields,
    )

    write_csv(
        OUTPUT / "annotation_issues.csv",
        issues,
        ["dataset", "split", "image", "issue"],
    )

    summary = {
        "system": "OCEAN-NET",
        "original_dataset": original_config.get(
            "roboflow", {}
        ),
        "external_dataset": external_config.get(
            "roboflow", {}
        ),
        "original_images": len(original),
        "external_images": len(external),
        "external_split_counts": dict(
            Counter(
                row["split"] for row in external
            )
        ),
        "original_objects": sum(
            original_counts.values()
        ),
        "external_objects": sum(
            external_counts.values()
        ),
        "external_class_distribution": {
            name: external_counts[i]
            for i, name in enumerate(EXTERNAL_CLASSES)
        },
        "cross_dataset_pairs_checked": (
            len(original) * len(external)
        ),
        "cross_dataset_exact_file_pairs": sum(
            row["exact_file"]
            for row in cross_matches
        ),
        "cross_dataset_exact_pixel_pairs": sum(
            row["exact_pixels"]
            for row in cross_matches
        ),
        "cross_dataset_potential_matches": len(
            cross_matches
        ),
        "internal_external_potential_matches": len(
            internal_matches
        ),
        "annotation_issues": len(issues),
        "dhash_threshold": DHASH_THRESHOLD,
        "class_mapping": CLASS_MAPPING,
        "class_semantics_verified": False,
        "source_independence_confirmed": False,
        "augmentation_provenance_verified": False,
        "model_sha256": model_hash_after,
        "model_integrity": "PASS",
        "ai_inference_performed": False,
        "retraining_performed": False,
        "images_deleted": False,
        "evaluation_performed": False,
        "manual_annotation_required_for_audit": False,
    }

    with open(
        OUTPUT / "audit_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 70)
    print("AUDIT SUMMARY")
    print("=" * 70)

    for key, value in summary.items():

        if key not in {
            "original_dataset",
            "external_dataset",
            "class_mapping",
            "external_class_distribution",
        }:

            print(f"{key}: {value}")

    print("\nModel modification: NO")
    print("AI inference: NO")
    print("Image deletion: NO")
    print("Manual annotation: NO")

    print(
        "\nReports saved to:",
        OUTPUT.relative_to(ROOT),
    )

    print("\nAUDIT COMPLETED")


if __name__ == "__main__":
    main()
