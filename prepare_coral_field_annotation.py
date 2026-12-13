
from pathlib import Path
from collections import Counter
from itertools import combinations
import hashlib
import shutil
import csv
import json

import cv2
import numpy as np
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "dataset" / "rov_field_curated_v1"

SOURCE_MANIFEST = (
    SOURCE / "field_dataset_manifest.csv"
)

MODEL_PATH = (
    ROOT
    / "runs"
    / "coral_model_v2-3"
    / "weights"
    / "best.pt"
)

OUTPUT = (
    ROOT
    / "dataset"
    / "coral_field_annotation_v1"
)

REPORT = (
    ROOT
    / "runs"
    / "coral_field_sampling_v1"
)

ALLOCATION = {
    "3ec8740b": 10,
    "5252f774": 15,
    "7774abc9": 4,
    "dc34f18a": 11
}

EXPECTED_AVAILABLE = {
    "3ec8740b": 31,
    "5252f774": 57,
    "7774abc9": 4,
    "dc34f18a": 38
}

EXPECTED_TOTAL = 40

# Nominal interval from previous frame extraction.
SAMPLING_INTERVAL_SECONDS = 5.0

# Diagnostic only.
# Similar images are not automatically removed.
NEAR_DUPLICATE_THRESHOLD = 5


# ============================================================
# UTILITIES
# ============================================================

def sha256_file(path):

    hasher = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            hasher.update(chunk)

    return hasher.hexdigest()


def read_csv(path):

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def write_csv(path, rows, fieldnames=None):

    if fieldnames is None:

        if not rows:
            raise RuntimeError(
                f"No rows available: {path.name}"
            )

        fieldnames = list(rows[0].keys())

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


def get_sample_index(image_name):

    parts = Path(image_name).stem.split("_")

    if len(parts) < 4:

        raise RuntimeError(
            f"Unexpected filename: {image_name}"
        )

    return int(parts[1])


def get_frame_index(image_name):

    parts = Path(image_name).stem.split("_")

    return int(parts[-1])


def difference_hash(path):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:

        raise RuntimeError(
            f"Unreadable image: {path.name}"
        )

    resized = cv2.resize(
        image,
        (9, 8),
        interpolation=cv2.INTER_AREA
    )

    differences = (
        resized[:, 1:] > resized[:, :-1]
    )

    return differences.flatten()


def hamming_distance(hash_a, hash_b):

    return int(
        np.count_nonzero(hash_a != hash_b)
    )


# ============================================================
# PREFLIGHT
# ============================================================

print("=" * 70)
print("OCEAN-NET — CORAL FIELD ANNOTATION PREPARATION")
print("=" * 70)

if not SOURCE_MANIFEST.exists():

    raise FileNotFoundError(
        SOURCE_MANIFEST
    )

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Coral checkpoint not found: {MODEL_PATH}"
    )

if OUTPUT.exists() or REPORT.exists():

    raise FileExistsError(
        "Output already exists. "
        "Existing data will not be overwritten."
    )

if sum(ALLOCATION.values()) != EXPECTED_TOTAL:

    raise RuntimeError(
        "Sampling allocation mismatch."
    )


# ============================================================
# LOAD AND VERIFY CORAL CLASS MAPPING
# ============================================================

print("\nLOADING CORAL MODEL METADATA")

model_hash_before = sha256_file(MODEL_PATH)

model = YOLO(str(MODEL_PATH))

if model.task != "detect":

    raise RuntimeError(
        f"Expected detection model, found {model.task}"
    )

raw_names = model.names

if isinstance(raw_names, dict):

    class_mapping = {
        int(key): str(value)
        for key, value in raw_names.items()
    }

else:

    class_mapping = {
        index: str(value)
        for index, value in enumerate(raw_names)
    }

class_mapping = dict(
    sorted(class_mapping.items())
)

if len(class_mapping) != 8:

    raise RuntimeError(
        f"Expected 8 coral classes, "
        f"found {len(class_mapping)}"
    )

if list(class_mapping.keys()) != list(range(8)):

    raise RuntimeError(
        "Unexpected coral class IDs."
    )

if len(set(class_mapping.values())) != 8:

    raise RuntimeError(
        "Duplicate coral class names."
    )

for class_id, class_name in class_mapping.items():

    print(f"Class {class_id}: {class_name}")

print("Coral class mapping: PASS")
print(f"Model SHA-256: {model_hash_before}")
print("AI inference performed: NO")

del model


# ============================================================
# LOAD RETAINED FIELD CANDIDATES
# ============================================================

rows = read_csv(SOURCE_MANIFEST)

if len(rows) != 154:

    raise RuntimeError(
        f"Expected 154 source records, "
        f"found {len(rows)}"
    )

retained = [
    row for row in rows
    if row["final_category"] == "retained"
]

if len(retained) != 130:

    raise RuntimeError(
        f"Expected 130 retained candidates, "
        f"found {len(retained)}"
    )

if len({
    row["image_id"]
    for row in retained
}) != 130:

    raise RuntimeError(
        "Duplicate retained image IDs."
    )

survey_groups = {
    row["survey_group"]
    for row in retained
}

if len(survey_groups) != 1:

    raise RuntimeError(
        "Unexpected survey group count."
    )

available_counts = Counter(
    row["video_id"]
    for row in retained
)

if dict(available_counts) != EXPECTED_AVAILABLE:

    raise RuntimeError(
        f"Unexpected video distribution: "
        f"{dict(available_counts)}"
    )

seen_hashes = set()

for row in retained:

    source_path = ROOT / row["curated_path"]

    if not source_path.exists():

        raise FileNotFoundError(source_path)

    actual_hash = sha256_file(source_path)

    if actual_hash != row["image_sha256"]:

        raise RuntimeError(
            f"Source integrity failed: "
            f"{row['image']}"
        )

    if actual_hash in seen_hashes:

        raise RuntimeError(
            f"Duplicate image: {row['image']}"
        )

    seen_hashes.add(actual_hash)

print("\nSOURCE DATASET")
print(f"Retained candidates: {len(retained)}")
print(f"Survey groups: {len(survey_groups)}")
print("Source image integrity: PASS")
print("Byte-identical duplicates: 0")


# ============================================================
# STRATIFIED TEMPORAL SAMPLING
# ============================================================

selected = []
sampling_summary = []

print("\n" + "=" * 70)
print("STRATIFIED TEMPORAL SAMPLING")
print("=" * 70)

for video_id, requested in ALLOCATION.items():

    candidates = sorted(

        [
            row for row in retained
            if row["video_id"] == video_id
        ],

        key=lambda row: get_sample_index(
            row["image"]
        )
    )

    if len(candidates) < requested:

        raise RuntimeError(
            f"Insufficient candidates: {video_id}"
        )

    sample_indices = [
        get_sample_index(row["image"])
        for row in candidates
    ]

    # Spread target positions across the available
    # temporal range, including the endpoints.

    targets = np.linspace(
        sample_indices[0],
        sample_indices[-1],
        requested
    )

    remaining = list(candidates)
    chosen = []

    for target in targets:

        best = min(

            remaining,

            key=lambda row: (

                abs(
                    get_sample_index(row["image"])
                    - target
                ),

                get_sample_index(row["image"])
            )
        )

        chosen.append(best)
        remaining.remove(best)

    chosen.sort(
        key=lambda row: get_sample_index(
            row["image"]
        )
    )

    chosen_indices = [
        get_sample_index(row["image"])
        for row in chosen
    ]

    temporal_gaps = [

        (
            chosen_indices[index + 1]
            - chosen_indices[index]
        ) * SAMPLING_INTERVAL_SECONDS

        for index in range(
            len(chosen_indices) - 1
        )
    ]

    summary = {

        "video_id": video_id,

        "available_candidates": len(candidates),

        "selected_images": len(chosen),

        "sampling_fraction_percent": (
            len(chosen)
            / len(candidates)
            * 100
        ),

        "first_sample_index": (
            chosen_indices[0]
        ),

        "last_sample_index": (
            chosen_indices[-1]
        ),

        "minimum_nominal_gap_seconds": (
            min(temporal_gaps)
            if temporal_gaps else None
        ),

        "maximum_nominal_gap_seconds": (
            max(temporal_gaps)
            if temporal_gaps else None
        ),

        "mean_nominal_gap_seconds": (
            float(np.mean(temporal_gaps))
            if temporal_gaps else None
        )
    }

    sampling_summary.append(summary)

    for row in chosen:

        selected.append(dict(row))

    print(f"\nVideo: {video_id}")
    print(f"Available: {len(candidates)}")
    print(f"Selected: {len(chosen)}")
    print(f"Sample indices: {chosen_indices}")

    if temporal_gaps:

        print(
            f"Minimum nominal gap: "
            f"{min(temporal_gaps):.2f} s"
        )

        print(
            f"Mean nominal gap: "
            f"{np.mean(temporal_gaps):.2f} s"
        )


# ============================================================
# VALIDATE SELECTED DATASET
# ============================================================

if len(selected) != EXPECTED_TOTAL:

    raise RuntimeError(
        "Selected image count mismatch."
    )

if len({
    row["image_id"]
    for row in selected
}) != EXPECTED_TOTAL:

    raise RuntimeError(
        "Duplicate selected image IDs."
    )

if len({
    row["image_sha256"]
    for row in selected
}) != EXPECTED_TOTAL:

    raise RuntimeError(
        "Duplicate selected image hashes."
    )

print("\nSampling count verification: PASS")


# ============================================================
# PERCEPTUAL SIMILARITY AUDIT
# ============================================================

print("\n" + "=" * 70)
print("PERCEPTUAL SIMILARITY AUDIT")
print("=" * 70)

image_hashes = {}

for row in selected:

    path = ROOT / row["curated_path"]

    image_hashes[row["image_id"]] = (
        difference_hash(path)
    )

similar_pairs = []

for row_a, row_b in combinations(selected, 2):

    distance = hamming_distance(

        image_hashes[row_a["image_id"]],

        image_hashes[row_b["image_id"]]
    )

    if distance <= NEAR_DUPLICATE_THRESHOLD:

        similar_pairs.append({

            "image_a": row_a["image"],

            "image_b": row_b["image"],

            "video_a": row_a["video_id"],

            "video_b": row_b["video_id"],

            "same_video": int(
                row_a["video_id"]
                == row_b["video_id"]
            ),

            "dhash_distance": distance,

            "status": "review_candidate"
        })

print(
    f"Image pairs checked: "
    f"{len(selected) * (len(selected) - 1) // 2}"
)

print(
    f"Potential visually similar pairs: "
    f"{len(similar_pairs)}"
)

print("Images automatically removed: 0")


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

IMAGE_OUTPUT = OUTPUT / "images"

IMAGE_OUTPUT.mkdir(
    parents=True
)

REPORT.mkdir(
    parents=True
)

annotation_manifest = []


# ============================================================
# COPY AND VERIFY SELECTED IMAGES
# ============================================================

for index, row in enumerate(selected):

    source_path = ROOT / row["curated_path"]

    destination = IMAGE_OUTPUT / row["image"]

    shutil.copy2(
        source_path,
        destination
    )

    if sha256_file(destination) != row["image_sha256"]:

        raise RuntimeError(
            f"Copy integrity failed: "
            f"{destination.name}"
        )

    sample_index = get_sample_index(
        row["image"]
    )

    annotation_manifest.append({

        "annotation_index": index,

        "image": row["image"],

        "image_id": row["image_id"],

        "video_id": row["video_id"],

        "survey_group": row["survey_group"],

        "sample_index": sample_index,

        "frame_index": get_frame_index(
            row["image"]
        ),

        "nominal_timestamp_seconds": (
            sample_index
            * SAMPLING_INTERVAL_SECONDS
        ),

        "image_path": str(
            destination.relative_to(ROOT)
        ),

        "image_sha256": row["image_sha256"],

        "width": row["width"],

        "height": row["height"],

        "sampling_method": (
            "stratified_temporal_sampling"
        ),

        "annotation_status": "NOT_STARTED",

        "coral_presence_verified": 0,

        "expert_verified": 0,

        "ground_truth_available": 0,

        "previous_model_exposure": "UNVERIFIED",

        "independent_test_confirmed": 0,

        "evaluation_eligible": 0,

        "ai_predictions_inspected": 0,

        "annotation_notes": ""
    })


# ============================================================
# PREPARE CVAT LABEL CONFIGURATION
# ============================================================

COLORS = [

    "#e6194b",
    "#3cb44b",
    "#ffe119",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#42d4f4",
    "#f032e6"
]

cvat_labels = []

for class_id, class_name in class_mapping.items():

    cvat_labels.append({

        "name": class_name,

        "color": COLORS[class_id],

        "type": "rectangle",

        "attributes": []
    })

# Additional annotation-only label.
# This is NOT a ninth YOLO model class.

cvat_labels.append({

    "name": "uncertain_coral",

    "color": "#808080",

    "type": "rectangle",

    "attributes": []
})

write_json(
    OUTPUT / "cvat_labels.json",
    cvat_labels
)

write_json(

    OUTPUT / "coral_class_mapping.json",

    {
        "model_classes": class_mapping,

        "annotation_only_labels": [
            "uncertain_coral"
        ],

        "model_class_count": 8,

        "annotation_label_count": 9,

        "uncertain_label_is_model_class": False,

        "model_path": str(
            MODEL_PATH.relative_to(ROOT)
        ),

        "model_sha256": model_hash_before
    }
)

with open(

    OUTPUT / "classes.txt",

    "w",

    encoding="utf-8"

) as file:

    for class_name in class_mapping.values():

        file.write(class_name + "\n")


# ============================================================
# SAVE MANIFESTS AND AUDIT REPORTS
# ============================================================

write_csv(

    OUTPUT / "annotation_manifest.csv",

    annotation_manifest
)

write_csv(

    REPORT / "sampling_summary.csv",

    sampling_summary
)

write_csv(

    REPORT / "potential_similar_pairs.csv",

    similar_pairs,

    fieldnames=[

        "image_a",

        "image_b",

        "video_a",

        "video_b",

        "same_video",

        "dhash_distance",

        "status"
    ]
)

selected_ids = {
    row["image_id"]
    for row in selected
}

unselected = [

    row for row in retained

    if row["image_id"] not in selected_ids
]

if len(unselected) != 90:

    raise RuntimeError(
        "Unselected image count mismatch."
    )

write_csv(

    REPORT / "unselected_candidates.csv",

    unselected
)


# ============================================================
# FINAL INTEGRITY VERIFICATION
# ============================================================

copied_files = [

    path for path in IMAGE_OUTPUT.iterdir()

    if path.is_file()
]

if len(copied_files) != EXPECTED_TOTAL:

    raise RuntimeError(
        "Final image count mismatch."
    )

for row in annotation_manifest:

    path = ROOT / row["image_path"]

    if sha256_file(path) != row["image_sha256"]:

        raise RuntimeError(
            f"Final integrity failed: {row['image']}"
        )

model_hash_after = sha256_file(MODEL_PATH)

if model_hash_before != model_hash_after:

    raise RuntimeError(
        "Model checkpoint changed."
    )


# ============================================================
# RESEARCH PROTOCOL
# ============================================================

protocol = {

    "project": "OCEAN-NET",

    "dataset_version": "CORAL_FIELD_V1",

    "status": "ANNOTATION_PENDING",

    "sampling_method": (
        "stratified_temporal_sampling"
    ),

    "sampling_description": (
        "Deterministic selection of retained frames "
        "nearest evenly spaced temporal targets "
        "within each video."
    ),

    "source_images": 154,

    "retained_candidates": 130,

    "selected_images": 40,

    "unselected_retained_images": 90,

    "video_allocation": ALLOCATION,

    "survey_groups": 1,

    "nominal_sampling_interval_seconds": (
        SAMPLING_INTERVAL_SECONDS
    ),

    "timestamps_are_nominal_estimates": True,

    "model_classes": class_mapping,

    "model_sha256": model_hash_before,

    "annotation_type": "bounding_box",

    "annotation_only_labels": [
        "uncertain_coral"
    ],

    "near_duplicate_method": "64_bit_dhash",

    "near_duplicate_threshold": (
        NEAR_DUPLICATE_THRESHOLD
    ),

    "potential_similar_pairs": len(
        similar_pairs
    ),

    "automatic_duplicate_removal": False,

    "original_images_deleted": False,

    "original_resolution_preserved": True,

    "model_weights_modified": False,

    "ai_inference_performed": False,

    "ground_truth_available": False,

    "expert_verification_completed": False,

    "independent_test_confirmed": False,

    "evaluation_eligible": False,

    "limitations": [

        "All frames belong to one survey group.",

        "Temporal sampling does not guarantee "
        "statistical independence.",

        "Perceptual similarity is diagnostic only.",

        "Sampling is conditional on preliminary "
        "image quality screening.",

        "Class mapping was read from the checkpoint "
        "but biological labels require verification.",

        "Uncertain coral boxes are annotation-only "
        "and require an explicit ignore-region "
        "evaluation policy.",

        "No model predictions may be inspected "
        "before ground truth annotation is finalized."

    ]
}

write_json(

    REPORT / "sampling_protocol.json",

    protocol
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CORAL FIELD ANNOTATION PREPARATION SUMMARY")
print("=" * 70)

print("Source images: 154")
print("Retained candidates: 130")
print(f"Selected images: {len(selected)}")
print(f"Unselected retained images: {len(unselected)}")
print("Source videos: 4")
print("Survey groups: 1")

print("\nCLASS CONFIGURATION")

for class_id, class_name in class_mapping.items():

    print(f"{class_id}: {class_name}")

print("Annotation-only label: uncertain_coral")
print("Model classes: 8")
print("CVAT annotation labels: 9")

print("\nSIMILARITY AUDIT")

print("Byte-identical duplicates: 0")

print(
    f"Potential similar pairs: "
    f"{len(similar_pairs)}"
)

print("\nINTEGRITY")

print("Source image integrity: PASS")
print("Copied image integrity: PASS")
print("Model checkpoint integrity: PASS")
print("Original images deleted: NO")
print("Model weights modified: NO")
print("AI inference performed: NO")

print("\nRESEARCH STATUS")

print("Ground truth available: NO")
print("Expert verification: PENDING")
print("Independent test confirmed: NO")
print("Annotation status: PENDING")

print(f"\nDataset directory: {OUTPUT}")
print(f"Report directory: {REPORT}")

print("\nCORAL FIELD ANNOTATION PREPARATION FINISHED")
