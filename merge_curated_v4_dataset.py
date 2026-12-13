
from pathlib import Path
import shutil
import hashlib
import json
import re

import cv2
import numpy as np
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

BASE = ROOT / "dataset/seagrass_masks_v4"

EXPANSION = ROOT / "dataset/seagrass_masks_v4_expansion"

EMPTY_REVIEW = (
    ROOT / "runs/v4_expansion_review"
    / "final_review_decisions_v4.csv"
)

POSITIVE_REVIEW = (
    ROOT / "runs/v4_positive_review"
    / "final_positive_review_decisions_v4.csv"
)

PROTECTED = (
    ROOT / "dataset/seagrass_annotation_v4_expansion"
    / "protected_sessions.csv"
)

OUTPUT = ROOT / "dataset/seagrass_curated_v4"

EXPECTED_BASE = 42
EXPECTED_EXPANSION = 38
EXPECTED_RETAINED = 25
EXPECTED_EXCLUDED = 13
EXPECTED_TOTAL = 67
EXPECTED_POSITIVE = 46
EXPECTED_NEGATIVE = 21


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_csv(path):
    require(path.exists(), f"Missing CSV: {path}")
    return pd.read_csv(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_frame_id(filename):
    match = re.search(
        r"^(.+?_frame_\d+)",
        filename
    )

    require(
        match is not None,
        f"Cannot identify frame: {filename}"
    )

    return match.group(1)


def get_session(filename):
    return get_frame_id(filename).rsplit(
        "_frame_", 1
    )[0]


def read_mask(path):
    require(path.exists(), f"Missing mask: {path}")

    mask = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )

    require(
        mask is not None,
        f"Cannot read mask: {path}"
    )

    require(
        mask.ndim == 2,
        f"Mask must be single channel: {path}"
    )

    values = set(np.unique(mask).tolist())

    require(
        values.issubset({0, 255}),
        f"Non-binary mask: {path}, values={values}"
    )

    return mask > 0


# ==========================================
# LOAD DATASET MANIFESTS
# ==========================================

print("===== OCEAN-NET V4 CURATED MERGE =====")

require(
    not OUTPUT.exists(),
    f"Output already exists: {OUTPUT}"
)

base_df = read_csv(
    BASE / "ground_truth_coverage.csv"
)

exp_df = read_csv(
    EXPANSION / "ground_truth_coverage.csv"
)

empty_df = read_csv(EMPTY_REVIEW)
positive_df = read_csv(POSITIVE_REVIEW)
protected_df = read_csv(PROTECTED)

require(
    len(base_df) == EXPECTED_BASE,
    "Unexpected base dataset count"
)

require(
    len(exp_df) == EXPECTED_EXPANSION,
    "Unexpected expansion dataset count"
)

require(
    len(empty_df) == 18,
    "Unexpected empty review count"
)

require(
    len(positive_df) == 20,
    "Unexpected positive review count"
)

for name, df in [
    ("Base", base_df),
    ("Expansion", exp_df),
    ("Empty review", empty_df),
    ("Positive review", positive_df)
]:
    require(
        not df["image"].duplicated().any(),
        f"Duplicate image names in {name}"
    )

print("Base manifest: PASS")
print("Expansion manifest: PASS")
print("Review manifests: PASS")


# ==========================================
# VALIDATE REVIEW DECISIONS
# ==========================================

require(
    set(empty_df["review_decision"]).issubset({
        "provisional_empty",
        "uncertain_exclude"
    }),
    "Invalid or pending empty review decision"
)

require(
    set(positive_df["review_decision"]).issubset({
        "provisional_retain",
        "uncertain_exclude"
    }),
    "Invalid or pending positive review decision"
)

require(
    set(empty_df["image"]) ==
    set(exp_df.loc[
        exp_df["positive_image"] == 0,
        "image"
    ]),
    "Empty review image matching failed"
)

require(
    set(positive_df["image"]) ==
    set(exp_df.loc[
        exp_df["positive_image"] == 1,
        "image"
    ]),
    "Positive review image matching failed"
)

review_df = pd.concat(
    [empty_df, positive_df],
    ignore_index=True
)

require(
    not review_df["image"].duplicated().any(),
    "Duplicate review decisions"
)

require(
    set(review_df["image"]) == set(exp_df["image"]),
    "Review coverage is incomplete"
)

retained_df = review_df[
    review_df["review_decision"].isin([
        "provisional_empty",
        "provisional_retain"
    ])
].copy()

excluded_df = review_df[
    review_df["review_decision"] ==
    "uncertain_exclude"
].copy()

require(
    len(retained_df) == EXPECTED_RETAINED,
    "Unexpected retained image count"
)

require(
    len(excluded_df) == EXPECTED_EXCLUDED,
    "Unexpected excluded image count"
)

print("Review decision matching: PASS")
print("Pending review decisions: 0")
print("Retained expansion images:", len(retained_df))
print("Excluded expansion images:", len(excluded_df))


# ==========================================
# BUILD CURATED MANIFEST
# ==========================================

base_df = base_df.copy()

base_df["dataset_source"] = "v4_original_revised"
base_df["review_decision"] = "existing_revised"
base_df["review_notes"] = ""

review_columns = [
    "image",
    "review_decision",
    "review_notes",
    "final_review_reason"
]

retained_metadata = retained_df.reindex(
    columns=review_columns
)

selected_exp = exp_df.merge(
    retained_metadata,
    on="image",
    how="inner",
    validate="one_to_one"
)

selected_exp["dataset_source"] = "v4_expansion"

curated_df = pd.concat(
    [base_df, selected_exp],
    ignore_index=True
)

require(
    len(curated_df) == EXPECTED_TOTAL,
    "Incorrect curated dataset size"
)

require(
    not curated_df["image"].duplicated().any(),
    "Duplicate filenames in curated dataset"
)

curated_df["frame_id"] = curated_df["image"].apply(
    get_frame_id
)

require(
    not curated_df["frame_id"].duplicated().any(),
    "Duplicate recording frames detected"
)

derived_sessions = curated_df["image"].apply(
    get_session
)

require(
    (derived_sessions == curated_df["session"]).all(),
    "Session naming mismatch"
)

require(
    not (
        set(curated_df["image"]) &
        set(excluded_df["image"])
    ),
    "Excluded images entered curated dataset"
)

print("Duplicate filenames: 0")
print("Duplicate frame IDs: 0")
print("Session metadata matching: PASS")
print("Excluded image leakage: 0")


# ==========================================
# PROTECTED SESSION AUDIT
# ==========================================

protected_sessions = set(
    protected_df["session"].astype(str)
)

base_sessions = set(base_df["session"])
exp_sessions = set(selected_exp["session"])
curated_sessions = set(curated_df["session"])

require(
    not (curated_sessions & protected_sessions),
    "Protected session overlap detected"
)

shared_sessions = base_sessions & exp_sessions

print("\n===== SESSION AUDIT =====")

print("Original sessions:", len(base_sessions))
print("Expansion sessions:", len(exp_sessions))
print("Shared development sessions:", len(shared_sessions))
print("Unique curated sessions:", len(curated_sessions))
print("Protected sessions:", len(protected_sessions))
print("Protected session overlap: 0")


# ==========================================
# VERIFY ALL IMAGES AND MASKS
# ==========================================

print("\n===== IMAGE AND MASK VERIFICATION =====")

records = []
copy_jobs = []
seen_hashes = set()

for index, row in curated_df.iterrows():

    source = (
        BASE
        if row["dataset_source"] == "v4_original_revised"
        else EXPANSION
    )

    filename = row["image"]
    stem = Path(filename).stem

    image_path = source / "images" / filename

    mask_path = (
        source / "seagrass_masks" / f"{stem}.png"
    )

    roi_path = (
        source / "roi_masks" / f"{stem}.png"
    )

    require(
        image_path.exists(),
        f"Missing image: {image_path}"
    )

    image = cv2.imread(str(image_path))

    require(
        image is not None,
        f"Unreadable image: {filename}"
    )

    mask = read_mask(mask_path)
    roi = read_mask(roi_path)

    height, width = image.shape[:2]

    require(
        mask.shape == (height, width),
        f"Seagrass mask dimension mismatch: {filename}"
    )

    require(
        roi.shape == (height, width),
        f"ROI dimension mismatch: {filename}"
    )

    require(
        width == int(row["width"])
        and height == int(row["height"]),
        f"Manifest dimension mismatch: {filename}"
    )

    roi_pixels = int(roi.sum())
    seagrass_pixels = int(mask.sum())

    require(
        roi_pixels > 0,
        f"Empty ROI: {filename}"
    )

    outside_pixels = int(
        np.logical_and(mask, ~roi).sum()
    )

    require(
        outside_pixels == 0,
        f"Seagrass outside ROI: {filename}"
    )

    require(
        roi_pixels == int(row["roi_pixels"]),
        f"ROI pixel count mismatch: {filename}"
    )

    require(
        seagrass_pixels == int(row["seagrass_pixels"]),
        f"Seagrass pixel count mismatch: {filename}"
    )

    coverage = (
        100.0 * seagrass_pixels / roi_pixels
    )

    require(
        abs(
            coverage - float(row["coverage_percent"])
        ) < 0.0001,
        f"Coverage mismatch: {filename}"
    )

    positive = int(seagrass_pixels > 0)

    require(
        positive == int(row["positive_image"]),
        f"Positive label mismatch: {filename}"
    )

    image_hash = sha256(image_path)

    require(
        image_hash not in seen_hashes,
        f"Byte-identical image duplicate: {filename}"
    )

    seen_hashes.add(image_hash)

    record = row.to_dict()

    record.update({
        "width": width,
        "height": height,
        "roi_pixels": roi_pixels,
        "seagrass_pixels": seagrass_pixels,
        "coverage_percent": coverage,
        "positive_image": positive,
        "remaining_outside_pixels": outside_pixels,
        "image_sha256": image_hash,
        "seagrass_mask_sha256": sha256(mask_path),
        "roi_mask_sha256": sha256(roi_path),
        "source_directory": str(source.relative_to(ROOT))
    })

    records.append(record)

    copy_jobs.extend([
        (
            image_path,
            OUTPUT / "images" / filename
        ),
        (
            mask_path,
            OUTPUT / "seagrass_masks" / mask_path.name
        ),
        (
            roi_path,
            OUTPUT / "roi_masks" / roi_path.name
        )
    ])

    print(
        f"Image {index:02d} | "
        f"Coverage: {coverage:.2f}% | "
        f"Source: {row['dataset_source']} | PASS"
    )


# ==========================================
# FINAL DATASET VALIDATION
# ==========================================

final_df = pd.DataFrame(records)

positive_count = int(
    final_df["positive_image"].sum()
)

negative_count = len(final_df) - positive_count

require(
    positive_count == EXPECTED_POSITIVE,
    "Unexpected positive image count"
)

require(
    negative_count == EXPECTED_NEGATIVE,
    "Unexpected negative image count"
)

require(
    len(copy_jobs) == EXPECTED_TOTAL * 3,
    "Incorrect number of files to copy"
)

require(
    len({dst for _, dst in copy_jobs}) ==
    len(copy_jobs),
    "Duplicate destination paths"
)

print("\nAll image-mask checks: PASS")


# ==========================================
# COPY CURATED DATASET
# ==========================================

print("\n===== COPYING CURATED DATASET =====")

OUTPUT.mkdir(parents=True, exist_ok=False)

for folder in [
    "images",
    "seagrass_masks",
    "roi_masks"
]:
    (OUTPUT / folder).mkdir()

for source, destination in copy_jobs:
    shutil.copy2(source, destination)

    require(
        sha256(source) == sha256(destination),
        f"Copy verification failed: {destination}"
    )

final_df = final_df.sort_values(
    ["dataset_source", "image"]
).reset_index(drop=True)

final_df.to_csv(
    OUTPUT / "dataset_manifest.csv",
    index=False
)

excluded_df.to_csv(
    OUTPUT / "excluded_images.csv",
    index=False
)

protected_df.to_csv(
    OUTPUT / "protected_sessions.csv",
    index=False
)


# ==========================================
# COVERAGE DISTRIBUTION
# ==========================================

def coverage_category(value):
    if value == 0:
        return "empty"
    elif value < 5:
        return "very_low"
    elif value < 15:
        return "low"
    elif value < 30:
        return "medium"
    else:
        return "high"


final_df["coverage_category"] = (
    final_df["coverage_percent"]
    .apply(coverage_category)
)

final_df.to_csv(
    OUTPUT / "dataset_manifest.csv",
    index=False
)

distribution = (
    final_df["coverage_category"]
    .value_counts()
    .to_dict()
)

session_summary = (
    final_df.groupby("session")
    .agg(
        images=("image", "count"),
        positive_images=("positive_image", "sum"),
        mean_coverage=("coverage_percent", "mean")
    )
    .reset_index()
)

session_summary["negative_images"] = (
    session_summary["images"] -
    session_summary["positive_images"]
)

session_summary.to_csv(
    OUTPUT / "session_summary.csv",
    index=False
)


# ==========================================
# SAVE DATASET SUMMARY
# ==========================================

summary = {
    "dataset_version": "V4_curated",
    "dataset_role": "development_pool",
    "total_annotated_images": 80,
    "total_usable_images": int(len(final_df)),
    "original_revised_images": 42,
    "retained_expansion_images": 25,
    "excluded_expansion_images": 13,
    "positive_images": positive_count,
    "negative_images": negative_count,
    "recording_sessions": int(len(curated_sessions)),
    "shared_development_sessions": int(len(shared_sessions)),
    "protected_session_overlap": 0,
    "duplicate_frame_ids": 0,
    "byte_identical_duplicates": 0,
    "remaining_outside_pixels": 0,
    "mean_coverage_percent": float(
        final_df["coverage_percent"].mean()
    ),
    "median_coverage_percent": float(
        final_df["coverage_percent"].median()
    ),
    "maximum_coverage_percent": float(
        final_df["coverage_percent"].max()
    ),
    "coverage_distribution": {
        str(k): int(v)
        for k, v in distribution.items()
    },
    "annotation_status": "provisionally_curated",
    "independent_test": False,
    "dataset_split_created": False,
    "model_training_started": False
}

with open(
    OUTPUT / "dataset_summary.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)


# ==========================================
# FINAL FILE COUNT VERIFICATION
# ==========================================

print("\n===== FILE VERIFICATION =====")

for folder in [
    "images",
    "seagrass_masks",
    "roi_masks"
]:

    count = len([
        path for path in (OUTPUT / folder).iterdir()
        if path.is_file()
        and not path.name.startswith(".")
    ])

    require(
        count == EXPECTED_TOTAL,
        f"Incorrect file count: {folder}"
    )

    print(f"{folder}: {count} files | PASS")


# ==========================================
# FINAL REPORT
# ==========================================

print("\n===== FINAL CURATED DATASET =====")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\n===== COVERAGE DISTRIBUTION =====")

for category in [
    "empty",
    "very_low",
    "low",
    "medium",
    "high"
]:
    print(
        f"{category}: "
        f"{distribution.get(category, 0)}"
    )

print("\n===== FINAL STATUS =====")

print("Dataset merge: COMPLETED")
print("Image-mask matching: PASS")
print("Binary mask verification: PASS")
print("ROI containment: PASS")
print("Coverage verification: PASS")
print("Protected sessions: PRESERVED")
print("Excluded images: NOT INCLUDED")
print("Original annotations: PRESERVED")
print("Original masks: PRESERVED")
print("Original files deleted: NONE")
print("Dataset splitting: NOT STARTED")
print("Model training: NOT STARTED")

print("\nOutput:", OUTPUT)

print("\nV4 CURATED DATASET MERGE COMPLETED")
