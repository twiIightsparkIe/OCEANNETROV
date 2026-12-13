
from pathlib import Path
import hashlib
import shutil
import json
import re

import cv2
import numpy as np
import pandas as pd


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

CURATED = ROOT / "dataset/seagrass_curated_v4"
V2 = ROOT / "dataset/seagrass_unet_v2"

OUTPUT = ROOT / "dataset/seagrass_experiments_v4"

SEED = 42
MINIMUM_ROI_IOU = 0.999

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}

if OUTPUT.exists():
    raise RuntimeError(
        f"Output already exists: {OUTPUT}\n"
        "Existing files will not be overwritten."
    )

print("===== OCEAN-NET V4 EXPERIMENT PREPARATION =====")
print("ROI policy: INTERSECTION HARMONIZATION")


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def pixel_hash(array):
    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes()
    ).hexdigest()


def get_frame_id(filename):
    match = re.search(
        r"^(.+?_frame_\d+)",
        filename
    )

    require(
        match is not None,
        f"Invalid filename: {filename}"
    )

    return match.group(1)


def get_session(filename):
    return get_frame_id(filename).rsplit(
        "_frame_", 1
    )[0]


def get_images(folder):
    require(
        folder.is_dir(),
        f"Missing directory: {folder}"
    )

    return sorted([
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    ])


def read_mask(path):
    require(
        path.is_file(),
        f"Missing mask: {path}"
    )

    mask = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )

    require(
        mask is not None,
        f"Unreadable mask: {path}"
    )

    require(
        mask.ndim == 2,
        f"Non-grayscale mask: {path}"
    )

    require(
        set(np.unique(mask)).issubset({0, 255}),
        f"Non-binary mask: {path}"
    )

    return mask > 0


def load_sample(source, filename):

    stem = Path(filename).stem

    image_path = (
        source / "images" / filename
    )

    mask_path = (
        source / "seagrass_masks" / f"{stem}.png"
    )

    roi_path = (
        source / "roi_masks" / f"{stem}.png"
    )

    require(
        image_path.is_file(),
        f"Missing image: {image_path}"
    )

    image = cv2.imread(str(image_path))

    require(
        image is not None,
        f"Unreadable image: {image_path}"
    )

    mask = read_mask(mask_path)
    roi = read_mask(roi_path)

    require(
        image.shape[:2] == mask.shape == roi.shape,
        f"Dimension mismatch: {filename}"
    )

    require(
        roi.any(),
        f"Empty ROI: {filename}"
    )

    require(
        not np.logical_and(mask, ~roi).any(),
        f"Mask outside ROI: {filename}"
    )

    return {
        "image_path": image_path,
        "image_hash": sha256(image_path),
        "mask": mask,
        "roi": roi
    }


def calculate_coverage(mask, roi):

    require(
        roi.any(),
        "Cannot calculate coverage for empty ROI"
    )

    return float(
        100.0 * mask.sum() / roi.sum()
    )


def save_mask(path, mask):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = cv2.imwrite(
        str(path),
        mask.astype(np.uint8) * 255
    )

    require(
        success,
        f"Failed to save mask: {path}"
    )

    require(
        np.array_equal(read_mask(path), mask),
        f"Saved mask verification failed: {path}"
    )


# ==================================================
# LOAD CURATED DATASET
# ==================================================

manifest = pd.read_csv(
    CURATED / "dataset_manifest.csv"
)

required_columns = {
    "image",
    "session",
    "dataset_source",
    "positive_image",
    "coverage_percent"
}

require(
    required_columns.issubset(manifest.columns),
    "Missing curated manifest columns"
)

require(
    len(manifest) == 67,
    "Expected 67 curated images"
)

require(
    manifest["image"].is_unique,
    "Duplicate curated image names"
)

require(
    manifest["image"].map(get_frame_id).is_unique,
    "Duplicate recording frames"
)

require(
    (
        manifest["image"].map(get_session)
        == manifest["session"]
    ).all(),
    "Session metadata mismatch"
)

protected = pd.read_csv(
    CURATED / "protected_sessions.csv"
)

protected_sessions = set(
    protected["session"].astype(str)
)

require(
    not (
        set(manifest["session"])
        & protected_sessions
    ),
    "Protected session contamination"
)

print("Curated manifest: PASS")
print("Protected sessions: PASS")


# ==================================================
# LOAD HISTORICAL SPLIT
# ==================================================

split_names = {}
split_sessions = {}

for split in ["train", "valid", "test"]:

    images = get_images(
        V2 / split / "images"
    )

    split_names[split] = {
        p.name for p in images
    }

    split_sessions[split] = {
        get_session(p.name) for p in images
    }

expected_split_counts = {
    "train": 34,
    "valid": 8,
    "test": 8
}

for split, count in expected_split_counts.items():

    require(
        len(split_names[split]) == count,
        f"Unexpected historical {split} count"
    )

for a, b in [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test")
]:

    require(
        not (
            split_sessions[a]
            & split_sessions[b]
        ),
        f"Historical session overlap: {a}/{b}"
    )

print("Historical split separation: PASS")


# ==================================================
# EXPERIMENTAL ALLOCATION
# ==================================================

base = manifest[
    manifest["dataset_source"]
    == "v4_original_revised"
].copy()

expansion = manifest[
    manifest["dataset_source"]
    == "v4_expansion"
].copy()

base_train = base[
    base["image"].isin(
        split_names["train"]
    )
].copy()

base_valid = base[
    base["image"].isin(
        split_names["valid"]
    )
].copy()

exp_train = expansion[
    expansion["session"].isin(
        split_sessions["train"]
    )
].copy()

exp_valid = expansion[
    expansion["session"].isin(
        split_sessions["valid"]
    )
].copy()

checks = [
    ("Base", len(base), 42),
    ("Expansion", len(expansion), 25),
    ("Base train", len(base_train), 34),
    ("Base valid", len(base_valid), 8),
    ("Expansion train", len(exp_train), 18),
    ("Expansion valid", len(exp_valid), 7)
]

for name, actual, expected in checks:

    require(
        actual == expected,
        f"{name}: expected {expected}, found {actual}"
    )

require(
    set(base["image"])
    == split_names["train"] | split_names["valid"],
    "Base image matching failed"
)

print("Experimental allocation: PASS")


# ==================================================
# HARMONIZE ORIGINAL AND REVISED ROI MASKS
# ==================================================

print("\n===== ROI HARMONIZATION =====")

cache = {}
roi_records = []

for _, row in base.sort_values("image").iterrows():

    filename = row["image"]

    split = (
        "train"
        if filename in split_names["train"]
        else "valid"
    )

    old = load_sample(
        V2 / split,
        filename
    )

    new = load_sample(
        CURATED,
        filename
    )

    require(
        old["image_hash"] == new["image_hash"],
        f"Original image changed: {filename}"
    )

    require(
        old["roi"].shape == new["roi"].shape,
        f"ROI shape mismatch: {filename}"
    )

    common_roi = np.logical_and(
        old["roi"],
        new["roi"]
    )

    union_roi = np.logical_or(
        old["roi"],
        new["roi"]
    )

    require(
        common_roi.any(),
        f"Empty common ROI: {filename}"
    )

    roi_iou = float(
        common_roi.sum() / union_roi.sum()
    )

    require(
        roi_iou >= MINIMUM_ROI_IOU,
        f"ROI IoU below tolerance: {filename}"
    )

    old_mask = np.logical_and(
        old["mask"],
        common_roi
    )

    new_mask = np.logical_and(
        new["mask"],
        common_roi
    )

    changed_roi_pixels = int(
        np.count_nonzero(
            old["roi"] != new["roi"]
        )
    )

    old_removed = int(
        old["mask"].sum() - old_mask.sum()
    )

    new_removed = int(
        new["mask"].sum() - new_mask.sum()
    )

    old_before = calculate_coverage(
        old["mask"], old["roi"]
    )

    new_before = calculate_coverage(
        new["mask"], new["roi"]
    )

    old_after = calculate_coverage(
        old_mask, common_roi
    )

    new_after = calculate_coverage(
        new_mask, common_roi
    )

    require(
        abs(
            new_before
            - float(row["coverage_percent"])
        ) < 0.001,
        f"Revised coverage mismatch: {filename}"
    )

    roi_records.append({
        "image": filename,
        "split": split,
        "session": row["session"],
        "roi_iou": roi_iou,
        "changed_roi_pixels": changed_roi_pixels,
        "original_roi_pixels": int(old["roi"].sum()),
        "revised_roi_pixels": int(new["roi"].sum()),
        "common_roi_pixels": int(common_roi.sum()),
        "original_roi_pixels_removed": int(
            old["roi"].sum() - common_roi.sum()
        ),
        "revised_roi_pixels_removed": int(
            new["roi"].sum() - common_roi.sum()
        ),
        "original_seagrass_pixels_removed": old_removed,
        "revised_seagrass_pixels_removed": new_removed,
        "original_coverage_before": old_before,
        "original_coverage_after": old_after,
        "revised_coverage_before": new_before,
        "revised_coverage_after": new_after,
        "original_coverage_shift_pp": (
            old_after - old_before
        ),
        "revised_coverage_shift_pp": (
            new_after - new_before
        ),
        "annotation_difference_pixels": int(
            np.count_nonzero(old_mask != new_mask)
        ),
        "common_roi_pixel_hash": pixel_hash(common_roi)
    })

    cache[filename] = {
        "image_path": new["image_path"],
        "image_hash": new["image_hash"],
        "original_mask": old_mask,
        "revised_mask": new_mask,
        "roi": common_roi,
        "roi_policy": "V2_V4_intersection"
    }

    print(
        f"{get_frame_id(filename)} | "
        f"ROI IoU: {roi_iou:.8f} | "
        f"Changed: {changed_roi_pixels} px | "
        f"PASS"
    )


roi_audit = pd.DataFrame(roi_records)

require(
    len(roi_audit) == 42,
    "Incomplete ROI harmonization"
)

print("\n===== ROI HARMONIZATION SUMMARY =====")

print(
    "Base images:",
    len(roi_audit)
)

print(
    "Images requiring harmonization:",
    int(
        (roi_audit["changed_roi_pixels"] > 0).sum()
    )
)

print(
    "Total differing ROI pixels:",
    int(roi_audit["changed_roi_pixels"].sum())
)

print(
    "Minimum ROI IoU:",
    roi_audit["roi_iou"].min()
)

print(
    "Original seagrass pixels removed:",
    int(
        roi_audit[
            "original_seagrass_pixels_removed"
        ].sum()
    )
)

print(
    "Revised seagrass pixels removed:",
    int(
        roi_audit[
            "revised_seagrass_pixels_removed"
        ].sum()
    )
)

print(
    "Maximum original coverage shift (pp):",
    roi_audit[
        "original_coverage_shift_pp"
    ].abs().max()
)

print(
    "Maximum revised coverage shift (pp):",
    roi_audit[
        "revised_coverage_shift_pp"
    ].abs().max()
)

print("Common ROI consistency: PASS")


# ==================================================
# LOAD EXPANSION IMAGES
# ==================================================

print("\n===== EXPANSION VERIFICATION =====")

for _, row in expansion.iterrows():

    filename = row["image"]

    sample = load_sample(
        CURATED,
        filename
    )

    coverage = calculate_coverage(
        sample["mask"],
        sample["roi"]
    )

    require(
        abs(
            coverage - float(row["coverage_percent"])
        ) < 0.001,
        f"Expansion coverage mismatch: {filename}"
    )

    require(
        int(sample["mask"].any())
        == int(row["positive_image"]),
        f"Expansion positive status mismatch: {filename}"
    )

    require(
        filename not in cache,
        f"Duplicate expansion image: {filename}"
    )

    cache[filename] = {
        "image_path": sample["image_path"],
        "image_hash": sample["image_hash"],
        "original_mask": None,
        "revised_mask": sample["mask"],
        "roi": sample["roi"],
        "roi_policy": "manual_V4_ROI"
    }

require(
    len(cache) == 67,
    "Incomplete sample cache"
)

require(
    len({
        sample["image_hash"]
        for sample in cache.values()
    }) == 67,
    "Byte-identical image duplication"
)

print("Expansion images: 25")
print("Expansion verification: PASS")


# ==================================================
# DEFINE CONTROLLED EXPERIMENTS
# ==================================================

experiments = {
    "V2_R": {
        "train": base_train,
        "valid": base_valid,
        "training_labels": "original"
    },
    "V4A": {
        "train": base_train,
        "valid": base_valid,
        "training_labels": "revised"
    },
    "V4B": {
        "train": pd.concat(
            [base_train, exp_train],
            ignore_index=True
        ),
        "valid": base_valid,
        "training_labels": "revised"
    }
}


# ==================================================
# PREPARE EXPERIMENT MANIFESTS
# ==================================================

records = []
write_jobs = []
summary = []


def prepare_split(
    experiment,
    split,
    data,
    annotation_source
):

    rows = []

    for _, row in data.sort_values("image").iterrows():

        filename = row["image"]

        sample = cache[filename]

        if annotation_source == "original":
            mask = sample["original_mask"]
        else:
            mask = sample["revised_mask"]

        roi = sample["roi"]

        require(
            mask is not None,
            f"Missing annotation: {filename}"
        )

        require(
            not np.logical_and(mask, ~roi).any(),
            f"Mask outside harmonized ROI: {filename}"
        )

        coverage = calculate_coverage(
            mask, roi
        )

        record = {
            "experiment": experiment,
            "split": split,
            "image": filename,
            "frame_id": get_frame_id(filename),
            "session": row["session"],
            "dataset_source": row["dataset_source"],
            "annotation_source": annotation_source,
            "roi_policy": sample["roi_policy"],
            "positive_image": int(mask.any()),
            "coverage_percent": coverage,
            "seagrass_pixels": int(mask.sum()),
            "roi_pixels": int(roi.sum()),
            "image_sha256": sample["image_hash"],
            "mask_pixel_hash": pixel_hash(mask),
            "roi_pixel_hash": pixel_hash(roi)
        }

        rows.append(record)
        records.append(record)

        write_jobs.append({
            "destination": OUTPUT / experiment / split,
            "filename": filename,
            "image_path": sample["image_path"],
            "mask": mask,
            "roi": roi
        })

    return pd.DataFrame(rows)


print("\n===== CONTROLLED EXPERIMENT VERIFICATION =====")

for name, config in experiments.items():

    train = prepare_split(
        name,
        "train",
        config["train"],
        config["training_labels"]
    )

    valid = prepare_split(
        name,
        "valid",
        config["valid"],
        "revised"
    )

    for column in [
        "session",
        "frame_id",
        "image_sha256"
    ]:

        overlap = (
            set(train[column])
            & set(valid[column])
        )

        require(
            not overlap,
            f"Leakage detected: {name}/{column}"
        )

    require(
        not (
            set(train["session"])
            & protected_sessions
        ),
        f"Protected session overlap: {name}"
    )

    for split, data in [
        ("train", train),
        ("valid", valid)
    ]:

        positive = int(
            data["positive_image"].sum()
        )

        summary.append({
            "experiment": name,
            "split": split,
            "images": len(data),
            "sessions": data["session"].nunique(),
            "positive": positive,
            "negative": len(data) - positive,
            "mean_coverage_percent": float(
                data["coverage_percent"].mean()
            ),
            "session_overlap": 0,
            "frame_overlap": 0,
            "byte_overlap": 0
        })

    print(f"\n{name}")
    print("Training images:", len(train))
    print("Validation images:", len(valid))
    print("Training sessions:", train["session"].nunique())
    print("Validation sessions:", valid["session"].nunique())
    print("Training positives:", int(train["positive_image"].sum()))
    print("Training negatives:", int((train["positive_image"] == 0).sum()))
    print("Session overlap: 0")
    print("Frame overlap: 0")
    print("Byte overlap: 0")
    print("Verification: PASS")


# ==================================================
# SUPPLEMENTARY VALIDATION
# ==================================================

supplementary = prepare_split(
    "supplementary",
    "valid",
    exp_valid,
    "revised"
)

require(
    len(supplementary) == 7,
    "Unexpected supplementary validation count"
)

require(
    not (
        set(supplementary["session"])
        & split_sessions["train"]
    ),
    "Supplementary validation session leakage"
)

print("\nSupplementary validation: 7 images | PASS")


# ==================================================
# VERIFY COMMON VALIDATION IDENTITY
# ==================================================

all_records = pd.DataFrame(records)

identity_columns = [
    "image",
    "image_sha256",
    "mask_pixel_hash",
    "roi_pixel_hash"
]

reference = None

for name in experiments:

    current = all_records[
        (all_records["experiment"] == name)
        & (all_records["split"] == "valid")
    ][identity_columns].sort_values(
        "image"
    ).reset_index(drop=True)

    if reference is None:
        reference = current
    else:
        require(
            current.equals(reference),
            f"Validation identity mismatch: {name}"
        )

print("Common validation identity: PASS")


# ==================================================
# VERIFY CONTROLLED TRAINING IDENTITY
# ==================================================

original_train = all_records[
    (all_records["experiment"] == "V2_R")
    & (all_records["split"] == "train")
]

revised_train = all_records[
    (all_records["experiment"] == "V4A")
    & (all_records["split"] == "train")
]

expanded_train = all_records[
    (all_records["experiment"] == "V4B")
    & (all_records["split"] == "train")
]

comparison = original_train.merge(
    revised_train,
    on="image",
    suffixes=("_original", "_revised"),
    validate="one_to_one"
)

require(
    len(comparison) == 34,
    "Controlled training count mismatch"
)

require(
    (
        comparison["image_sha256_original"]
        == comparison["image_sha256_revised"]
    ).all(),
    "Controlled training image mismatch"
)

require(
    (
        comparison["roi_pixel_hash_original"]
        == comparison["roi_pixel_hash_revised"]
    ).all(),
    "Controlled training ROI mismatch"
)

changed_masks = int(
    (
        comparison["mask_pixel_hash_original"]
        != comparison["mask_pixel_hash_revised"]
    ).sum()
)

comparison["coverage_change_pp"] = (
    comparison["coverage_percent_revised"]
    - comparison["coverage_percent_original"]
)

base_expanded = expanded_train[
    expanded_train["image"].isin(
        revised_train["image"]
    )
]

require(
    revised_train[identity_columns]
    .sort_values("image")
    .reset_index(drop=True)
    .equals(
        base_expanded[identity_columns]
        .sort_values("image")
        .reset_index(drop=True)
    ),
    "V4A/V4B base training inconsistency"
)

print("\nControlled training image identity: PASS")
print("Controlled training ROI identity: PASS")
print("V4A/V4B shared training identity: PASS")
print("Changed training masks:", changed_masks)


# ==================================================
# WRITE VERIFIED EXPERIMENT DATASETS
# ==================================================

print("\n===== WRITING EXPERIMENT DATASETS =====")

OUTPUT.mkdir(
    parents=True,
    exist_ok=False
)

for job in write_jobs:

    destination = job["destination"]
    filename = job["filename"]
    stem = Path(filename).stem

    image_destination = (
        destination / "images" / filename
    )

    image_destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(
        job["image_path"],
        image_destination
    )

    require(
        sha256(job["image_path"])
        == sha256(image_destination),
        f"Image copy verification failed: {filename}"
    )

    save_mask(
        destination
        / "seagrass_masks"
        / f"{stem}.png",
        job["mask"]
    )

    save_mask(
        destination
        / "roi_masks"
        / f"{stem}.png",
        job["roi"]
    )

print("Image copying: PASS")
print("Binary mask writing: PASS")
print("Saved mask verification: PASS")


# ==================================================
# SAVE MANIFESTS
# ==================================================

summary_df = pd.DataFrame(summary)

all_records.to_csv(
    OUTPUT / "experiment_manifest.csv",
    index=False
)

summary_df.to_csv(
    OUTPUT / "experiment_summary.csv",
    index=False
)

roi_audit.to_csv(
    OUTPUT / "roi_harmonization_audit.csv",
    index=False
)

comparison.to_csv(
    OUTPUT / "annotation_refinement_comparison.csv",
    index=False
)


# ==================================================
# EXPERIMENT CONFIGURATION
# ==================================================

configuration = {
    "project": "OCEAN-NET",
    "dataset_version": "V4_curated",
    "experiment_type":
        "controlled_annotation_and_expansion_ablation",
    "seed": SEED,
    "architecture": "Unet",
    "encoder": "resnet34",
    "encoder_weights": "imagenet",
    "input_size": 512,
    "batch_size": 2,
    "epochs": 80,
    "patience": 15,
    "learning_rate": 0.0001,
    "weight_decay": 0.0001,
    "loss": "ROI_masked_BCE_plus_Dice",
    "roi_policy": "V2_V4_intersection_for_base_images",
    "expansion_roi_policy": "manual_V4_ROI",
    "minimum_allowed_roi_iou": MINIMUM_ROI_IOU,
    "minimum_observed_roi_iou": float(
        roi_audit["roi_iou"].min()
    ),
    "harmonized_roi_images": int(
        (roi_audit["changed_roi_pixels"] > 0).sum()
    ),
    "changed_training_masks": changed_masks,
    "common_validation_images": 8,
    "supplementary_validation_images": 7,
    "historical_test_images_copied": 0,
    "independent_test_available": False,
    "annotation_status": "provisionally_curated",
    "model_training_started": False
}

with open(
    OUTPUT / "experiment_config.json",
    "w"
) as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


# ==================================================
# FINAL FILE VERIFICATION
# ==================================================

print("\n===== FINAL FILE VERIFICATION =====")

expected = {
    "V2_R/train": 34,
    "V2_R/valid": 8,
    "V4A/train": 34,
    "V4A/valid": 8,
    "V4B/train": 52,
    "V4B/valid": 8,
    "supplementary/valid": 7
}

for relative, count in expected.items():

    folder = OUTPUT / relative

    image_count = len(
        get_images(folder / "images")
    )

    mask_count = len(
        list(
            (folder / "seagrass_masks").glob("*.png")
        )
    )

    roi_count = len(
        list(
            (folder / "roi_masks").glob("*.png")
        )
    )

    require(
        image_count == mask_count == roi_count == count,
        f"File count mismatch: {relative}"
    )

    print(
        f"{relative}: "
        f"{image_count} images | "
        f"{mask_count} masks | "
        f"{roi_count} ROIs | PASS"
    )


# ==================================================
# FINAL REPORT
# ==================================================

print("\n===== FINAL EXPERIMENT SUMMARY =====")

print(
    summary_df.to_string(index=False)
)

print("\n===== FINAL STATUS =====")

print("ROI harmonization: COMPLETED")
print("Controlled training ROI identity: PASS")
print("Common validation identity: PASS")
print("V2-R dataset: READY")
print("V4A dataset: READY")
print("V4B dataset: READY")
print("Supplementary validation: READY")
print("Session leakage: NONE DETECTED")
print("Frame leakage: NONE DETECTED")
print("Protected sessions: PRESERVED")
print("Historical test: PRESERVED")
print("Original V2 masks: PRESERVED")
print("Original V4 masks: PRESERVED")
print("Original files deleted: NONE")
print("Independent test: NOT AVAILABLE")
print("Model training: NOT STARTED")

print("\nOutput:", OUTPUT)

print("\nV4 EXPERIMENT PREPARATION COMPLETED")
