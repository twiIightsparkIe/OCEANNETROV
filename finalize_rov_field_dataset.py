
from pathlib import Path
from collections import Counter
import hashlib
import shutil
import csv
import json
import cv2


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "dataset" / "rov_annotation_review_v1"

OUTPUT = ROOT / "dataset" / "rov_field_curated_v1"

REPORT = ROOT / "runs" / "rov_field_curation_v1"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}

EXPECTED_COUNTS = {
    "retained": 122,
    "uncertain": 20,
    "excluded": 12
}


# ============================================================
# MANUAL REVIEW DECISIONS
# ============================================================

MANUAL_REVIEW = {

    "3ec8740b_0028": (
        "retained",
        "Coral structures visible"
    ),

    "3ec8740b_0029": (
        "retained",
        "Coral visible despite diver"
    ),

    "3ec8740b_0030": (
        "excluded",
        "Severe glare"
    ),

    "3ec8740b_0035": (
        "uncertain",
        "Low visibility"
    ),

    "3ec8740b_0036": (
        "retained",
        "Distinct coral-like colonies"
    ),

    "3ec8740b_0037": (
        "uncertain",
        "Haze and low contrast"
    ),

    "3ec8740b_0039": (
        "uncertain",
        "Poor underwater visibility"
    ),

    "3ec8740b_0041": (
        "excluded",
        "Obstruction and haze"
    ),

    "3ec8740b_0042": (
        "uncertain",
        "Obstruction and low contrast"
    ),

    "7774abc9_0000": (
        "retained",
        "Reef structures visible"
    ),

    "7774abc9_0001": (
        "retained",
        "Survey boundary visible"
    ),

    "7774abc9_0002": (
        "retained",
        "Coral-like colony visible"
    ),

    "7774abc9_0003": (
        "retained",
        "Reef structures visible"
    ),

    "dc34f18a_0034": (
        "uncertain",
        "Diver and distant substrate"
    ),

    "dc34f18a_0035": (
        "uncertain",
        "Limited identifiable coral"
    ),

    "dc34f18a_0036": (
        "uncertain",
        "Diver and glare"
    ),

    "dc34f18a_0038": (
        "excluded",
        "Excessive backscatter and haze"
    ),

    "dc34f18a_0042": (
        "uncertain",
        "Partial obstruction"
    ),

    "dc34f18a_0043": (
        "retained",
        "Reef structures visible"
    ),

    "dc34f18a_0044": (
        "uncertain",
        "Diver and low visibility"
    )
}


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


def get_images(folder):

    return sorted([
        path
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ])


def get_image_id(path):

    parts = path.stem.split("_")

    if len(parts) < 4:
        raise RuntimeError(
            f"Unexpected filename: {path.name}"
        )

    return "_".join(parts[:2])


def write_csv(path, rows):

    if not rows:
        raise RuntimeError(
            f"No rows available for {path.name}"
        )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def copy_verified(source, destination, expected_hash):

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(source, destination)

    if sha256_file(destination) != expected_hash:

        raise RuntimeError(
            f"Copy integrity failed: {destination.name}"
        )


# ============================================================
# PREFLIGHT
# ============================================================

print("=" * 70)
print("OCEAN-NET — FINAL ROV FIELD DATASET CURATION")
print("=" * 70)

if not SOURCE.exists():

    raise FileNotFoundError(
        f"Source directory not found: {SOURCE}"
    )

if OUTPUT.exists() or REPORT.exists():

    raise FileExistsError(
        "Output already exists. "
        "Existing data will not be overwritten."
    )

source_groups = {}

for category, expected in EXPECTED_COUNTS.items():

    folder = SOURCE / category

    if not folder.exists():

        raise FileNotFoundError(folder)

    images = get_images(folder)

    if len(images) != expected:

        raise RuntimeError(
            f"{category}: expected {expected}, "
            f"found {len(images)}"
        )

    source_groups[category] = images

    print(f"{category}: {len(images)} images")


# ============================================================
# VALIDATE MANUAL REVIEW
# ============================================================

uncertain_ids = {
    get_image_id(path)
    for path in source_groups["uncertain"]
}

if len(uncertain_ids) != 20:

    raise RuntimeError(
        "Duplicate uncertain image IDs detected."
    )

if uncertain_ids != set(MANUAL_REVIEW):

    missing = uncertain_ids - set(MANUAL_REVIEW)
    unexpected = set(MANUAL_REVIEW) - uncertain_ids

    raise RuntimeError(
        f"Manual review mismatch.\n"
        f"Missing decisions: {missing}\n"
        f"Unexpected decisions: {unexpected}"
    )

print("Manual review identity: PASS")


# ============================================================
# BUILD FINAL MANIFEST
# ============================================================

manifest = []

seen_names = set()
seen_ids = set()
seen_hashes = set()

for original_category, images in source_groups.items():

    for path in images:

        image_id = get_image_id(path)

        if path.name in seen_names:

            raise RuntimeError(
                f"Duplicate filename: {path.name}"
            )

        if image_id in seen_ids:

            raise RuntimeError(
                f"Duplicate image ID: {image_id}"
            )

        seen_names.add(path.name)
        seen_ids.add(image_id)

        image = cv2.imread(str(path))

        if image is None:

            raise RuntimeError(
                f"Unreadable image: {path.name}"
            )

        height, width = image.shape[:2]

        image_hash = sha256_file(path)

        if image_hash in seen_hashes:

            raise RuntimeError(
                f"Byte-identical duplicate: {path.name}"
            )

        seen_hashes.add(image_hash)

        if original_category == "uncertain":

            final_category, reason = MANUAL_REVIEW[
                image_id
            ]

            review_source = "manual_visual_review"

        else:

            final_category = original_category

            reason = "Original preliminary decision"

            review_source = "preliminary_review"

        retained = final_category == "retained"

        manifest.append({

            "image": path.name,

            "image_id": image_id,

            "video_id": path.stem.split("_")[0],

            "survey_group": "ROV_SURVEY_01",

            "source_path": str(path.relative_to(ROOT)),

            "original_category": original_category,

            "final_category": final_category,

            "review_source": review_source,

            "review_reason": reason,

            "width": width,

            "height": height,

            "image_sha256": image_hash,

            "coral_annotation_candidate": int(retained),

            "seagrass_negative_candidate": int(retained),

            "seagrass_absence_verified": 0,

            "coral_ground_truth_available": 0,

            "survey_roi_available": 0,

            "expert_verified": 0,

            "independent_test_confirmed": 0,

            "ai_inference_performed": 0

        })


# ============================================================
# VERIFY FINAL COUNTS
# ============================================================

counts = Counter(
    row["final_category"]
    for row in manifest
)

expected_final = {
    "retained": 130,
    "uncertain": 9,
    "excluded": 15
}

if dict(counts) != expected_final:

    raise RuntimeError(
        f"Unexpected final counts: {dict(counts)}"
    )

if len(manifest) != 154:

    raise RuntimeError(
        "Total image count mismatch."
    )

print("Source image integrity: PASS")
print("Duplicate image IDs: 0")
print("Byte-identical duplicates: 0")
print("Final count verification: PASS")


# ============================================================
# CREATE CURATED DATASET
# ============================================================

OUTPUT.mkdir(parents=True)
REPORT.mkdir(parents=True)

for category in expected_final:

    (OUTPUT / category / "images").mkdir(
        parents=True
    )

coral_directory = (
    OUTPUT
    / "coral_annotation_candidates"
    / "images"
)

coral_directory.mkdir(parents=True)

coral_manifest = []
seagrass_manifest = []

for row in manifest:

    source_path = ROOT / row["source_path"]

    destination = (
        OUTPUT
        / row["final_category"]
        / "images"
        / row["image"]
    )

    copy_verified(
        source_path,
        destination,
        row["image_sha256"]
    )

    row["curated_path"] = str(
        destination.relative_to(ROOT)
    )

    if row["final_category"] == "retained":

        coral_destination = (
            coral_directory / row["image"]
        )

        copy_verified(
            source_path,
            coral_destination,
            row["image_sha256"]
        )

        coral_manifest.append({

            "image": row["image"],

            "image_id": row["image_id"],

            "video_id": row["video_id"],

            "survey_group": row["survey_group"],

            "image_path": str(
                coral_destination.relative_to(ROOT)
            ),

            "image_sha256": row["image_sha256"],

            "annotation_status": "pending",

            "coral_presence_verified": 0,

            "expert_verified": 0

        })

        seagrass_manifest.append({

            "image": row["image"],

            "image_id": row["image_id"],

            "video_id": row["video_id"],

            "survey_group": row["survey_group"],

            "image_path": row["curated_path"],

            "image_sha256": row["image_sha256"],

            "negative_candidate": 1,

            "seagrass_absence_verified": 0,

            "roi_annotation_status": "pending",

            "evaluation_eligible": 0

        })


# ============================================================
# FINAL INTEGRITY VERIFICATION
# ============================================================

for row in manifest:

    original = ROOT / row["source_path"]
    copied = ROOT / row["curated_path"]

    if sha256_file(original) != row["image_sha256"]:

        raise RuntimeError(
            f"Original image changed: {row['image']}"
        )

    if sha256_file(copied) != row["image_sha256"]:

        raise RuntimeError(
            f"Curated image changed: {row['image']}"
        )

for category, expected in expected_final.items():

    actual = len(
        get_images(OUTPUT / category / "images")
    )

    if actual != expected:

        raise RuntimeError(
            f"Final folder mismatch: {category}"
        )

if len(get_images(coral_directory)) != 130:

    raise RuntimeError(
        "Coral candidate count mismatch."
    )


# ============================================================
# SAVE MANIFESTS
# ============================================================

write_csv(
    OUTPUT / "field_dataset_manifest.csv",
    manifest
)

write_csv(
    OUTPUT / "coral_annotation_manifest.csv",
    coral_manifest
)

write_csv(
    OUTPUT / "seagrass_negative_candidates.csv",
    seagrass_manifest
)

write_csv(
    REPORT / "manual_review_decisions.csv",
    [
        row for row in manifest
        if row["review_source"] == "manual_visual_review"
    ]
)


# ============================================================
# VIDEO SUMMARY
# ============================================================

video_summary = []

video_ids = sorted({
    row["video_id"]
    for row in manifest
})

for video_id in video_ids:

    video_rows = [
        row for row in manifest
        if row["video_id"] == video_id
    ]

    video_counts = Counter(
        row["final_category"]
        for row in video_rows
    )

    video_summary.append({

        "video_id": video_id,

        "total_images": len(video_rows),

        "retained": video_counts["retained"],

        "uncertain": video_counts["uncertain"],

        "excluded": video_counts["excluded"]

    })

write_csv(
    REPORT / "video_summary.csv",
    video_summary
)


# ============================================================
# RESEARCH PROTOCOL
# ============================================================

protocol = {
    "project": "OCEAN-NET",

    "dataset_version": "ROV_FIELD_V1",

    "status": "PROVISIONALLY_CURATED",

    "total_images": len(manifest),

    "retained_candidates": counts["retained"],

    "uncertain_candidates": counts["uncertain"],

    "excluded_candidates": counts["excluded"],

    "coral_annotation_candidates": len(coral_manifest),

    "seagrass_negative_candidates": len(seagrass_manifest),

    "verified_seagrass_negative_images": 0,

    "verified_positive_seagrass_images": 0,

    "source_videos": len(video_ids),

    "survey_groups": 1,

    "independent_test_confirmed": False,

    "coral_ground_truth_available": False,

    "expert_verification_completed": False,

    "ai_inference_performed": False,

    "model_weights_modified": False,

    "original_images_deleted": False,

    "original_resolution_preserved": True,

    "source_integrity_verified": True,

    "copy_integrity_verified": True,

    "limitations": [

        "All videos currently belong to one survey group.",

        "Retained images are annotation candidates, "
        "not verified coral observations.",

        "Seagrass absence requires manual verification.",

        "Negative evaluation requires a valid visible "
        "seabed ROI.",

        "Positive seagrass generalization cannot be "
        "evaluated using negative-only footage.",

        "Near-duplicate frames may remain despite "
        "zero byte-identical duplicates.",

        "Physical habitat area and carbon stock "
        "cannot be inferred from uncalibrated images."

    ]
}

with open(
    REPORT / "field_curation_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(protocol, file, indent=4)


# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL FIELD DATASET CURATION SUMMARY")
print("=" * 70)

print(f"Total images: {len(manifest)}")
print(f"Source videos: {len(video_ids)}")
print("Survey groups: 1")

print("\nFINAL IMAGE DISTRIBUTION")

for category in ["retained", "uncertain", "excluded"]:

    print(f"{category}: {counts[category]}")

print("\nVIDEO DISTRIBUTION")

for row in video_summary:

    print(
        f"{row['video_id']} | "
        f"Total: {row['total_images']} | "
        f"Retained: {row['retained']} | "
        f"Uncertain: {row['uncertain']} | "
        f"Excluded: {row['excluded']}"
    )

print("\nANNOTATION CANDIDATES")

print(
    f"Coral annotation candidates: "
    f"{len(coral_manifest)}"
)

print(
    f"Seagrass negative candidates: "
    f"{len(seagrass_manifest)}"
)

print("Verified seagrass negatives: 0")
print("Ground truth available: NO")
print("Expert verification: PENDING")
print("Independent test confirmed: NO")

print("\nINTEGRITY")

print("Source image integrity: PASS")
print("Copied image integrity: PASS")
print("Original resolution preserved: YES")
print("Original images deleted: NO")
print("AI inference performed: NO")
print("Model weights modified: NO")

print(f"\nDataset directory: {OUTPUT}")
print(f"Report directory: {REPORT}")

print("\nFIELD DATASET CURATION FINISHED")
