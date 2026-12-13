
from pathlib import Path
import hashlib
import shutil
import json
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

IMAGES = (
    ROOT / "dataset/rov_field_frames_v1/images"
)

MANIFEST = (
    ROOT / "runs/rov_field_review_v1/"
    "field_review_manifest.csv"
)

OUTPUT = (
    ROOT / "dataset/rov_annotation_review_v1"
)

FOLDERS = {
    "retain_for_review": "retained",
    "uncertain": "uncertain",
    "provisional_exclude": "excluded"
}

EXPECTED = {
    "retain_for_review": 122,
    "uncertain": 20,
    "provisional_exclude": 12
}

# ============================================================
# INTEGRITY CHECKS
# ============================================================

if OUTPUT.exists():
    raise RuntimeError(
        f"Output already exists: {OUTPUT}"
    )

df = pd.read_csv(MANIFEST)

if len(df) != 154:
    raise RuntimeError("Unexpected image count.")

if df["sample_id"].duplicated().any():
    raise RuntimeError("Duplicate sample IDs.")

if df["image"].duplicated().any():
    raise RuntimeError("Duplicate image names.")

actual = (
    df["preliminary_decision"]
    .value_counts()
    .to_dict()
)

if actual != EXPECTED:
    raise RuntimeError(
        f"Unexpected review counts: {actual}"
    )


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


print("=" * 70)
print("OCEAN-NET — ANNOTATION REVIEW PREPARATION")
print("=" * 70)

for _, row in df.iterrows():

    source = IMAGES / row["image"]

    if not source.is_file():
        raise RuntimeError(
            f"Missing image: {source}"
        )

    if sha256_file(source) != row["image_sha256"]:
        raise RuntimeError(
            f"Hash mismatch: {source}"
        )

print("Source image integrity: PASS")

# ============================================================
# ORGANIZE FULL-RESOLUTION IMAGES
# ============================================================

for folder in FOLDERS.values():

    (OUTPUT / folder).mkdir(
        parents=True,
        exist_ok=True
    )

records = []

for _, row in df.iterrows():

    decision = row["preliminary_decision"]

    folder = FOLDERS[decision]

    source = IMAGES / row["image"]

    destination = (
        OUTPUT / folder / row["image"]
    )

    shutil.copy2(source, destination)

    if sha256_file(destination) != row["image_sha256"]:
        raise RuntimeError(
            f"Copy verification failed: {destination}"
        )

    record = row.to_dict()

    record["review_folder"] = folder

    record["full_resolution_review"] = "PENDING"

    record["final_quality_decision"] = "PENDING"

    record["visible_seabed"] = "UNREVIEWED"

    record["coral_present"] = "UNVERIFIED"

    record["seagrass_present"] = "UNVERIFIED"

    record["habitat_type"] = "UNVERIFIED"

    record["occlusion_level"] = "UNREVIEWED"

    record["visibility_level"] = "UNREVIEWED"

    record["annotation_status"] = "NOT_STARTED"

    record["review_notes"] = ""

    record["expert_verified"] = False

    records.append(record)

review = pd.DataFrame(records)

# ============================================================
# SAVE REVIEW MANIFESTS
# ============================================================

review.to_csv(
    OUTPUT / "annotation_review_manifest.csv",
    index=False
)

review_columns = [
    "sample_id",
    "image",
    "video_id",
    "timestamp_seconds",
    "preliminary_decision",
    "full_resolution_review",
    "final_quality_decision",
    "visible_seabed",
    "coral_present",
    "seagrass_present",
    "habitat_type",
    "occlusion_level",
    "visibility_level",
    "annotation_status",
    "review_notes",
    "expert_verified"
]

for decision, folder in FOLDERS.items():

    subset = review[
        review["preliminary_decision"]
        == decision
    ]

    subset[review_columns].to_csv(
        OUTPUT / f"{folder}_review.csv",
        index=False
    )

# ============================================================
# METADATA
# ============================================================

metadata = {
    "project": "OCEAN-NET",
    "dataset": "rov_annotation_review_v1",
    "total_images": len(review),
    "retained_candidates": 122,
    "uncertain_candidates": 20,
    "provisional_exclusions": 12,
    "recording_files": 4,
    "survey_groups": 1,
    "full_resolution_review_completed": False,
    "ground_truth_available": False,
    "expert_verified": False,
    "ai_inference_performed": False,
    "original_images_modified": False,
    "original_images_deleted": False
}

with open(
    OUTPUT / "review_metadata.json",
    "w"
) as f:

    json.dump(metadata, f, indent=4)

# ============================================================
# FINAL VERIFICATION
# ============================================================

for decision, folder in FOLDERS.items():

    count = len(
        list((OUTPUT / folder).glob("*.jpg"))
    )

    if count != EXPECTED[decision]:
        raise RuntimeError(
            f"Output count mismatch: {folder}"
        )

    print(f"{folder}: {count} images")

print("\n" + "=" * 70)
print("ANNOTATION REVIEW PREPARATION SUMMARY")
print("=" * 70)

print("Total images: 154")
print("Retained candidates: 122")
print("Uncertain candidates: 20")
print("Provisional exclusions: 12")
print("Source integrity: PASS")
print("Copied image integrity: PASS")
print("Original resolution preserved: YES")
print("Original images deleted: NO")
print("AI inference performed: NO")
print("Ground truth available: NO")

print(f"\nOutput directory: {OUTPUT}")

print("\nANNOTATION REVIEW PREPARATION FINISHED")
