
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "dataset/rov_field_frames_v1"
MANIFEST = DATASET / "frame_manifest.csv"
IMAGES = DATASET / "images"

OUTPUT = ROOT / "runs/rov_field_review_v1"

if OUTPUT.exists():
    raise RuntimeError(
        f"Output already exists: {OUTPUT}"
    )

df = pd.read_csv(MANIFEST)

expected_counts = {
    "5252f774": 57,
    "3ec8740b": 43,
    "dc34f18a": 45,
    "7774abc9": 9
}

actual_counts = (
    df.groupby("video_id")
    .size()
    .to_dict()
)

if actual_counts != expected_counts:
    raise RuntimeError(
        f"Unexpected dataset counts: {actual_counts}"
    )

if df["sample_id"].duplicated().any():
    raise RuntimeError("Duplicate sample IDs.")

if df["image"].duplicated().any():
    raise RuntimeError("Duplicate image names.")


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


# ============================================================
# PRELIMINARY CONTACT SHEET REVIEW
# ============================================================

exclude = {
    "5252f774": set(),

    "3ec8740b": {
        31, 32, 33, 34, 38, 40
    },

    "dc34f18a": {
        39
    },

    "7774abc9": {
        4, 5, 6, 7, 8
    }
}

uncertain = {
    "5252f774": set(),

    "3ec8740b": {
        28, 29, 30,
        35, 36, 37,
        39, 41, 42
    },

    "dc34f18a": {
        34, 35, 36,
        38, 42, 43, 44
    },

    "7774abc9": {
        0, 1, 2, 3
    }
}

for video_id in expected_counts:

    if exclude[video_id] & uncertain[video_id]:
        raise RuntimeError(
            f"Conflicting decisions: {video_id}"
        )


def review_frame(row):

    video_id = row["video_id"]

    index = int(
        row["sample_id"].rsplit("_", 1)[1]
    )

    if index in exclude[video_id]:

        decision = "provisional_exclude"

        reason = (
            "Severe occlusion, glare, blur "
            "or insufficient visible seabed"
        )

    elif index in uncertain[video_id]:

        decision = "uncertain"

        reason = (
            "Full-resolution review required "
            "due to visibility or occlusion"
        )

    else:

        decision = "retain_for_review"

        reason = (
            "Potentially interpretable "
            "benthic habitat"
        )

    return pd.Series({
        "preliminary_decision": decision,
        "preliminary_reason": reason
    })


print("=" * 70)
print("OCEAN-NET — FIELD DATASET REVIEW")
print("=" * 70)

print(f"Input images: {len(df)}")

# ============================================================
# FILE INTEGRITY VERIFICATION
# ============================================================

for _, row in df.iterrows():

    image_path = IMAGES / row["image"]

    if not image_path.is_file():
        raise RuntimeError(
            f"Missing image: {image_path}"
        )

    actual_hash = sha256_file(image_path)

    if actual_hash != row["image_sha256"]:
        raise RuntimeError(
            f"Image hash mismatch: {image_path}"
        )

print("Image integrity: PASS")

# ============================================================
# APPLY PRELIMINARY DECISIONS
# ============================================================

decisions = df.apply(
    review_frame,
    axis=1
)

df = pd.concat(
    [df, decisions],
    axis=1
)

# All recordings are conservatively grouped
# into one survey based on user confirmation.

df["recording_session"] = (
    "ROV_SURVEY_20251203_01"
)

df["recording_date"] = "2025-12-03"

df["recording_location"] = "UNVERIFIED"

df["review_method"] = (
    "pre_inference_contact_sheet_screening"
)

df["habitat_type"] = (
    "reef_associated_candidate"
)

df["seagrass_present"] = "UNVERIFIED"
df["coral_present"] = "UNVERIFIED"

df["expert_verified"] = False
df["ground_truth_available"] = False
df["previous_model_exposure"] = "UNVERIFIED"

df["evaluation_eligible"] = "PENDING"

df["physical_calibration"] = "UNVERIFIED"

df["carbon_estimation_eligible"] = False

df["ai_predictions_inspected"] = False

df["full_resolution_review"] = "PENDING"

# ============================================================
# CREATE OUTPUT
# ============================================================

OUTPUT.mkdir(parents=True)

df.to_csv(
    OUTPUT / "field_review_manifest.csv",
    index=False
)

retained = df[
    df["preliminary_decision"]
    == "retain_for_review"
].copy()

uncertain_df = df[
    df["preliminary_decision"]
    == "uncertain"
].copy()

excluded = df[
    df["preliminary_decision"]
    == "provisional_exclude"
].copy()

retained.to_csv(
    OUTPUT / "retained_candidates.csv",
    index=False
)

uncertain_df.to_csv(
    OUTPUT / "uncertain_candidates.csv",
    index=False
)

excluded.to_csv(
    OUTPUT / "provisional_exclusions.csv",
    index=False
)

summary = pd.crosstab(
    df["video_id"],
    df["preliminary_decision"]
)

summary.to_csv(
    OUTPUT / "review_summary.csv"
)

metadata = {
    "project": "OCEAN-NET",
    "dataset": "rov_field_v1",
    "recording_date": "2025-12-03",
    "recording_location": "UNVERIFIED",
    "underwater_recordings": 4,
    "survey_groups": 1,
    "total_images": len(df),
    "retained_candidates": len(retained),
    "uncertain_candidates": len(uncertain_df),
    "provisional_exclusions": len(excluded),
    "ground_truth_available": False,
    "expert_verified": False,
    "independent_test_confirmed": False,
    "ai_inference_performed": False,
    "physical_calibration_verified": False,
    "carbon_estimation_eligible": False,
    "original_images_modified": False,
    "original_images_deleted": False
}

with open(
    OUTPUT / "field_review_metadata.json",
    "w"
) as f:

    json.dump(
        metadata,
        f,
        indent=4
    )

# ============================================================
# FINAL REPORT
# ============================================================

print("\nPRELIMINARY REVIEW SUMMARY")

print("-" * 70)

print(summary.to_string())

print("-" * 70)

print(f"Total images: {len(df)}")

print(
    f"Retained candidates: {len(retained)}"
)

print(
    f"Uncertain candidates: {len(uncertain_df)}"
)

print(
    f"Provisional exclusions: {len(excluded)}"
)

print(
    "Survey groups:",
    df["recording_session"].nunique()
)

print("Ground truth available: NO")
print("Expert verification: PENDING")
print("Independent test confirmed: NO")
print("AI inference performed: NO")
print("Original images deleted: NO")
print("Model weights modified: NO")

print(f"\nOutput directory: {OUTPUT}")

print("\nFIELD REVIEW FINISHED")
