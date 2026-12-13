
import hashlib
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone

import torch
import segmentation_models_pytorch as smp


# =========================================================
# OCEAN-NET V4B — MODEL LOCKING
# =========================================================

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "runs/seagrass_v4_v4b"
WEIGHTS = SOURCE / "best.pt"

OUTPUT = ROOT / "runs/seagrass_v4_locked"

MODEL_NAME = "OCEAN-NET V4B"
THRESHOLD = 0.70
INPUT_SIZE = 512
EVALUATION_SIZE = 640
EXPECTED_PARAMETERS = 24436369


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(path, data):
    with open(path, "w") as file:
        json.dump(data, file, indent=4)


print("=" * 65)
print("OCEAN-NET V4B — FINAL MODEL LOCKING")
print("=" * 65)


# =========================================================
# 1. VERIFY SOURCE FILES
# =========================================================

required_files = [
    "best.pt",
    "training_config.json",
    "experiment_summary.csv",
    "history.csv"
]

for filename in required_files:
    path = SOURCE / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    print(f"Source file verified: {filename}")

if OUTPUT.exists():
    raise FileExistsError(
        f"Locked directory already exists: {OUTPUT}"
    )


# =========================================================
# 2. VERIFY MODEL ARCHITECTURE
# =========================================================

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1
)

state_dict = torch.load(
    WEIGHTS,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict, strict=True)
model.eval()

parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

if parameters != EXPECTED_PARAMETERS:
    raise RuntimeError("Unexpected parameter count")

with torch.inference_mode():
    dummy = torch.zeros(
        1, 3, INPUT_SIZE, INPUT_SIZE
    )

    prediction = model(dummy)

expected_shape = (
    1, 1, INPUT_SIZE, INPUT_SIZE
)

if tuple(prediction.shape) != expected_shape:
    raise RuntimeError("Unexpected output shape")

if not torch.isfinite(prediction).all():
    raise RuntimeError("Non-finite model output")

print("\nArchitecture verification: PASS")
print(f"Parameters: {parameters:,}")
print(f"Output shape: {tuple(prediction.shape)}")


# =========================================================
# 3. VERIFY CHECKPOINT INTEGRITY
# =========================================================

import csv

original_hash = sha256_file(WEIGHTS)

with open(SOURCE / "experiment_summary.csv", newline="") as file:
    rows = list(csv.DictReader(file))

if len(rows) != 1:
    raise RuntimeError("Unexpected experiment summary")

summary = rows[0]

if summary["experiment"] != "V4B":
    raise RuntimeError("Incorrect experiment")

if original_hash != summary["best_weights_sha256"]:
    raise RuntimeError("Training checkpoint checksum mismatch")

print("\nTraining checkpoint integrity: PASS")
print(f"SHA-256: {original_hash}")


# =========================================================
# 4. CREATE LOCKED DIRECTORY
# =========================================================

OUTPUT.mkdir(parents=True, exist_ok=False)

for filename in required_files:
    shutil.copy2(
        SOURCE / filename,
        OUTPUT / filename
    )

locked_weights = OUTPUT / "best.pt"
locked_hash = sha256_file(locked_weights)

if original_hash != locked_hash:
    raise RuntimeError("Copied weights checksum mismatch")

print("\nLocked weights integrity: PASS")


# =========================================================
# 5. LOCK MODEL CONFIGURATION
# =========================================================

config = {
    "project": "OCEAN-NET",
    "model_name": MODEL_NAME,
    "version": "V4B",

    "status": "LOCKED_DEVELOPMENT_MODEL",

    "locked_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "architecture": "Unet",
    "encoder": "resnet34",

    "training_encoder_weights": "imagenet",

    "input_channels": 3,
    "output_classes": 1,

    "input_size": INPUT_SIZE,
    "evaluation_size": EVALUATION_SIZE,

    "parameters": parameters,

    "threshold": THRESHOLD,
    "threshold_operator": ">",

    "activation": "sigmoid",

    "normalization": {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225]
    },

    "preprocessing": {
        "color_conversion": "BGR_to_RGB",
        "image_resize": "bilinear",
        "resize_sequence": [640, 512],
        "probability_resize": "bilinear",
        "probability_resize_before_threshold": True,
        "reference_mask_resize": "nearest",
        "roi_mask_resize": "nearest"
    },

    "roi_method": "manual_ground_truth_survey_roi",

    "coverage_definition":
        "predicted_seagrass_pixels_inside_roi "
        "/ total_roi_pixels * 100",

    "training": {
        "seed": 42,
        "training_images": 52,
        "training_sessions": 27,
        "validation_images": 8,
        "validation_sessions": 7,
        "best_epoch": int(summary["best_epoch"]),
        "checkpoint_selection": "minimum_validation_loss",
        "loss": "ROI_masked_BCE_plus_Dice"
    },

    "selection": {
        "primary_metric": "coverage_mae_pp",
        "secondary_metric": "global_iou",
        "threshold_selected_on_validation": True,
        "threshold_search_range": [0.10, 0.90],
        "threshold_search_step": 0.05
    },

    "validation_metrics_rounded": {
        "coverage_mae_pp": 1.3546,
        "coverage_rmse_pp": 2.0744,
        "global_iou": 0.3915,
        "global_dice": 0.5627,
        "positive_mean_iou": 0.3077,
        "mae_reduction_vs_empty_baseline_percent": 88.35
    },

    "validation_metrics_source":
        "STEP 80 development analysis; rounded values",

    "weights_filename": "best.pt",
    "weights_sha256": locked_hash,

    "independent_test_available": False,
    "independent_test_evaluated": False,

    "historical_reserved_test_is_independent": False,

    "annotation_status": "provisionally_curated",

    "test_protocol": {
        "allow_retraining": False,
        "allow_threshold_tuning": False,
        "allow_checkpoint_selection": False,
        "allow_postprocessing_tuning": False,
        "allow_exclusion_based_on_model_error": False,
        "minimum_pixel_filtering": False,
        "require_new_recording_sessions": True,
        "require_session_overlap_audit": True
    }
}

save_json(
    OUTPUT / "model_config.json",
    config
)


# =========================================================
# 6. SAVE EVALUATION PROTOCOL
# =========================================================

protocol = """
OCEAN-NET V4B
LOCKED INDEPENDENT EVALUATION PROTOCOL

1. MODEL

Architecture: U-Net with ResNet34 encoder
Checkpoint: best.pt
Threshold: strictly greater than 0.70
Input resolution: 512 x 512
Evaluation resolution: 640 x 640

2. DATA REQUIREMENTS

Independent test images must originate from new
recording sessions not used in previous development.

The historical V2 reserved test is not considered
a fresh independent test for V4B.

Audit session overlap, duplicate frames and image hashes.

Reference annotations must be completed before
inspecting model predictions.

3. INFERENCE

Resize original image to 640 x 640.
Resize model input to 512 x 512.
Convert BGR to RGB.
Apply ImageNet normalization.
Generate logits and sigmoid probabilities.
Resize probabilities to 640 x 640 using bilinear
interpolation before thresholding.

Apply the locked threshold of 0.70.
Restrict predictions to the manual reference ROI.

No minimum pixel filtering.

4. EVALUATION METRICS

Coverage MAE in percentage points.
Coverage RMSE in percentage points.
Coverage bias.
Maximum absolute coverage error.

Global IoU.
Global Dice.
Positive-image mean IoU.
Positive-image mean Dice.
Pixel precision and recall.

Empty-image false-positive count.
Empty-image false-positive pixel magnitude.

Empty-mask baseline MAE.
Session-weighted coverage MAE.

5. PROHIBITED MODIFICATIONS

No retraining.
No threshold adjustment.
No checkpoint replacement.
No postprocessing optimization.
No exclusion based on prediction error.

6. LIMITATIONS

Development validation results are not independent
generalization estimates.

Reference annotations are provisionally curated
and are not necessarily expert-verified.

Manual ROI evaluation does not establish automatic
ROI detection performance.

Image-plane seagrass coverage is not equivalent
to calibrated physical area or carbon stock.

Any future model modification requires a new
version and a separate evaluation protocol.
"""

(OUTPUT / "evaluation_protocol.txt").write_text(
    protocol.strip(),
    encoding="utf-8"
)


# =========================================================
# 7. GENERATE LOCK MANIFEST
# =========================================================

manifest = {}

for path in sorted(OUTPUT.iterdir()):
    if path.is_file():
        manifest[path.name] = {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size
        }

save_json(
    OUTPUT / "lock_manifest.json",
    manifest
)


# =========================================================
# 8. FINAL REPORT
# =========================================================

print("\n" + "=" * 65)
print("MODEL LOCK COMPLETED")
print("=" * 65)

print(f"Model: {MODEL_NAME}")
print("Architecture: U-Net + ResNet34")
print(f"Parameters: {parameters:,}")
print(f"Input size: {INPUT_SIZE}")
print(f"Evaluation size: {EVALUATION_SIZE}")
print(f"Locked threshold: {THRESHOLD:.2f}")

print("\n===== DEVELOPMENT VALIDATION =====")

print("Coverage MAE: 1.3546 pp")
print("Coverage RMSE: 2.0744 pp")
print("Global IoU: 39.15%")
print("Global Dice: 56.27%")
print("MAE reduction vs empty baseline: 88.35%")

print("\n===== INTEGRITY CHECKS =====")

print("Architecture: PASS")
print("Parameter count: PASS")
print("Inference shape: PASS")
print("Training checkpoint checksum: PASS")
print("Locked checkpoint checksum: PASS")
print("Original model preserved: YES")
print("Retraining performed: NO")
print("Historical test loaded: NO")
print("Independent test evaluated: NO")

print("\n===== SAVED FILES =====")

for path in sorted(OUTPUT.iterdir()):
    print(path.name)

print(f"\nOutput directory: {OUTPUT}")
print(f"Weights SHA-256: {locked_hash}")

print("\nSTATUS: LOCKED — INDEPENDENT TEST PENDING")
