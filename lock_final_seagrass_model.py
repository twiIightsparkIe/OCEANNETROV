
from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import shutil
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT
    / "runs/seagrass_unet_v2/best.pt"
)

DIAGNOSTICS = (
    ROOT
    / "runs/unet_v3c_diagnostics"
    / "final_candidates.csv"
)

OUTPUT = (
    ROOT
    / "runs/seagrass_final_locked"
)

if OUTPUT.exists():
    raise RuntimeError(
        f"Locked model already exists: {OUTPUT}"
    )

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

if not DIAGNOSTICS.exists():
    raise FileNotFoundError(DIAGNOSTICS)

# ==========================================
# VERIFY VALIDATION WINNER
# ==========================================

results = pd.read_csv(DIAGNOSTICS)

ranking = results.sort_values(
    ["mae", "global_iou"],
    ascending=[True, False]
)

winner = ranking.iloc[0]

assert winner["model"] == "V2_best", (
    "Unexpected validation winner"
)

assert abs(
    float(winner["threshold"]) - 0.70
) < 1e-8, (
    "Unexpected selected threshold"
)

# ==========================================
# LOCK MODEL WEIGHTS
# ==========================================

OUTPUT.mkdir(
    parents=True,
    exist_ok=False
)

FINAL_WEIGHTS = OUTPUT / "best.pt"

shutil.copy2(
    SOURCE,
    FINAL_WEIGHTS
)

# ==========================================
# SHA-256 MODEL CHECKSUM
# ==========================================

def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            sha256.update(block)

    return sha256.hexdigest()


source_hash = calculate_sha256(SOURCE)

final_hash = calculate_sha256(
    FINAL_WEIGHTS
)

assert source_hash == final_hash, (
    "Copied model checksum mismatch"
)

# ==========================================
# FINAL MODEL CONFIGURATION
# ==========================================

configuration = {
    "project": "OCEAN-NET",

    "model_name": (
        "ROI-Aware Seagrass U-Net V2"
    ),

    "model_status": "LOCKED",

    "locked_at_utc": (
        datetime.now(timezone.utc).isoformat()
    ),

    "architecture": "Unet",
    "encoder": "resnet34",
    "encoder_pretraining": "imagenet",

    "input_channels": 3,
    "output_classes": 1,

    "input_resolution": 512,
    "evaluation_resolution": 640,

    "probability_threshold": 0.70,
    "threshold_operator": ">",

    "normalization_mean": [
        0.485, 0.456, 0.406
    ],

    "normalization_std": [
        0.229, 0.224, 0.225
    ],

    "probability_resize": (
        "bilinear_before_threshold"
    ),

    "evaluation_preprocessing": (
        "resize_original_to_640_then_to_512"
    ),

    "roi_method": (
        "manual_ground_truth_survey_roi"
    ),

    "loss_function": (
        "ROI-aware BCE + Dice"
    ),

    "optimizer": "AdamW",
    "learning_rate": 0.0001,
    "weight_decay": 0.0001,

    "batch_size": 2,
    "maximum_epochs": 80,
    "early_stopping_patience": 15,

    "best_epoch": 44,
    "seed": 42,

    "parameters": int(
        winner["parameters"]
    ),

    "training_images": 34,
    "validation_images": 8,
    "reserved_test_images": 8,

    "model_selection_metric": (
        "minimum_validation_coverage_mae"
    ),

    "checkpoint_selection_metric": (
        "minimum_validation_loss"
    ),

    "validation_metrics": {

        "coverage_mae_pp": float(
            winner["mae"]
        ),

        "coverage_rmse_pp": float(
            winner["rmse"]
        ),

        "coverage_bias_pp": float(
            winner["bias"]
        ),

        "mean_iou": float(
            winner["mean_iou"]
        ),

        "mean_dice": float(
            winner["mean_dice"]
        ),

        "global_iou": float(
            winner["global_iou"]
        ),

        "global_dice": float(
            winner["global_dice"]
        ),

        "pixel_precision": float(
            winner["pixel_precision"]
        ),

        "pixel_recall": float(
            winner["pixel_recall"]
        ),

        "mae_reduction_percent": float(
            winner["mae_reduction_percent"]
        )
    },

    "computational_metrics": {

        "mean_latency_ms": float(
            winner["mean_latency_ms"]
        ),

        "estimated_model_fps": float(
            winner["estimated_model_fps"]
        )
    },

    "weights_file": "best.pt",

    "weights_sha256": final_hash,

    "reserved_test_evaluated": False,

    "test_protocol": {
        "threshold_optimization": False,
        "checkpoint_selection": False,
        "model_retraining": False,
        "postprocessing_tuning": False
    }
}

# ==========================================
# SAVE LOCKED CONFIGURATION
# ==========================================

CONFIG_PATH = OUTPUT / "model_config.json"

with open(CONFIG_PATH, "w") as file:

    json.dump(
        configuration,
        file,
        indent=4
    )

# Preserve model selection evidence

shutil.copy2(
    DIAGNOSTICS,
    OUTPUT / "validation_candidates.csv"
)

# ==========================================
# SAVE EXPERIMENT PROTOCOL
# ==========================================

protocol = """
OCEAN-NET FINAL MODEL EVALUATION PROTOCOL

Selected model:
ROI-Aware U-Net V2 with ResNet34 encoder.

Selection criterion:
Lowest validation coverage MAE among
best-loss checkpoints of four architectures
and training configurations.

Locked probability threshold:
0.70

Primary reserved test metric:
Coverage mean absolute error (percentage points).

Secondary metrics:
- Coverage RMSE
- Coverage bias
- Mean IoU
- Mean Dice
- Positive-image mean IoU
- Positive-image mean Dice
- Global IoU
- Global Dice
- Pixel precision
- Pixel recall
- Empty-image false positives

Evaluation:
Eight reserved images from recording sessions
excluded from U-Net training and validation.

Manual survey ROI masks will be used.

The evaluation measures segmentation and
image-plane coverage conditional on known ROI.

No model or threshold tuning is permitted
using the reserved test results.

The reserved test does not establish
geographic generalization or blue carbon
estimation accuracy.
"""

with open(
    OUTPUT / "evaluation_protocol.txt",
    "w"
) as file:

    file.write(protocol.strip())

# ==========================================
# FINAL SUMMARY
# ==========================================

print("===== OCEAN-NET FINAL MODEL LOCK =====")

print("Selected model: U-Net V2")
print("Architecture: U-Net ResNet34")
print("Input resolution: 512")
print("Evaluation resolution: 640")
print("Locked threshold: 0.70")
print("Best epoch: 44")

print(
    "Validation MAE:",
    f"{winner['mae']:.4f} pp"
)

print(
    "Validation global IoU:",
    f"{winner['global_iou']:.4f}"
)

print(
    "Validation global Dice:",
    f"{winner['global_dice']:.4f}"
)

print("\n===== MODEL INTEGRITY =====")

print("Source SHA-256:", source_hash)
print("Locked SHA-256:", final_hash)
print("Checksum verification: PASS")

print("\n===== SAVED ARTIFACTS =====")

print("Weights:", FINAL_WEIGHTS)
print("Configuration:", CONFIG_PATH)
print("Selection evidence:",
      OUTPUT / "validation_candidates.csv")
print("Evaluation protocol:",
      OUTPUT / "evaluation_protocol.txt")

print("\nModel selection: LOCKED")
print("Probability threshold: LOCKED")
print("Evaluation protocol: LOCKED")
print("Reserved test: NOT LOADED")

print("\nFINAL MODEL READY FOR TESTING")
