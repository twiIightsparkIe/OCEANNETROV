
from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import time

import cv2
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

LOCKED = ROOT / "runs/seagrass_final_locked"

DATASET = ROOT / "dataset/seagrass_unet_v2/test"

OUTPUT = ROOT / "runs/seagrass_final_test"

CONFIG_PATH = LOCKED / "model_config.json"

if OUTPUT.exists():
    raise RuntimeError(
        f"Final test output already exists: {OUTPUT}. "
        "Do not overwrite the original test results."
    )

if not CONFIG_PATH.exists():
    raise FileNotFoundError(CONFIG_PATH)

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

WEIGHTS = LOCKED / config["weights_file"]

INPUT_SIZE = int(config["input_resolution"])

EVAL_SIZE = int(config["evaluation_resolution"])

THRESHOLD = float(config["probability_threshold"])

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# ==========================================
# VERIFY LOCKED CONFIGURATION
# ==========================================

assert config["model_status"] == "LOCKED"

assert config["architecture"] == "Unet"

assert config["encoder"] == "resnet34"

assert INPUT_SIZE == 512

assert EVAL_SIZE == 640

assert abs(THRESHOLD - 0.70) < 1e-8

assert config["threshold_operator"] == ">"

assert config["reserved_test_evaluated"] is False

assert config["evaluation_preprocessing"] == (
    "resize_original_to_640_then_to_512"
)

assert config["probability_resize"] == (
    "bilinear_before_threshold"
)

assert config["roi_method"] == (
    "manual_ground_truth_survey_roi"
)

assert config["normalization_mean"] == [
    0.485, 0.456, 0.406
]

assert config["normalization_std"] == [
    0.229, 0.224, 0.225
]

assert all(
    value is False
    for value in config["test_protocol"].values()
)

# ==========================================
# VERIFY WEIGHTS CHECKSUM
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


actual_hash = calculate_sha256(WEIGHTS)

expected_hash = config["weights_sha256"]

if actual_hash != expected_hash:

    raise RuntimeError(
        "Locked model checksum mismatch!"
    )

print("===== OCEAN-NET FINAL TEST =====")

print("Device:", DEVICE)

print("Architecture: U-Net ResNet34")

print("Input resolution:", INPUT_SIZE)

print("Evaluation resolution:", EVAL_SIZE)

print("Locked threshold:", THRESHOLD)

print("Model checksum: PASS")

print("Threshold optimization: DISABLED")

print("Checkpoint selection: DISABLED")

print("Model retraining: DISABLED")

# ==========================================
# LOAD RESERVED TEST DATASET
# ==========================================

image_paths = sorted(
    p for p in (DATASET / "images").iterdir()
    if p.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }
)

assert len(image_paths) == int(
    config["reserved_test_images"]
), "Unexpected reserved test image count"

mask_folder = DATASET / "seagrass_masks"

if not mask_folder.exists():

    mask_folder = DATASET / "masks"

samples = []

for path in image_paths:

    image = cv2.imread(str(path))

    mask = cv2.imread(
        str(mask_folder / f"{path.stem}.png"),
        cv2.IMREAD_GRAYSCALE
    )

    roi = cv2.imread(
        str(
            DATASET
            / "roi_masks"
            / f"{path.stem}.png"
        ),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None or mask is None or roi is None:

        raise RuntimeError(
            f"Cannot load sample: {path.name}"
        )

    if image.shape[:2] != mask.shape:

        raise RuntimeError(
            f"Image-mask mismatch: {path.name}"
        )

    if mask.shape != roi.shape:

        raise RuntimeError(
            f"ROI mismatch: {path.name}"
        )

    image = cv2.resize(
        image,
        (EVAL_SIZE, EVAL_SIZE)
    )

    mask = cv2.resize(
        mask,
        (EVAL_SIZE, EVAL_SIZE),
        interpolation=cv2.INTER_NEAREST
    ) > 0

    roi = cv2.resize(
        roi,
        (EVAL_SIZE, EVAL_SIZE),
        interpolation=cv2.INTER_NEAREST
    ) > 0

    if roi.sum() == 0:

        raise RuntimeError(
            f"Empty ROI: {path.name}"
        )

    mask = mask & roi

    samples.append({
        "name": path.name,
        "stem": path.stem,
        "image": image,
        "mask": mask,
        "roi": roi
    })

print("\n===== RESERVED TEST DATASET =====")

print("Test images:", len(samples))

print("ROI method: Manual survey ROI")

print("Evaluation: Locked configuration only")

# ==========================================
# LOAD FINAL MODEL
# ==========================================

model = smp.Unet(
    encoder_name=config["encoder"],
    encoder_weights=None,
    in_channels=config["input_channels"],
    classes=config["output_classes"]
).to(DEVICE)

state_dict = torch.load(
    WEIGHTS,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)

del state_dict

model.eval()

parameters = sum(
    p.numel()
    for p in model.parameters()
)

assert parameters == config["parameters"]

print("\n===== MODEL VERIFIED =====")

print("Parameters:", f"{parameters:,}")

print("Weights SHA-256:", actual_hash)

# ==========================================
# OUTPUT FOLDERS
# ==========================================

OUTPUT.mkdir(
    parents=True,
    exist_ok=False
)

VISUAL_OUTPUT = OUTPUT / "visual_comparison"

PREDICTION_OUTPUT = OUTPUT / "predicted_masks"

PROBABILITY_OUTPUT = OUTPUT / "probability_maps"

VISUAL_OUTPUT.mkdir()

PREDICTION_OUTPUT.mkdir()

PROBABILITY_OUTPUT.mkdir()

# Save exact configuration used for testing

with open(
    OUTPUT / "evaluation_config.json",
    "w"
) as file:

    json.dump(config, file, indent=4)

# ==========================================
# PREPROCESSING
# ==========================================

def preprocess(image):

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (INPUT_SIZE, INPUT_SIZE)
    )

    image = image.astype(np.float32) / 255.0

    mean = np.array(
        config["normalization_mean"],
        dtype=np.float32
    )

    std = np.array(
        config["normalization_std"],
        dtype=np.float32
    )

    image = (image - mean) / std

    tensor = torch.from_numpy(
        image.transpose(2, 0, 1).copy()
    ).float()

    return tensor.unsqueeze(0).to(DEVICE)


def synchronize_device():

    if DEVICE.type == "mps":

        torch.mps.synchronize()


# ==========================================
# EVALUATION METRICS
# ==========================================

def calculate_metrics(pred, gt, roi):

    pred = pred & roi

    gt = gt & roi

    tp = int(np.sum(pred & gt))

    fp = int(np.sum(pred & ~gt & roi))

    fn = int(np.sum(~pred & gt & roi))

    tn = int(np.sum(~pred & ~gt & roi))

    roi_pixels = int(roi.sum())

    gt_pixels = tp + fn

    pred_pixels = tp + fp

    gt_coverage = (
        100 * gt_pixels / roi_pixels
    )

    pred_coverage = (
        100 * pred_pixels / roi_pixels
    )

    error = pred_coverage - gt_coverage

    union = tp + fp + fn

    dice_denominator = (
        2 * tp + fp + fn
    )

    return {
        "roi_pixels": roi_pixels,

        "gt_pixels": gt_pixels,

        "pred_pixels": pred_pixels,

        "gt_coverage": gt_coverage,

        "pred_coverage": pred_coverage,

        "error": error,

        "absolute_error": abs(error),

        "iou": (
            tp / union
            if union > 0
            else np.nan
        ),

        "dice": (
            2 * tp / dice_denominator
            if dice_denominator > 0
            else np.nan
        ),

        "precision": (
            tp / (tp + fp)
            if tp + fp > 0
            else np.nan
        ),

        "recall": (
            tp / (tp + fn)
            if tp + fn > 0
            else np.nan
        ),

        "tp": tp,

        "fp": fp,

        "fn": fn,

        "tn": tn,

        "empty_false_positive": int(
            gt_pixels == 0 and pred_pixels > 0
        )
    }


# ==========================================
# VISUALIZATION
# ==========================================

def create_panel(
    image,
    title,
    roi=None,
    mask=None,
    color=None
):

    panel = image.copy()

    if mask is not None and color is not None:

        overlay = panel.copy()

        overlay[mask] = color

        panel = cv2.addWeighted(
            panel,
            0.40,
            overlay,
            0.60,
            0
        )

    if roi is not None:

        contours, _ = cv2.findContours(
            roi.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            panel,
            contours,
            -1,
            (0, 255, 0),
            2
        )

    header = np.zeros(
        (48, EVAL_SIZE, 3),
        dtype=np.uint8
    )

    cv2.putText(
        header,
        title,
        (12, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return np.vstack([header, panel])


def create_error_panel(
    image,
    pred,
    gt,
    roi
):

    overlay = image.copy()

    tp = pred & gt & roi

    fp = pred & ~gt & roi

    fn = ~pred & gt & roi

    overlay[tp] = (0, 255, 0)

    overlay[fp] = (0, 0, 255)

    overlay[fn] = (255, 0, 0)

    panel = cv2.addWeighted(
        image,
        0.35,
        overlay,
        0.65,
        0
    )

    return create_panel(
        panel,
        "Green TP / Red FP / Blue FN",
        roi=roi
    )


def save_image(path, image):

    if not cv2.imwrite(str(path), image):

        raise RuntimeError(
            f"Cannot save image: {path}"
        )


# ==========================================
# MODEL WARMUP
# ==========================================

with torch.inference_mode():

    warmup = torch.zeros(
        (1, 3, INPUT_SIZE, INPUT_SIZE),
        dtype=torch.float32,
        device=DEVICE
    )

    for _ in range(5):

        _ = model(warmup)

    synchronize_device()

del warmup

# ==========================================
# FINAL RESERVED TEST EVALUATION
# ==========================================

records = []

print("\n===== FINAL TEST STARTED =====")

with torch.inference_mode():

    for index, sample in enumerate(samples):

        image = sample["image"]

        gt = sample["mask"]

        roi = sample["roi"]

        tensor = preprocess(image)

        synchronize_device()

        start = time.perf_counter()

        logits = model(tensor)

        synchronize_device()

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        probabilities = (
            torch.sigmoid(logits)
            .squeeze()
            .cpu()
            .numpy()
        )

        probabilities = cv2.resize(
            probabilities,
            (EVAL_SIZE, EVAL_SIZE),
            interpolation=cv2.INTER_LINEAR
        )

        if not np.isfinite(probabilities).all():

            raise RuntimeError(
                "Non-finite model probabilities"
            )

        # Locked threshold: NO optimization

        pred = (
            probabilities > THRESHOLD
        ) & roi

        metrics = calculate_metrics(
            pred,
            gt,
            roi
        )

        records.append({
            "image_index": index,
            "image": sample["name"],
            "threshold": THRESHOLD,
            "latency_ms": elapsed_ms,
            **metrics
        })

        print(
            f"\nImage {index:02d}"
            f" | {sample['name']}"
        )

        print(
            f"  GT coverage: "
            f"{metrics['gt_coverage']:.2f}%"
        )

        print(
            f"  Predicted coverage: "
            f"{metrics['pred_coverage']:.2f}%"
        )

        print(
            f"  Error: "
            f"{metrics['error']:+.2f} pp"
        )

        print(
            f"  IoU: {metrics['iou']:.4f}"
            f" | Dice: {metrics['dice']:.4f}"
        )

        print(
            f"  Latency: {elapsed_ms:.2f} ms"
        )

        # Save binary prediction

        save_image(
            PREDICTION_OUTPUT
            / f"{sample['stem']}.png",

            pred.astype(np.uint8) * 255
        )

        # Save probabilities for reproducibility

        np.save(
            PROBABILITY_OUTPUT
            / f"{sample['stem']}.npy",

            probabilities.astype(np.float32)
        )

        # Create visual comparison

        original_panel = create_panel(
            image,
            "Original image"
        )

        gt_panel = create_panel(
            image,

            f"Ground truth: "
            f"{metrics['gt_coverage']:.2f}%",

            roi=roi,

            mask=gt,

            color=(180, 0, 220)
        )

        pred_panel = create_panel(
            image,

            f"Final U-Net: "
            f"{metrics['pred_coverage']:.2f}%",

            roi=roi,

            mask=pred,

            color=(0, 255, 255)
        )

        error_panel = create_error_panel(
            image,
            pred,
            gt,
            roi
        )

        top = np.hstack([
            original_panel,
            gt_panel
        ])

        bottom = np.hstack([
            pred_panel,
            error_panel
        ])

        comparison = np.vstack([
            top,
            bottom
        ])

        save_image(
            VISUAL_OUTPUT
            / f"comparison_{index:02d}.jpg",

            comparison
        )

# ==========================================
# SAVE PER-IMAGE RESULTS
# ==========================================

results = pd.DataFrame(records)

results.to_csv(
    OUTPUT / "per_image_results.csv",
    index=False
)

# ==========================================
# AGGREGATE TEST METRICS
# ==========================================

tp = int(results["tp"].sum())

fp = int(results["fp"].sum())

fn = int(results["fn"].sum())

tn = int(results["tn"].sum())

positive = results[
    results["gt_pixels"] > 0
]

empty = results[
    results["gt_pixels"] == 0
]

mae = float(
    results["absolute_error"].mean()
)

rmse = float(
    np.sqrt(
        np.mean(results["error"] ** 2)
    )
)

bias = float(
    results["error"].mean()
)

mean_iou = float(
    results["iou"].mean()
)

mean_dice = float(
    results["dice"].mean()
)

global_iou = (
    tp / (tp + fp + fn)
    if tp + fp + fn > 0
    else np.nan
)

global_dice = (
    2 * tp / (2 * tp + fp + fn)
    if 2 * tp + fp + fn > 0
    else np.nan
)

pixel_precision = (
    tp / (tp + fp)
    if tp + fp > 0
    else np.nan
)

pixel_recall = (
    tp / (tp + fn)
    if tp + fn > 0
    else np.nan
)

# ==========================================
# EMPTY MASK BASELINE
# ==========================================

empty_baseline_mae = float(
    results["gt_coverage"].mean()
)

empty_baseline_rmse = float(
    np.sqrt(
        np.mean(
            results["gt_coverage"] ** 2
        )
    )
)

mae_reduction = (
    100 * (1 - mae / empty_baseline_mae)
    if empty_baseline_mae > 0
    else np.nan
)

# ==========================================
# COMPUTATIONAL PERFORMANCE
# ==========================================

mean_latency = float(
    results["latency_ms"].mean()
)

median_latency = float(
    results["latency_ms"].median()
)

estimated_fps = (
    1000 / mean_latency
)

# ==========================================
# FINAL TEST SUMMARY
# ==========================================

summary = {
    "model": "ROI-Aware U-Net V2",

    "architecture": "Unet",

    "encoder": "resnet34",

    "input_resolution": INPUT_SIZE,

    "evaluation_resolution": EVAL_SIZE,

    "threshold": THRESHOLD,

    "test_images": len(results),

    "positive_images": len(positive),

    "empty_images": len(empty),

    "mean_gt_coverage": float(
        results["gt_coverage"].mean()
    ),

    "mean_pred_coverage": float(
        results["pred_coverage"].mean()
    ),

    "coverage_mae_pp": mae,

    "coverage_rmse_pp": rmse,

    "coverage_bias_pp": bias,

    "maximum_absolute_error_pp": float(
        results["absolute_error"].max()
    ),

    "mean_iou": mean_iou,

    "mean_dice": mean_dice,

    "positive_mean_iou": float(
        positive["iou"].mean()
    ),

    "positive_mean_dice": float(
        positive["dice"].mean()
    ),

    "global_iou": global_iou,

    "global_dice": global_dice,

    "pixel_precision": pixel_precision,

    "pixel_recall": pixel_recall,

    "empty_false_positives": int(
        results["empty_false_positive"].sum()
    ),

    "empty_baseline_mae_pp": (
        empty_baseline_mae
    ),

    "empty_baseline_rmse_pp": (
        empty_baseline_rmse
    ),

    "mae_reduction_percent": mae_reduction,

    "total_tp": tp,

    "total_fp": fp,

    "total_fn": fn,

    "total_tn": tn,

    "parameters": parameters,

    "mean_latency_ms": mean_latency,

    "median_latency_ms": median_latency,

    "estimated_model_fps": estimated_fps
}

pd.DataFrame([summary]).to_csv(
    OUTPUT / "final_test_summary.csv",
    index=False
)

# ==========================================
# VALIDATION VS RESERVED TEST
# ==========================================

validation = config["validation_metrics"]

comparison_metrics = [
    "coverage_mae_pp",
    "coverage_rmse_pp",
    "coverage_bias_pp",
    "mean_iou",
    "mean_dice",
    "global_iou",
    "global_dice",
    "pixel_precision",
    "pixel_recall",
    "mae_reduction_percent"
]

comparison_records = []

for metric in comparison_metrics:

    validation_value = float(
        validation[metric]
    )

    test_value = float(
        summary[metric]
    )

    comparison_records.append({
        "metric": metric,

        "validation": validation_value,

        "reserved_test": test_value,

        "difference": (
            test_value - validation_value
        )
    })

comparison_df = pd.DataFrame(
    comparison_records
)

comparison_df.to_csv(
    OUTPUT / "validation_vs_test.csv",
    index=False
)

# ==========================================
# PRINT RESULTS
# ==========================================

print("\n===== PER-IMAGE COVERAGE RESULTS =====")

print(
    results[
        [
            "image_index",
            "gt_coverage",
            "pred_coverage",
            "error",
            "absolute_error",
            "iou",
            "dice"
        ]
    ].round(4).to_string(index=False)
)

print("\n===== COVERAGE PERFORMANCE =====")

print(
    f"Mean ground truth coverage: "
    f"{summary['mean_gt_coverage']:.4f}%"
)

print(
    f"Mean predicted coverage: "
    f"{summary['mean_pred_coverage']:.4f}%"
)

print(f"Coverage MAE: {mae:.4f} pp")

print(f"Coverage RMSE: {rmse:.4f} pp")

print(f"Coverage bias: {bias:+.4f} pp")

print(
    f"Maximum absolute error: "
    f"{summary['maximum_absolute_error_pp']:.4f} pp"
)

print("\n===== SEGMENTATION PERFORMANCE =====")

print(f"Mean IoU: {mean_iou:.4f}")

print(f"Mean Dice: {mean_dice:.4f}")

print(
    f"Positive-image mean IoU: "
    f"{summary['positive_mean_iou']:.4f}"
)

print(
    f"Positive-image mean Dice: "
    f"{summary['positive_mean_dice']:.4f}"
)

print(f"Global IoU: {global_iou:.4f}")

print(f"Global Dice: {global_dice:.4f}")

print(
    f"Pixel precision: {pixel_precision:.4f}"
)

print(
    f"Pixel recall: {pixel_recall:.4f}"
)

print("\n===== BACKGROUND REJECTION =====")

print("Positive test images:", len(positive))

print("Empty test images:", len(empty))

print(
    "Empty false positives:",
    summary["empty_false_positives"]
)

print("\n===== BASELINE COMPARISON =====")

print(
    f"Empty mask baseline MAE: "
    f"{empty_baseline_mae:.4f} pp"
)

print(
    f"Final model MAE: {mae:.4f} pp"
)

print(
    f"MAE reduction vs empty baseline: "
    f"{mae_reduction:.2f}%"
)

print("\n===== COMPUTATIONAL PERFORMANCE =====")

print("Parameters:", f"{parameters:,}")

print(
    f"Mean model latency: "
    f"{mean_latency:.2f} ms"
)

print(
    f"Median model latency: "
    f"{median_latency:.2f} ms"
)

print(
    f"Estimated model FPS: "
    f"{estimated_fps:.2f}"
)

print("\n===== VALIDATION VS RESERVED TEST =====")

print(
    comparison_df.round(4).to_string(
        index=False
    )
)

# ==========================================
# RECORD TEST COMPLETION
# ==========================================

assert calculate_sha256(WEIGHTS) == expected_hash

receipt = {
    "status": "RESERVED_TEST_COMPLETED",

    "completed_at_utc": (
        datetime.now(timezone.utc).isoformat()
    ),

    "weights_sha256": actual_hash,

    "configuration_sha256": (
        calculate_sha256(CONFIG_PATH)
    ),

    "threshold": THRESHOLD,

    "test_images": len(results),

    "threshold_optimization_performed": False,

    "checkpoint_selection_performed": False,

    "model_retraining_performed": False,

    "postprocessing_tuning_performed": False
}

with open(
    OUTPUT / "test_completion_receipt.json",
    "w"
) as file:

    json.dump(receipt, file, indent=4)

print("\n===== FINAL TEST COMPLETE =====")

print("Model integrity: PASS")

print("Locked threshold unchanged: PASS")

print("Test protocol compliance: PASS")

print("Results:", OUTPUT)

print("Visual comparisons:", VISUAL_OUTPUT)

print("Predicted masks:", PREDICTION_OUTPUT)

print("\nRESERVED TEST EVALUATION COMPLETED")

print(
    "Do not tune the model using these results."
)
