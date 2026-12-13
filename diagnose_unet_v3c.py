
from pathlib import Path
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

DATASET = ROOT / "dataset/seagrass_unet_v2/valid"
OUTPUT = ROOT / "runs/unet_v3c_diagnostics"

OUTPUT.mkdir(parents=True, exist_ok=True)

VISUAL_OUTPUT = OUTPUT / "visual_comparison"
VISUAL_OUTPUT.mkdir(exist_ok=True)

EVAL_SIZE = 640

THRESHOLDS = np.round(
    np.arange(0.10, 0.91, 0.05),
    2
)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

MODELS = {
    "V2_best": {
        "weights": ROOT / "runs/seagrass_unet_v2/best.pt",
        "size": 512,
        "architecture": "Unet"
    },
    "V2_last": {
        "weights": ROOT / "runs/seagrass_unet_v2/last.pt",
        "size": 512,
        "architecture": "Unet"
    },
    "V3A_best": {
        "weights": ROOT / "runs/seagrass_unet_v3a/best.pt",
        "size": 640,
        "architecture": "Unet"
    },
    "V3A_last": {
        "weights": ROOT / "runs/seagrass_unet_v3a/last.pt",
        "size": 640,
        "architecture": "Unet"
    },
    "V3B_best": {
        "weights": ROOT / "runs/seagrass_unet_v3b/best.pt",
        "size": 512,
        "architecture": "Unet"
    },
    "V3B_last": {
        "weights": ROOT / "runs/seagrass_unet_v3b/last.pt",
        "size": 512,
        "architecture": "Unet"
    },
    "V3C_best": {
        "weights": ROOT / "runs/seagrass_unet_v3c/best.pt",
        "size": 512,
        "architecture": "UnetPlusPlus"
    },
    "V3C_last": {
        "weights": ROOT / "runs/seagrass_unet_v3c/last.pt",
        "size": 512,
        "architecture": "UnetPlusPlus"
    }
}

print("===== OCEAN-NET V3-C DIAGNOSTICS =====")
print("Device:", DEVICE)
print("Evaluation resolution:", EVAL_SIZE)
print("Dataset: Validation only")
print("Reserved test: NOT LOADED")

# ==========================================
# LOAD VALIDATION DATASET
# ==========================================

image_paths = sorted(
    p for p in (DATASET / "images").iterdir()
    if p.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }
)

assert len(image_paths) == 8, (
    "Unexpected validation image count"
)

print("Validation images:", len(image_paths))

mask_folder = DATASET / "masks"

if not mask_folder.exists():
    mask_folder = DATASET / "seagrass_masks"

samples = []

for path in image_paths:

    image = cv2.imread(str(path))

    mask = cv2.imread(
        str(mask_folder / f"{path.stem}.png"),
        cv2.IMREAD_GRAYSCALE
    )

    roi = cv2.imread(
        str(DATASET / "roi_masks" / f"{path.stem}.png"),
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
        "image": image,
        "mask": mask,
        "roi": roi,
        "coverage": 100 * mask.sum() / roi.sum()
    })

# ==========================================
# PREPROCESSING
# ==========================================

def preprocess(image, size):

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (size, size)
    )

    image = image.astype(np.float32) / 255.0

    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    )

    std = np.array(
        [0.229, 0.224, 0.225],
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
# MODEL INFERENCE
# ==========================================

probability_maps = {}
complexity_records = []

for model_name, config in MODELS.items():

    print(f"\n===== MODEL: {model_name} =====")
    print("Architecture:", config["architecture"])
    print("Input resolution:", config["size"])

    if not config["weights"].exists():
        raise FileNotFoundError(
            config["weights"]
        )

    if config["architecture"] == "UnetPlusPlus":

        model = smp.UnetPlusPlus(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1
        ).to(DEVICE)

    else:

        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1
        ).to(DEVICE)

    state_dict = torch.load(
        config["weights"],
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

    print(
        "Total parameters:",
        f"{parameters:,}"
    )

    probability_maps[model_name] = []

    inference_times = []

    with torch.no_grad():

        # Warm-up before measuring latency

        warmup = preprocess(
            samples[0]["image"],
            config["size"]
        )

        for _ in range(5):
            _ = model(warmup)

        synchronize_device()

        # Evaluate all validation images

        for index, sample in enumerate(samples):

            tensor = preprocess(
                sample["image"],
                config["size"]
            )

            synchronize_device()

            start = time.perf_counter()

            logits = model(tensor)

            synchronize_device()

            elapsed = (
                time.perf_counter() - start
            )

            inference_times.append(
                elapsed * 1000
            )

            probabilities = (
                torch.sigmoid(logits)
                .squeeze()
                .cpu()
                .numpy()
            )

            # Common evaluation resolution

            probabilities = cv2.resize(
                probabilities,
                (EVAL_SIZE, EVAL_SIZE),
                interpolation=cv2.INTER_LINEAR
            )

            probability_maps[model_name].append(
                probabilities
            )

            print(
                f"Image {index:02d}: PASS | "
                f"{elapsed * 1000:.2f} ms"
            )

    mean_latency = float(
        np.mean(inference_times)
    )

    median_latency = float(
        np.median(inference_times)
    )

    complexity_records.append({
        "model": model_name,
        "architecture": config["architecture"],
        "input_size": config["size"],
        "parameters": parameters,
        "weights_size_mb": (
            config["weights"].stat().st_size
            / (1024 ** 2)
        ),
        "mean_latency_ms": mean_latency,
        "median_latency_ms": median_latency,
        "estimated_model_fps": (
            1000 / mean_latency
        )
    })

    print(
        "Mean model latency:",
        f"{mean_latency:.2f} ms"
    )

    del model, warmup, tensor, logits

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

complexity = pd.DataFrame(
    complexity_records
)

complexity.to_csv(
    OUTPUT / "model_complexity.csv",
    index=False
)

# ==========================================
# EVALUATION METRICS
# ==========================================

def calculate_metrics(pred, gt, roi):

    pred = pred & roi
    gt = gt & roi

    tp = int(np.sum(pred & gt))

    fp = int(
        np.sum(pred & ~gt & roi)
    )

    fn = int(
        np.sum(~pred & gt & roi)
    )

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

    iou = (
        tp / union
        if union > 0
        else np.nan
    )

    dice = (
        2 * tp / dice_denominator
        if dice_denominator > 0
        else np.nan
    )

    return {
        "gt_coverage": gt_coverage,
        "pred_coverage": pred_coverage,
        "error": error,
        "absolute_error": abs(error),
        "iou": iou,
        "dice": dice,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_pixels": gt_pixels,
        "pred_pixels": pred_pixels,
        "empty_false_positive": int(
            gt_pixels == 0 and pred_pixels > 0
        )
    }


# ==========================================
# THRESHOLD SWEEP
# ==========================================

records = []

for model_name in MODELS:

    for threshold in THRESHOLDS:

        for index, sample in enumerate(samples):

            probabilities = probability_maps[
                model_name
            ][index]

            pred = (
                probabilities > threshold
            ) & sample["roi"]

            metrics = calculate_metrics(
                pred,
                sample["mask"],
                sample["roi"]
            )

            records.append({
                "model": model_name,
                "threshold": float(threshold),
                "image_index": index,
                "image": sample["name"],
                **metrics
            })

details = pd.DataFrame(records)

details.to_csv(
    OUTPUT / "per_image_results.csv",
    index=False
)

# ==========================================
# AGGREGATE METRICS
# ==========================================

summary_records = []

for (model_name, threshold), group in details.groupby(
    ["model", "threshold"],
    sort=False
):

    tp = group["tp"].sum()
    fp = group["fp"].sum()
    fn = group["fn"].sum()

    positive = group[
        group["gt_pixels"] > 0
    ]

    summary_records.append({
        "model": model_name,
        "threshold": threshold,

        "mae": group["absolute_error"].mean(),

        "rmse": np.sqrt(
            np.mean(group["error"] ** 2)
        ),

        "bias": group["error"].mean(),

        "mean_iou": group["iou"].mean(),

        "mean_dice": group["dice"].mean(),

        "positive_mean_iou": (
            positive["iou"].mean()
        ),

        "positive_mean_dice": (
            positive["dice"].mean()
        ),

        "global_iou": (
            tp / (tp + fp + fn)
            if tp + fp + fn > 0
            else np.nan
        ),

        "global_dice": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn > 0
            else np.nan
        ),

        "pixel_precision": (
            tp / (tp + fp)
            if tp + fp > 0
            else np.nan
        ),

        "pixel_recall": (
            tp / (tp + fn)
            if tp + fn > 0
            else np.nan
        ),

        "empty_false_positives": int(
            group["empty_false_positive"].sum()
        )
    })

summary = pd.DataFrame(
    summary_records
)

summary.to_csv(
    OUTPUT / "threshold_summary.csv",
    index=False
)

# ==========================================
# EMPTY MASK BASELINE
# ==========================================

empty_mae = float(
    np.mean([
        sample["coverage"]
        for sample in samples
    ])
)

print("\n===== EMPTY MASK BASELINE =====")

print(
    f"Coverage MAE: {empty_mae:.4f} pp"
)

# ==========================================
# DEFAULT THRESHOLD
# ==========================================

default = summary[
    np.isclose(
        summary["threshold"],
        0.50
    )
]

print("\n===== DEFAULT THRESHOLD: 0.50 =====")

print(
    default.round(4).to_string(
        index=False
    )
)

# ==========================================
# COVERAGE OPTIMIZATION
# ==========================================

best_coverage = summary.loc[
    summary.groupby(
        "model",
        sort=False
    )["mae"].idxmin()
].copy()

print("\n===== LOWEST MAE PER MODEL =====")

print(
    best_coverage.round(4).to_string(
        index=False
    )
)

best_coverage.to_csv(
    OUTPUT / "best_coverage_thresholds.csv",
    index=False
)

# ==========================================
# SEGMENTATION OPTIMIZATION
# ==========================================

best_segmentation = summary.loc[
    summary.groupby(
        "model",
        sort=False
    )["global_iou"].idxmax()
].copy()

print("\n===== HIGHEST GLOBAL IoU PER MODEL =====")

print(
    best_segmentation.round(4).to_string(
        index=False
    )
)

best_segmentation.to_csv(
    OUTPUT / "best_segmentation_thresholds.csv",
    index=False
)

# ==========================================
# PRIMARY ABLATION CANDIDATES
# ==========================================

# Preserve previous best-checkpoint protocol

candidate_names = [
    "V2_best",
    "V3A_best",
    "V3B_best",
    "V3C_best"
]

candidates = best_coverage[
    best_coverage["model"].isin(
        candidate_names
    )
].copy()

candidates["mae_reduction_percent"] = (
    100 * (
        1 - candidates["mae"] / empty_mae
    )
)

candidates = candidates.merge(
    complexity,
    on="model",
    how="left"
)

candidates.to_csv(
    OUTPUT / "final_candidates.csv",
    index=False
)

print("\n===== COVERAGE CANDIDATES =====")

print(
    candidates.round(4).to_string(
        index=False
    )
)

# ==========================================
# FINAL COMPARISON
# ==========================================

selected_thresholds = {}

print("\n===== FINAL COMPARISON =====")

for _, row in candidates.iterrows():

    name = row["model"]

    threshold = float(
        row["threshold"]
    )

    selected_thresholds[name] = threshold

    print(f"\nModel: {name}")

    print(
        f"Threshold: {threshold:.2f}"
    )

    print(
        f"Coverage MAE: {row['mae']:.4f} pp"
    )

    print(
        f"Coverage RMSE: {row['rmse']:.4f} pp"
    )

    print(
        f"Coverage bias: {row['bias']:+.4f} pp"
    )

    print(
        f"Mean IoU: {row['mean_iou']:.4f}"
    )

    print(
        f"Global IoU: {row['global_iou']:.4f}"
    )

    print(
        f"Global Dice: {row['global_dice']:.4f}"
    )

    print(
        f"Pixel precision: {row['pixel_precision']:.4f}"
    )

    print(
        f"Pixel recall: {row['pixel_recall']:.4f}"
    )

    print(
        "Empty false positives:",
        int(row["empty_false_positives"])
    )

    print(
        "MAE reduction vs empty baseline:",
        f"{row['mae_reduction_percent']:.2f}%"
    )

    print(
        "Parameters:",
        f"{int(row['parameters']):,}"
    )

    print(
        "Mean model latency:",
        f"{row['mean_latency_ms']:.2f} ms"
    )

    print(
        "Estimated model FPS:",
        f"{row['estimated_model_fps']:.2f}"
    )

# ==========================================
# MODEL RANKINGS
# ==========================================

ranking = candidates.sort_values(
    ["mae", "global_iou"],
    ascending=[True, False]
)

ranking.to_csv(
    OUTPUT / "coverage_ranking.csv",
    index=False
)

print("\n===== COVERAGE RANKING =====")

print(
    ranking[
        [
            "model",
            "threshold",
            "mae",
            "global_iou",
            "global_dice",
            "mean_latency_ms"
        ]
    ].round(4).to_string(index=False)
)

print("\n===== MODEL COMPLEXITY =====")

print(
    complexity.round(4).to_string(
        index=False
    )
)

coverage_winner = ranking.iloc[0]

segmentation_candidates = best_segmentation[
    best_segmentation["model"].isin(
        candidate_names
    )
]

segmentation_winner = (
    segmentation_candidates.loc[
        segmentation_candidates[
            "global_iou"
        ].idxmax()
    ]
)

print("\n===== PROVISIONAL VALIDATION WINNERS =====")

print(
    "Coverage winner:",
    coverage_winner["model"]
)

print(
    "Coverage threshold:",
    f"{coverage_winner['threshold']:.2f}"
)

print(
    "Coverage MAE:",
    f"{coverage_winner['mae']:.4f} pp"
)

print(
    "Segmentation winner:",
    segmentation_winner["model"]
)

print(
    "Segmentation threshold:",
    f"{segmentation_winner['threshold']:.2f}"
)

print(
    "Global IoU:",
    f"{segmentation_winner['global_iou']:.4f}"
)

# ==========================================
# VISUALIZATION HELPERS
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

    return np.vstack(
        [header, panel]
    )


def error_panel(
    image,
    gt,
    pred,
    roi,
    title
):

    panel = image.copy()

    tp = pred & gt & roi
    fp = pred & ~gt & roi
    fn = ~pred & gt & roi

    overlay = panel.copy()

    overlay[tp] = (0, 255, 0)
    overlay[fp] = (0, 0, 255)
    overlay[fn] = (255, 0, 0)

    panel = cv2.addWeighted(
        panel,
        0.35,
        overlay,
        0.65,
        0
    )

    return create_panel(
        panel,
        title,
        roi=roi
    )


# ==========================================
# SAVE VISUAL COMPARISONS
# ==========================================

for index, sample in enumerate(samples):

    image = sample["image"]
    gt = sample["mask"]
    roi = sample["roi"]

    original_panel = create_panel(
        image,
        "Original image"
    )

    gt_panel = create_panel(
        image,
        f"Ground truth: {sample['coverage']:.2f}%",
        roi=roi,
        mask=gt,
        color=(180, 0, 220)
    )

    prediction_panels = {}
    predictions = {}

    for name in candidate_names:

        threshold = selected_thresholds[name]

        pred = (
            probability_maps[name][index]
            > threshold
        ) & roi

        predictions[name] = pred

        coverage = (
            100 * pred.sum() / roi.sum()
        )

        prediction_panels[name] = create_panel(
            image,
            f"{name}: {coverage:.2f}% | t={threshold:.2f}",
            roi=roi,
            mask=pred,
            color=(0, 255, 255)
        )

    v2_error = error_panel(
        image,
        gt,
        predictions["V2_best"],
        roi,
        "V2 error: Green TP / Red FP / Blue FN"
    )

    v3c_error = error_panel(
        image,
        gt,
        predictions["V3C_best"],
        roi,
        "V3-C error: Green TP / Red FP / Blue FN"
    )

    top = np.hstack([
        original_panel,
        gt_panel,
        v2_error,
        v3c_error
    ])

    bottom = np.hstack([
        prediction_panels["V2_best"],
        prediction_panels["V3A_best"],
        prediction_panels["V3B_best"],
        prediction_panels["V3C_best"]
    ])

    comparison = np.vstack([
        top,
        bottom
    ])

    success = cv2.imwrite(
        str(
            VISUAL_OUTPUT
            / f"comparison_{index:02d}.jpg"
        ),
        comparison
    )

    if not success:
        raise RuntimeError(
            f"Cannot save comparison {index}"
        )

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n===== DIAGNOSTICS COMPLETE =====")

print(
    "Models evaluated:",
    len(MODELS)
)

print(
    "Thresholds per model:",
    len(THRESHOLDS)
)

print(
    "Validation images:",
    len(samples)
)

print(
    "Total evaluations:",
    len(details)
)

print(
    "Results saved to:",
    OUTPUT
)

print(
    "Visual comparisons:",
    VISUAL_OUTPUT
)

print(
    "\nReserved test remains untouched."
)
