
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "dataset/seagrass_unet_v2/valid"
OUTPUT = ROOT / "runs/unet_v3a_diagnostics"

OUTPUT.mkdir(parents=True, exist_ok=True)

EVAL_SIZE = 640

THRESHOLDS = np.round(
    np.arange(0.10, 0.91, 0.05), 2
)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

CONFIGS = [
    {
        "name": "V2_best",
        "size": 512,
        "weights": ROOT / "runs/seagrass_unet_v2/best.pt"
    },
    {
        "name": "V2_last",
        "size": 512,
        "weights": ROOT / "runs/seagrass_unet_v2/last.pt"
    },
    {
        "name": "V3A_best",
        "size": 640,
        "weights": ROOT / "runs/seagrass_unet_v3a/best.pt"
    },
    {
        "name": "V3A_last",
        "size": 640,
        "weights": ROOT / "runs/seagrass_unet_v3a/last.pt"
    }
]

print("===== OCEAN-NET V3-A DIAGNOSTICS =====")
print("Device:", DEVICE)
print("Evaluation resolution:", EVAL_SIZE)
print("Dataset: Validation only")
print("Reserved test: NOT LOADED")

# ==========================================
# LOAD VALIDATION DATA
# ==========================================

images = sorted(
    p for p in (DATASET / "images").iterdir()
    if p.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }
)

assert len(images) == 8, (
    "Unexpected validation image count"
)

samples = []

for path in images:

    image = cv2.imread(str(path))

    mask = cv2.imread(
        str(
            DATASET
            / "seagrass_masks"
            / f"{path.stem}.png"
        ),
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

    if not roi.any():
        raise RuntimeError(
            f"Empty ROI: {path.name}"
        )

    mask = mask & roi

    samples.append({
        "name": path.name,
        "image": image,
        "mask": mask,
        "roi": roi
    })

print("Validation images:", len(samples))

# ==========================================
# IMAGE PREPROCESSING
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

# ==========================================
# MODEL LOADING
# ==========================================

def load_model(weights):

    if not weights.exists():
        raise FileNotFoundError(weights)

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1
    )

    state = torch.load(
        weights,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)

    model = model.to(DEVICE)
    model.eval()

    return model

# ==========================================
# METRICS
# ==========================================

def calculate_metrics(pred, gt, roi):

    pred = pred & roi
    gt = gt & roi

    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))

    pred_pixels = tp + fp
    gt_pixels = tp + fn

    roi_pixels = int(np.count_nonzero(roi))

    gt_coverage = (
        100 * gt_pixels / roi_pixels
    )

    pred_coverage = (
        100 * pred_pixels / roi_pixels
    )

    error = pred_coverage - gt_coverage

    union = tp + fp + fn
    denominator = 2 * tp + fp + fn

    iou = (
        tp / union
        if union > 0 else np.nan
    )

    dice = (
        2 * tp / denominator
        if denominator > 0 else np.nan
    )

    return {
        "gt_coverage": gt_coverage,
        "pred_coverage": pred_coverage,
        "error": error,
        "absolute_error": abs(error),
        "squared_error": error ** 2,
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
# INFERENCE
# ==========================================

records = []
probability_cache = {}

for config in CONFIGS:

    name = config["name"]
    size = config["size"]

    print(f"\n===== MODEL: {name} =====")
    print("Input resolution:", size)

    model = load_model(config["weights"])

    probability_cache[name] = []

    with torch.inference_mode():

        for index, sample in enumerate(samples):

            tensor = preprocess(
                sample["image"],
                size
            )

            logits = model(tensor)

            probabilities = torch.sigmoid(logits)

            # Common evaluation resolution
            probabilities = F.interpolate(
                probabilities,
                size=(EVAL_SIZE, EVAL_SIZE),
                mode="bilinear",
                align_corners=False
            )

            probabilities = (
                probabilities
                .squeeze()
                .cpu()
                .numpy()
            )

            probability_cache[name].append(
                probabilities
            )

            for threshold in THRESHOLDS:

                pred = (
                    probabilities > threshold
                ) & sample["roi"]

                metrics = calculate_metrics(
                    pred,
                    sample["mask"],
                    sample["roi"]
                )

                records.append({
                    "model": name,
                    "input_size": size,
                    "threshold": float(threshold),
                    "image": sample["name"],
                    **metrics
                })

            print(
                f"Image {index:02d}: PASS"
            )

    del model

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

# ==========================================
# PER-IMAGE RESULTS
# ==========================================

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "per_image_results.csv",
    index=False
)

# ==========================================
# AGGREGATE RESULTS
# ==========================================

summary_records = []

for (name, threshold), group in df.groupby(
    ["model", "threshold"]
):

    tp = group["tp"].sum()
    fp = group["fp"].sum()
    fn = group["fn"].sum()

    positive = group[
        group["gt_pixels"] > 0
    ]

    summary_records.append({
        "model": name,
        "threshold": threshold,
        "mae": group["absolute_error"].mean(),
        "rmse": np.sqrt(
            group["squared_error"].mean()
        ),
        "bias": group["error"].mean(),
        "mean_iou": group["iou"].mean(),
        "mean_dice": group["dice"].mean(),
        "positive_mean_iou": positive["iou"].mean(),
        "positive_mean_dice": positive["dice"].mean(),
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
            else 0.0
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

summary = pd.DataFrame(summary_records)

summary.to_csv(
    OUTPUT / "threshold_summary.csv",
    index=False
)

# ==========================================
# EMPTY MASK BASELINE
# ==========================================

empty_errors = []

for sample in samples:

    empty = np.zeros_like(
        sample["mask"],
        dtype=bool
    )

    metrics = calculate_metrics(
        empty,
        sample["mask"],
        sample["roi"]
    )

    empty_errors.append(
        metrics["absolute_error"]
    )

empty_mae = np.mean(empty_errors)

print("\n===== EMPTY MASK BASELINE =====")
print(f"Coverage MAE: {empty_mae:.4f} pp")

# ==========================================
# DEFAULT THRESHOLD COMPARISON
# ==========================================

columns = [
    "model",
    "threshold",
    "mae",
    "rmse",
    "bias",
    "mean_iou",
    "mean_dice",
    "positive_mean_iou",
    "global_iou",
    "global_dice",
    "pixel_precision",
    "pixel_recall",
    "empty_false_positives"
]

default = summary[
    np.isclose(summary["threshold"], 0.50)
]

print("\n===== DEFAULT THRESHOLD: 0.50 =====")

print(
    default[columns]
    .round(4)
    .to_string(index=False)
)

# ==========================================
# OPTIMAL THRESHOLD PER MODEL
# ==========================================

best_mae = summary.loc[
    summary.groupby("model")["mae"].idxmin()
]

best_iou = summary.loc[
    summary.groupby("model")["global_iou"].idxmax()
]

print("\n===== LOWEST MAE PER MODEL =====")

print(
    best_mae[columns]
    .round(4)
    .to_string(index=False)
)

print("\n===== HIGHEST GLOBAL IoU PER MODEL =====")

print(
    best_iou[columns]
    .round(4)
    .to_string(index=False)
)

best_mae.to_csv(
    OUTPUT / "best_coverage_configurations.csv",
    index=False
)

best_iou.to_csv(
    OUTPUT / "best_segmentation_configurations.csv",
    index=False
)

# ==========================================
# VISUALIZATION HELPERS
# ==========================================

def overlay_mask(image, mask, roi, color):

    result = image.copy()

    result[mask] = (
        0.55 * image[mask].astype(np.float32)
        + 0.45 * np.array(color)
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        roi.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        result,
        contours,
        -1,
        (0, 255, 0),
        2
    )

    return result


def add_title(image, title):

    result = cv2.copyMakeBorder(
        image,
        48, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(20, 20, 20)
    )

    cv2.putText(
        result,
        title,
        (10, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return result

# ==========================================
# SELECT V2 AND V3-A CONFIGURATIONS
# ==========================================

v2_summary = summary[
    summary["model"].str.startswith("V2")
]

v3a_summary = summary[
    summary["model"].str.startswith("V3A")
]

v2_choice = v2_summary.loc[
    v2_summary["mae"].idxmin()
]

v3a_choice = v3a_summary.loc[
    v3a_summary["mae"].idxmin()
]

print("\n===== COVERAGE CANDIDATES =====")

print(
    pd.DataFrame(
        [v2_choice, v3a_choice]
    )[columns]
    .round(4)
    .to_string(index=False)
)

# ==========================================
# SIDE-BY-SIDE VISUAL COMPARISON
# ==========================================

VISUALS = OUTPUT / "visual_comparison"

VISUALS.mkdir(
    parents=True,
    exist_ok=True
)

for index, sample in enumerate(samples):

    image = sample["image"]
    gt = sample["mask"]
    roi = sample["roi"]

    v2_pred = (
        probability_cache[
            v2_choice["model"]
        ][index] > v2_choice["threshold"]
    ) & roi

    v3a_pred = (
        probability_cache[
            v3a_choice["model"]
        ][index] > v3a_choice["threshold"]
    ) & roi

    v2_metrics = calculate_metrics(
        v2_pred,
        gt,
        roi
    )

    v3a_metrics = calculate_metrics(
        v3a_pred,
        gt,
        roi
    )

    original_panel = add_title(
        image,
        "Original image"
    )

    gt_panel = add_title(
        overlay_mask(
            image,
            gt,
            roi,
            (255, 0, 255)
        ),
        f"GT: {v2_metrics['gt_coverage']:.2f}%"
    )

    v2_panel = add_title(
        overlay_mask(
            image,
            v2_pred,
            roi,
            (0, 255, 255)
        ),
        f"V2: {v2_metrics['pred_coverage']:.2f}%"
    )

    v3a_panel = add_title(
        overlay_mask(
            image,
            v3a_pred,
            roi,
            (0, 255, 255)
        ),
        f"V3-A: {v3a_metrics['pred_coverage']:.2f}%"
    )

    comparison = np.vstack([
        np.hstack([
            original_panel,
            gt_panel
        ]),
        np.hstack([
            v2_panel,
            v3a_panel
        ])
    ])

    save_path = (
        VISUALS
        / f"{index:02d}_{Path(sample['name']).stem}.jpg"
    )

    if not cv2.imwrite(
        str(save_path),
        comparison
    ):
        raise RuntimeError(
            f"Cannot save: {save_path}"
        )

# ==========================================
# FINAL RESULTS
# ==========================================

print("\n===== FINAL COMPARISON =====")

for choice in [v2_choice, v3a_choice]:

    improvement = (
        100 * (empty_mae - choice["mae"])
        / empty_mae
        if empty_mae > 0
        else np.nan
    )

    print("\nModel:", choice["model"])

    print(
        "Threshold:",
        f"{choice['threshold']:.2f}"
    )

    print(
        "Coverage MAE:",
        f"{choice['mae']:.4f} pp"
    )

    print(
        "Coverage RMSE:",
        f"{choice['rmse']:.4f} pp"
    )

    print(
        "Coverage bias:",
        f"{choice['bias']:+.4f} pp"
    )

    print(
        "Global IoU:",
        f"{choice['global_iou']:.4f}"
    )

    print(
        "Global Dice:",
        f"{choice['global_dice']:.4f}"
    )

    print(
        "Pixel precision:",
        f"{choice['pixel_precision']:.4f}"
    )

    print(
        "Pixel recall:",
        f"{choice['pixel_recall']:.4f}"
    )

    print(
        "MAE reduction vs empty baseline:",
        f"{improvement:.2f}%"
    )

print("\n===== DIAGNOSTICS COMPLETE =====")

print("Models evaluated:", len(CONFIGS))
print("Thresholds per model:", len(THRESHOLDS))
print("Validation images:", len(samples))
print("Total evaluations:", len(df))
print("Results saved to:", OUTPUT)
print("Visual comparisons:", VISUALS)

print("\nReserved test remains untouched.")
