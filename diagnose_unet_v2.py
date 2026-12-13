
from pathlib import Path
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

WEIGHTS = {
    "best": ROOT / "runs/seagrass_unet_v2/best.pt",
    "last": ROOT / "runs/seagrass_unet_v2/last.pt"
}

OUTPUT = ROOT / "runs/unet_v2_diagnostics"
OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 512

THRESHOLDS = np.round(
    np.arange(0.10, 0.91, 0.05),
    2
)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("===== OCEAN-NET U-NET V2 DIAGNOSTICS =====")
print("Device:", DEVICE)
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

assert len(images) == 8

mean = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

std = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

records = []
cached = {}

# ==========================================
# MODEL INFERENCE
# ==========================================

for model_name, weight_path in WEIGHTS.items():

    print(f"\n===== CHECKPOINT: {model_name} =====")

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1
    )

    model.load_state_dict(
        torch.load(
            weight_path,
            map_location="cpu",
            weights_only=True
        )
    )

    model = model.to(DEVICE)
    model.eval()

    cached[model_name] = []

    for path in images:

        original = cv2.imread(str(path))

        gt = cv2.imread(
            str(
                DATASET / "seagrass_masks"
                / f"{path.stem}.png"
            ),
            cv2.IMREAD_GRAYSCALE
        )

        roi = cv2.imread(
            str(
                DATASET / "roi_masks"
                / f"{path.stem}.png"
            ),
            cv2.IMREAD_GRAYSCALE
        )

        if original is None or gt is None or roi is None:
            raise RuntimeError(
                f"Cannot load {path.name}"
            )

        original = cv2.resize(
            original,
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        gt = cv2.resize(
            gt,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        ) > 0

        roi = cv2.resize(
            roi,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        ) > 0

        gt = gt & roi

        rgb = cv2.cvtColor(
            original,
            cv2.COLOR_BGR2RGB
        )

        rgb = rgb.astype(np.float32) / 255.0
        rgb = (rgb - mean) / std

        tensor = torch.from_numpy(
            rgb.transpose(2, 0, 1).copy()
        ).float().unsqueeze(0).to(DEVICE)

        with torch.no_grad():

            probability = torch.sigmoid(
                model(tensor)
            )[0, 0].cpu().numpy()

        cached[model_name].append({
            "name": path.name,
            "image": original,
            "gt": gt,
            "roi": roi,
            "probability": probability
        })

        # ==================================
        # THRESHOLD SWEEP
        # ==================================

        for threshold in THRESHOLDS:

            pred = (
                probability > threshold
            ) & roi

            intersection = int(
                np.count_nonzero(pred & gt)
            )

            union = int(
                np.count_nonzero(pred | gt)
            )

            pred_pixels = int(pred.sum())
            gt_pixels = int(gt.sum())
            roi_pixels = int(roi.sum())

            if roi_pixels == 0:
                raise RuntimeError(
                    f"Empty ROI: {path.name}"
                )

            gt_coverage = (
                100 * gt_pixels / roi_pixels
            )

            pred_coverage = (
                100 * pred_pixels / roi_pixels
            )

            error = pred_coverage - gt_coverage

            denominator = pred_pixels + gt_pixels

            records.append({
                "model": model_name,
                "image": path.name,
                "threshold": threshold,
                "gt_coverage": gt_coverage,
                "pred_coverage": pred_coverage,
                "error": error,
                "absolute_error": abs(error),
                "iou": (
                    intersection / union
                    if union else np.nan
                ),
                "dice": (
                    2 * intersection / denominator
                    if denominator else np.nan
                ),
                "intersection": intersection,
                "union": union,
                "pred_pixels": pred_pixels,
                "gt_pixels": gt_pixels,
                "empty_gt": gt_pixels == 0,
                "false_positive_empty": (
                    gt_pixels == 0
                    and pred_pixels > 0
                )
            })

    print("Validation images processed:", len(images))

    del model

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

# ==========================================
# AGGREGATE METRICS
# ==========================================

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "per_image_results.csv",
    index=False
)

summary = []

for (name, threshold), group in df.groupby(
    ["model", "threshold"]
):

    intersection = group["intersection"].sum()
    union = group["union"].sum()

    denominator = (
        group["pred_pixels"].sum()
        + group["gt_pixels"].sum()
    )

    positive = group[group["gt_pixels"] > 0]

    summary.append({
        "model": name,
        "threshold": threshold,
        "mae": group["absolute_error"].mean(),
        "rmse": np.sqrt(
            np.mean(group["error"] ** 2)
        ),
        "bias": group["error"].mean(),
        "mean_iou": group["iou"].mean(),
        "mean_dice": group["dice"].mean(),
        "positive_mean_iou": positive["iou"].mean(),
        "positive_mean_dice": positive["dice"].mean(),
        "global_iou": (
            intersection / union
            if union else np.nan
        ),
        "global_dice": (
            2 * intersection / denominator
            if denominator else np.nan
        ),
        "empty_false_positives": int(
            group["false_positive_empty"].sum()
        )
    })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUTPUT / "threshold_summary.csv",
    index=False
)

# ==========================================
# EMPTY PREDICTION BASELINE
# ==========================================

baseline = df[
    (df["model"] == "best")
    & (df["threshold"] == 0.5)
]

print("\n===== EMPTY MASK BASELINE =====")

print(
    "Coverage MAE:",
    f"{baseline['gt_coverage'].mean():.4f} pp"
)

# ==========================================
# DEFAULT THRESHOLD RESULTS
# ==========================================

print("\n===== DEFAULT THRESHOLD: 0.50 =====")

print(
    summary[
        summary["threshold"] == 0.5
    ].round(4).to_string(index=False)
)

# ==========================================
# BEST VALIDATION CONFIGURATIONS
# ==========================================

best_mae = summary.loc[
    summary["mae"].idxmin()
]

best_iou = summary.loc[
    summary["global_iou"].idxmax()
]

best_dice = summary.loc[
    summary["global_dice"].idxmax()
]

print("\n===== LOWEST COVERAGE MAE =====")
print(best_mae.to_string())

print("\n===== HIGHEST GLOBAL IoU =====")
print(best_iou.to_string())

print("\n===== HIGHEST GLOBAL DICE =====")
print(best_dice.to_string())

# ==========================================
# VISUAL COMPARISONS
# ==========================================

def overlay_mask(image, mask, color):

    result = image.copy()

    result[mask] = (
        0.55 * image[mask].astype(np.float32)
        + 0.45 * np.array(color)
    ).astype(np.uint8)

    return result


def label(image, text):

    result = image.copy()

    cv2.rectangle(
        result,
        (0, 0),
        (IMAGE_SIZE, 35),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        result,
        text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    return result


configurations = {
    "best_default": ("best", 0.5),
    "last_default": ("last", 0.5),
    "highest_iou": (
        best_iou["model"],
        float(best_iou["threshold"])
    ),
    "lowest_mae": (
        best_mae["model"],
        float(best_mae["threshold"])
    )
}

for config_name, (model_name, threshold) in configurations.items():

    folder = OUTPUT / config_name
    folder.mkdir(exist_ok=True)

    for index, item in enumerate(cached[model_name]):

        image = item["image"]
        gt = item["gt"]
        roi = item["roi"]

        pred = (
            item["probability"] > threshold
        ) & roi

        gt_overlay = overlay_mask(
            image, gt, (255, 0, 255)
        )

        pred_overlay = overlay_mask(
            image, pred, (0, 255, 255)
        )

        comparison = np.zeros_like(image)

        # Green = true positive
        comparison[pred & gt] = (0, 255, 0)

        # Red = false positive
        comparison[pred & ~gt] = (0, 0, 255)

        # Blue = false negative
        comparison[~pred & gt] = (255, 0, 0)

        roi_pixels = int(roi.sum())

        gt_cov = 100 * gt.sum() / roi_pixels
        pred_cov = 100 * pred.sum() / roi_pixels

        panels = [
            label(image, "Original"),
            label(gt_overlay, f"GT: {gt_cov:.2f}%"),
            label(pred_overlay, f"Pred: {pred_cov:.2f}%"),
            label(comparison, "Green TP | Red FP | Blue FN")
        ]

        combined = np.hstack(panels)

        output_path = (
            folder
            / f"{index:02d}_{Path(item['name']).stem}.jpg"
        )

        if not cv2.imwrite(
            str(output_path),
            combined
        ):
            raise RuntimeError(
                f"Cannot save {output_path}"
            )

print("\n===== DIAGNOSTICS COMPLETE =====")
print("Checkpoints evaluated:", len(WEIGHTS))
print("Thresholds per checkpoint:", len(THRESHOLDS))
print("Validation images:", len(images))
print("Total evaluations:", len(df))
print("Results saved to:", OUTPUT)
print("Reserved test remains untouched.")
