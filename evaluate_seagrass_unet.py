from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp
from ultralytics import YOLO

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "dataset/seagrass_unet_pilot/test"
OUTPUT = ROOT / "runs/seagrass_unet_evaluation"

OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

IMAGE_SIZE = 512
THRESHOLD = 0.5

print("===== OCEAN-NET MODEL EVALUATION =====")
print("Device:", DEVICE)
print("U-Net held-out pilot test set")
print("YOLO models have training overlap")

# ==========================================
# LOAD MODELS
# ==========================================

unet = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1
).to(DEVICE)

unet.load_state_dict(
    torch.load(
        ROOT / "runs/seagrass_unet_v1/best.pt",
        map_location="cpu",
        weights_only=True
    )
)

unet.eval()

binary = YOLO(
    str(ROOT / "runs/seagrass_binary/weights/best.pt")
)

grouped = YOLO(
    str(ROOT / "runs/seagrass_grouped/weights/best.pt")
)

print("All models loaded successfully")

# ==========================================
# U-NET PREDICTION
# ==========================================

def predict_unet(image):

    h, w = image.shape[:2]

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    rgb = cv2.resize(
        rgb,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    rgb = rgb.astype(np.float32) / 255.0

    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    )

    std = np.array(
        [0.229, 0.224, 0.225],
        dtype=np.float32
    )

    rgb = (rgb - mean) / std

    tensor = torch.from_numpy(
        rgb.transpose(2, 0, 1).copy()
    ).float().unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        logits = unet(tensor)

        probability = torch.sigmoid(
            logits
        ).squeeze().cpu().numpy()

    probability = cv2.resize(
        probability,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    )

    return probability > THRESHOLD

# ==========================================
# YOLO PREDICTION
# ==========================================

def predict_yolo(model, image_path, shape):

    h, w = shape

    result = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=0.25,
        classes=[0],
        retina_masks=True,
        device=str(DEVICE),
        verbose=False
    )[0]

    mask = np.zeros(
        (h, w),
        dtype=bool
    )

    if result.masks is not None:

        for instance in result.masks.data:

            instance = instance.cpu().numpy()

            instance = cv2.resize(
                instance,
                (w, h),
                interpolation=cv2.INTER_NEAREST
            )

            mask |= instance > 0.5

    return mask

# ==========================================
# EVALUATION METRICS
# ==========================================

def calculate_metrics(pred, gt, roi):

    pred = pred & roi
    gt = gt & roi

    pred_pixels = np.count_nonzero(pred)
    gt_pixels = np.count_nonzero(gt)
    roi_pixels = np.count_nonzero(roi)

    intersection = np.count_nonzero(pred & gt)
    union = np.count_nonzero(pred | gt)

    gt_coverage = 100 * gt_pixels / roi_pixels
    pred_coverage = 100 * pred_pixels / roi_pixels

    error = pred_coverage - gt_coverage

    iou = (
        intersection / union
        if union > 0 else np.nan
    )

    dice = (
        2 * intersection / (pred_pixels + gt_pixels)
        if pred_pixels + gt_pixels > 0
        else np.nan
    )

    return {
        "gt_coverage": gt_coverage,
        "pred_coverage": pred_coverage,
        "error_pp": error,
        "absolute_error": abs(error),
        "iou": iou,
        "dice": dice,
        "intersection": intersection,
        "union": union,
        "gt_pixels": gt_pixels,
        "pred_pixels": pred_pixels
    }

# ==========================================
# VISUALIZATION
# ==========================================

def make_overlay(image, mask, roi, label, color):

    overlay = image.copy()

    overlay[mask & roi] = color

    overlay = cv2.addWeighted(
        image, 0.5,
        overlay, 0.5,
        0
    )

    contours, _ = cv2.findContours(
        roi.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        overlay,
        contours,
        -1,
        (0, 255, 0),
        2
    )

    cv2.rectangle(
        overlay,
        (0, 0),
        (overlay.shape[1], 38),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        overlay,
        label,
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    return overlay

# ==========================================
# TEST EVALUATION
# ==========================================

records = []

images = sorted(
    p for p in (DATASET / "images").iterdir()
    if p.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }
)

print(f"\nTest images: {len(images)}")

for index, image_path in enumerate(images):

    stem = image_path.stem

    image = cv2.imread(str(image_path))

    gt = cv2.imread(
        str(DATASET / "masks" / f"{stem}.png"),
        cv2.IMREAD_GRAYSCALE
    ) > 0

    roi = cv2.imread(
        str(DATASET / "roi_masks" / f"{stem}.png"),
        cv2.IMREAD_GRAYSCALE
    ) > 0

    if not roi.any():
        raise RuntimeError(f"Empty ROI: {stem}")

    gt = gt & roi

    gt_coverage = (
        100 * np.count_nonzero(gt)
        / np.count_nonzero(roi)
    )

    predictions = {
        "Binary YOLO": predict_yolo(
            binary, image_path, image.shape[:2]
        ),
        "Grouped YOLO": predict_yolo(
            grouped, image_path, image.shape[:2]
        ),
        "U-Net V1": predict_unet(image),
        "Empty Baseline": np.zeros(
            image.shape[:2], dtype=bool
        )
    }

    print(f"\n===== TEST IMAGE {index + 1} =====")
    print("Image:", image_path.name)
    print(f"Ground truth: {gt_coverage:.2f}%")

    panels = [
        make_overlay(
            image,
            gt,
            roi,
            f"Manual GT: {gt_coverage:.2f}%",
            (255, 0, 255)
        )
    ]

    for model_name, pred in predictions.items():

        pred = pred & roi

        metrics = calculate_metrics(
            pred, gt, roi
        )

        records.append({
            "image": image_path.name,
            "model": model_name,
            **metrics
        })

        print(
            f"{model_name} | "
            f"Coverage: {metrics['pred_coverage']:.2f}% | "
            f"Error: {metrics['error_pp']:+.2f} pp | "
            f"IoU: {metrics['iou']:.4f} | "
            f"Dice: {metrics['dice']:.4f}"
        )

        if model_name != "Empty Baseline":

            panels.append(
                make_overlay(
                    image,
                    pred,
                    roi,
                    f"{model_name}: "
                    f"{metrics['pred_coverage']:.2f}%",
                    (255, 0, 255)
                )
            )

            cv2.imwrite(
                str(
                    OUTPUT /
                    f"{index}_{model_name.replace(' ', '_')}_mask.png"
                ),
                pred.astype(np.uint8) * 255
            )

    comparison = np.vstack([
        np.hstack(panels[:2]),
        np.hstack(panels[2:])
    ])

    cv2.imwrite(
        str(OUTPUT / f"comparison_{index + 1}.jpg"),
        comparison
    )

# ==========================================
# FINAL SUMMARY
# ==========================================

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No test images evaluated")

df.to_csv(
    OUTPUT / "test_results.csv",
    index=False
)

summary = []

print("\n===== FINAL TEST RESULTS =====")

for model_name, group in df.groupby("model"):

    mae = group["absolute_error"].mean()

    rmse = np.sqrt(
        (group["error_pp"] ** 2).mean()
    )

    bias = group["error_pp"].mean()

    global_iou = (
        group["intersection"].sum()
        / max(group["union"].sum(), 1)
    )

    positive = group[group["gt_pixels"] > 0]

    positive_iou = positive["iou"].mean()

    summary.append({
        "model": model_name,
        "images": len(group),
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "mean_iou": group["iou"].mean(),
        "positive_image_iou": positive_iou,
        "global_iou": global_iou,
        "mean_dice": group["dice"].mean()
    })

    print(f"\nModel: {model_name}")
    print(f"Images: {len(group)}")
    print(f"MAE: {mae:.4f} pp")
    print(f"RMSE: {rmse:.4f} pp")
    print(f"Mean Bias: {bias:+.4f} pp")
    print(f"Mean IoU: {group['iou'].mean():.4f}")
    print(f"Positive Image IoU: {positive_iou:.4f}")
    print(f"Global IoU: {global_iou:.4f}")
    print(f"Mean Dice: {group['dice'].mean():.4f}")

pd.DataFrame(summary).to_csv(
    OUTPUT / "model_comparison_summary.csv",
    index=False
)

print("\n===== EVALUATION COMPLETE =====")
print("Results saved to:", OUTPUT)