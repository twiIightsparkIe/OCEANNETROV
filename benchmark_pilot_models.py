from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset/seagrass_annotation_pilot"

MODELS = {
    "Binary": ROOT / "runs/seagrass_binary/weights/best.pt",
    "Grouped": ROOT / "runs/seagrass_grouped/weights/best.pt"
}

OUTPUT = ROOT / "runs/pilot_benchmark"
OUTPUT.mkdir(parents=True, exist_ok=True)

results = []

images = sorted([
    p for p in (DATASET / "images").iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
])

print("===== OCEAN-NET PILOT BENCHMARK =====")
print("Diagnostic evaluation only - training overlap exists")

for model_name, weights in MODELS.items():

    if not weights.exists():
        print(f"\nWeights not found: {weights}")
        continue

    model = YOLO(str(weights))

    print(f"\n===== {model_name.upper()} MODEL =====")

    for image_path in images:

        stem = image_path.stem

        image = cv2.imread(str(image_path))

        roi = cv2.imread(
            str(DATASET / "roi_masks" / f"{stem}.png"),
            cv2.IMREAD_GRAYSCALE
        ) > 0

        gt = cv2.imread(
            str(DATASET / "seagrass_masks" / f"{stem}.png"),
            cv2.IMREAD_GRAYSCALE
        ) > 0

        height, width = image.shape[:2]

        prediction = model.predict(
            source=str(image_path),
            imgsz=640,
            conf=0.25,
            device="mps",
            retina_masks=True,
            verbose=False
        )[0]

        pred_mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        if prediction.masks is not None:

            for mask in prediction.masks.data:

                mask = mask.cpu().numpy()

                mask = cv2.resize(
                    mask,
                    (width, height),
                    interpolation=cv2.INTER_NEAREST
                )

                pred_mask[mask > 0.5] = 1

        pred = (pred_mask > 0) & roi
        gt = gt & roi

        gt_pixels = np.count_nonzero(gt)
        pred_pixels = np.count_nonzero(pred)
        roi_pixels = np.count_nonzero(roi)

        gt_coverage = 100 * gt_pixels / roi_pixels
        pred_coverage = 100 * pred_pixels / roi_pixels

        error = pred_coverage - gt_coverage

        intersection = np.count_nonzero(gt & pred)
        union = np.count_nonzero(gt | pred)

        iou = intersection / union if union else np.nan

        denominator = gt_pixels + pred_pixels

        dice = (
            2 * intersection / denominator
            if denominator else np.nan
        )

        results.append({
            "model": model_name,
            "image": image_path.name,
            "gt_coverage": gt_coverage,
            "pred_coverage": pred_coverage,
            "error": error,
            "absolute_error": abs(error),
            "iou": iou,
            "dice": dice
        })

        print(
            f"GT: {gt_coverage:.2f}% | "
            f"Pred: {pred_coverage:.2f}% | "
            f"Error: {error:+.2f} pp | "
            f"IoU: {iou:.4f}"
        )

if not results:
    raise RuntimeError("No models evaluated")

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT / "benchmark_results.csv",
    index=False
)

print("\n===== FINAL BENCHMARK SUMMARY =====")

for model_name, group in df.groupby("model"):

    mae = group["absolute_error"].mean()
    rmse = np.sqrt((group["error"] ** 2).mean())
    bias = group["error"].mean()

    print(f"\nModel: {model_name}")
    print(f"Images: {len(group)}")
    print(f"MAE: {mae:.4f} pp")
    print(f"RMSE: {rmse:.4f} pp")
    print(f"Mean Bias: {bias:+.4f} pp")
    print(f"Mean IoU: {group['iou'].mean():.4f}")
    print(f"Mean Dice: {group['dice'].mean():.4f}")

print("\nResults saved to:")
print(OUTPUT / "benchmark_results.csv")