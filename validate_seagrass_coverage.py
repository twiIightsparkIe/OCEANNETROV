
from pathlib import Path
import csv
import cv2
import numpy as np
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent

DATASET = BASE / "dataset/seagrass_binary/test"
MODEL = BASE / "runs/seagrass_binary/weights/best.pt"
OUTPUT = BASE / "runs/seagrass_coverage_validation"
OUTPUT.mkdir(parents=True, exist_ok=True)

model = YOLO(str(MODEL))

records = []
all_intersections = 0
all_unions = 0

image_paths = sorted(
    p for p in (DATASET / "images").iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
)

for image_path in image_paths:
    image = cv2.imread(str(image_path))
    if image is None:
        continue

    height, width = image.shape[:2]

    # Build ground-truth mask from YOLO polygon labels
    gt_mask = np.zeros((height, width), dtype=np.uint8)

    label_path = DATASET / "labels" / f"{image_path.stem}.txt"

    if label_path.exists():
        for line in label_path.read_text().splitlines():
            values = line.split()
            if len(values) < 7 or int(values[0]) != 0:
                continue

            coords = np.array(
                [float(v) for v in values[1:]],
                dtype=np.float32
            ).reshape(-1, 2)

            coords[:, 0] *= width
            coords[:, 1] *= height

            points = np.round(coords).astype(np.int32)
            cv2.fillPoly(gt_mask, [points], 1)

    # Predict segmentation mask
    result = model.predict(
        source=image,
        conf=0.25,
        imgsz=640,
        device="mps",
        verbose=False
    )[0]

    pred_mask = np.zeros((height, width), dtype=np.uint8)

    if result.masks is not None:
        for polygon in result.masks.xy:
            points = np.round(polygon).astype(np.int32)
            if len(points) >= 3:
                cv2.fillPoly(pred_mask, [points], 1)

    gt_coverage = 100 * np.mean(gt_mask)
    pred_coverage = 100 * np.mean(pred_mask)

    error = abs(pred_coverage - gt_coverage)

    intersection = np.logical_and(gt_mask, pred_mask).sum()
    union = np.logical_or(gt_mask, pred_mask).sum()

    iou = intersection / union if union else 1.0

    all_intersections += intersection
    all_unions += union

    records.append({
        "image": image_path.name,
        "ground_truth_coverage": round(gt_coverage, 2),
        "predicted_coverage": round(pred_coverage, 2),
        "absolute_error_pp": round(error, 2),
        "pixel_iou": round(iou, 4)
    })

    print(
        f"{image_path.name[:35]} | "
        f"GT: {gt_coverage:.2f}% | "
        f"Pred: {pred_coverage:.2f}% | "
        f"Error: {error:.2f} pp | "
        f"IoU: {iou:.3f}"
    )

csv_path = OUTPUT / "coverage_validation.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=records[0].keys()
    )
    writer.writeheader()
    writer.writerows(records)

mae = np.mean([r["absolute_error_pp"] for r in records])
mean_iou = np.mean([r["pixel_iou"] for r in records])
global_iou = (
    all_intersections / all_unions
    if all_unions else 1.0
)

print("\n===== COVERAGE VALIDATION =====")
print(f"Images evaluated: {len(records)}")
print(f"Coverage MAE: {mae:.2f} percentage points")
print(f"Mean pixel IoU: {mean_iou:.4f}")
print(f"Global pixel IoU: {global_iou:.4f}")
print(f"CSV saved to: {csv_path}")
