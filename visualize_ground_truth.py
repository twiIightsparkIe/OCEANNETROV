
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent

DATASET = BASE / "dataset/seagrass_binary/test"
MODEL_PATH = BASE / "runs/seagrass_binary/weights/best.pt"
OUTPUT = BASE / "runs/seagrass_visual_comparison"

OUTPUT.mkdir(parents=True, exist_ok=True)

model = YOLO(str(MODEL_PATH))

# Images with large errors + one good prediction
TARGET_FRAMES = ["frame_5187", "frame_711", "frame_286"]

for frame_name in TARGET_FRAMES:

    matches = list(
        (DATASET / "images").glob(f"*{frame_name}*")
    )

    if not matches:
        print(f"Image not found: {frame_name}")
        continue

    image_path = matches[0]
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Cannot read: {image_path.name}")
        continue

    h, w = image.shape[:2]

    # 1. Create ground-truth mask
    gt_mask = np.zeros((h, w), dtype=np.uint8)

    label_path = (
        DATASET / "labels" / f"{image_path.stem}.txt"
    )

    if label_path.exists():
        for line in label_path.read_text().splitlines():

            values = line.strip().split()

            if len(values) < 7:
                continue

            if int(values[0]) != 0:
                continue

            coords = np.array(
                [float(v) for v in values[1:]],
                dtype=np.float32
            ).reshape(-1, 2)

            coords[:, 0] *= w
            coords[:, 1] *= h

            points = np.round(coords).astype(np.int32)

            cv2.fillPoly(gt_mask, [points], 1)

    # 2. Create predicted mask
    result = model.predict(
        source=image,
        conf=0.25,
        imgsz=640,
        device="mps",
        verbose=False
    )[0]

    pred_mask = np.zeros((h, w), dtype=np.uint8)

    if result.masks is not None:
        for polygon in result.masks.xy:
            points = np.round(polygon).astype(np.int32)

            if len(points) >= 3:
                cv2.fillPoly(pred_mask, [points], 1)

    # 3. Create colored overlays
    gt_overlay = image.copy()
    gt_overlay[gt_mask == 1] = (255, 0, 0)

    pred_overlay = image.copy()
    pred_overlay[pred_mask == 1] = (0, 255, 0)

    gt_overlay = cv2.addWeighted(
        image, 0.55, gt_overlay, 0.45, 0
    )

    pred_overlay = cv2.addWeighted(
        image, 0.55, pred_overlay, 0.45, 0
    )

    # 4. Add labels
    original = image.copy()

    gt_coverage = np.mean(gt_mask) * 100
    pred_coverage = np.mean(pred_mask) * 100

    cv2.putText(
        original, "ORIGINAL IMAGE",
        (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    cv2.putText(
        gt_overlay,
        f"GROUND TRUTH: {gt_coverage:.2f}%",
        (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 2
    )

    cv2.putText(
        pred_overlay,
        f"AI PREDICTION: {pred_coverage:.2f}%",
        (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 2
    )

    # 5. Combine into three-panel image
    comparison = np.hstack([
        original,
        gt_overlay,
        pred_overlay
    ])

    output_path = OUTPUT / f"{frame_name}_comparison.jpg"

    cv2.imwrite(str(output_path), comparison)

    print(
        f"{frame_name}: "
        f"GT={gt_coverage:.2f}% | "
        f"Prediction={pred_coverage:.2f}%"
    )

print("\nVisualization completed!")
print("Saved to:", OUTPUT)
