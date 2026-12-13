
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent

MODEL_PATH = BASE / "runs/seagrass_binary/weights/best.pt"
IMAGE_DIR = BASE / "dataset/seagrass_binary/test/images"
OUTPUT = BASE / "runs/quadrat_ablation"

OUTPUT.mkdir(parents=True, exist_ok=True)

model = YOLO(str(MODEL_PATH))

TARGET_FRAMES = ["frame_5187", "frame_711", "frame_286"]

def predict_mask(image):
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    result = model.predict(
        source=image,
        conf=0.25,
        imgsz=640,
        device="mps",
        verbose=False
    )[0]

    if result.masks is not None:
        for polygon in result.masks.xy:
            points = np.round(polygon).astype(np.int32)

            if len(points) >= 3:
                cv2.fillPoly(mask, [points], 1)

    return mask


for frame in TARGET_FRAMES:
    matches = list(IMAGE_DIR.glob(f"*{frame}*"))

    if not matches:
        print(f"Not found: {frame}")
        continue

    image = cv2.imread(str(matches[0]))

    if image is None:
        continue

    h, w = image.shape[:2]

    # Original prediction
    original_mask = predict_mask(image)

    # Approximate inner-quadrat region.
    # These coordinates must be checked visually.
    polygon = np.array([
        [int(w * 0.30), int(h * 0.08)],
        [int(w * 0.70), int(h * 0.08)],
        [int(w * 0.85), int(h * 0.95)],
        [int(w * 0.15), int(h * 0.95)]
    ], dtype=np.int32)

    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [polygon], 1)

    # Replace outside region with neutral gray
    ablated = image.copy()
    ablated[roi_mask == 0] = (128, 128, 128)

    ablated_mask = predict_mask(ablated)

    # Compare predictions only inside the ROI
    original_inside = (
        (original_mask == 1) & (roi_mask == 1)
    )

    ablated_inside = (
        (ablated_mask == 1) & (roi_mask == 1)
    )

    roi_pixels = np.count_nonzero(roi_mask)

    original_coverage = (
        100 * np.count_nonzero(original_inside) / roi_pixels
    )

    ablated_coverage = (
        100 * np.count_nonzero(ablated_inside) / roi_pixels
    )

    changed_pixels = np.count_nonzero(
        original_inside != ablated_inside
    )

    change_percentage = (
        100 * changed_pixels / roi_pixels
    )

    # Visualizations
    original_vis = image.copy()
    original_vis[original_mask == 1] = (0, 255, 0)

    ablated_vis = ablated.copy()
    ablated_vis[ablated_mask == 1] = (0, 255, 0)

    original_vis = cv2.addWeighted(
        image, 0.6, original_vis, 0.4, 0
    )

    ablated_vis = cv2.addWeighted(
        ablated, 0.6, ablated_vis, 0.4, 0
    )

    cv2.polylines(
        original_vis, [polygon], True,
        (0, 0, 255), 2
    )

    cv2.polylines(
        ablated_vis, [polygon], True,
        (0, 0, 255), 2
    )

    comparison = np.hstack([
        original_vis,
        ablated_vis
    ])

    output_path = OUTPUT / f"{frame}_ablation.jpg"
    cv2.imwrite(str(output_path), comparison)

    print(f"\n{frame}")
    print(f"Original ROI coverage: {original_coverage:.2f}%")
    print(f"Ablated ROI coverage: {ablated_coverage:.2f}%")
    print(f"Changed ROI pixels: {change_percentage:.2f}%")

print("\nAblation experiment completed!")
print("Results saved to:", OUTPUT)
