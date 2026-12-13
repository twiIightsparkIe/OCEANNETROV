
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent

MODEL_PATH = BASE / "runs/seagrass_grouped/weights/best.pt"
DATASET = BASE / "dataset/seagrass_grouped/test"
OUTPUT = BASE / "runs/seagrass_grouped_visuals"

OUTPUT.mkdir(parents=True, exist_ok=True)

model = YOLO(str(MODEL_PATH))


def ground_truth_mask(label_path, height, width):
    mask = np.zeros((height, width), dtype=np.uint8)

    if not label_path.exists():
        return mask

    for line in label_path.read_text().splitlines():
        values = list(map(float, line.split()))

        if len(values) < 7:
            continue

        coords = np.array(
            values[1:], dtype=np.float32
        ).reshape(-1, 2)

        coords[:, 0] *= width
        coords[:, 1] *= height

        cv2.fillPoly(
            mask,
            [coords.astype(np.int32)],
            255
        )

    return mask


def overlay(image, mask, color):
    result = image.copy()

    colored = np.zeros_like(image)
    colored[:] = color

    blended = cv2.addWeighted(
        image, 0.55,
        colored, 0.45,
        0
    )

    result[mask > 0] = blended[mask > 0]

    return result


image_paths = sorted(
    list((DATASET / "images").glob("*.jpg")) +
    list((DATASET / "images").glob("*.png")) +
    list((DATASET / "images").glob("*.jpeg"))
)

for image_path in image_paths:
    image = cv2.imread(str(image_path))

    if image is None:
        continue

    h, w = image.shape[:2]

    label_path = (
        DATASET / "labels" /
        f"{image_path.stem}.txt"
    )

    gt_mask = ground_truth_mask(label_path, h, w)

    prediction = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=0.25,
        device="mps",
        retina_masks=True,
        verbose=False
    )[0]

    pred_mask = np.zeros((h, w), dtype=np.uint8)

    if prediction.masks is not None:
        for polygon in prediction.masks.xy:
            points = np.asarray(
                polygon, dtype=np.int32
            )

            if len(points) >= 3:
                cv2.fillPoly(
                    pred_mask,
                    [points],
                    255
                )

    gt_overlay = overlay(
        image, gt_mask, (255, 0, 0)
    )

    pred_overlay = overlay(
        image, pred_mask, (0, 255, 0)
    )

    comparison = np.hstack([
        image,
        gt_overlay,
        pred_overlay
    ])

    output_path = OUTPUT / image_path.name

    cv2.imwrite(
        str(output_path),
        comparison
    )

    print(
        f"{image_path.name}: "
        f"GT={np.mean(gt_mask > 0)*100:.2f}% | "
        f"Pred={np.mean(pred_mask > 0)*100:.2f}%"
    )

print("\nVisual comparisons saved to:", OUTPUT)
print("Visualization completed!")
