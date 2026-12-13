
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE / "runs" / "seagrass_binary"
    / "weights" / "best.pt"
)

TEST_IMAGES = (
    BASE / "dataset" / "seagrass_binary"
    / "test" / "images"
)

OUTPUT = BASE / "runs" / "seagrass_coverage"
OUTPUT.mkdir(parents=True, exist_ok=True)

model = YOLO(str(MODEL_PATH))

image_files = sorted(
    p for p in TEST_IMAGES.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
)

for image_path in image_files:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]

    results = model.predict(
        source=image,
        conf=0.25,
        imgsz=640,
        device="mps",
        verbose=False
    )

    result = results[0]

    combined_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    if result.masks is not None:

        for polygon in result.masks.xy:

            points = np.round(polygon).astype(
                np.int32
            )

            if len(points) >= 3:
                cv2.fillPoly(
                    combined_mask,
                    [points],
                    1
                )

    # Percentage of the full image covered by
    # predicted seagrass masks
    seagrass_pixels = np.count_nonzero(
        combined_mask
    )

    total_pixels = height * width

    coverage = (
        seagrass_pixels / total_pixels
    ) * 100

    overlay = image.copy()

    overlay[combined_mask == 1] = (
        0, 255, 0
    )

    visualization = cv2.addWeighted(
        image, 0.65,
        overlay, 0.35,
        0
    )

    cv2.putText(
        visualization,
        f"Predicted Seagrass Coverage: {coverage:.2f}%",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    output_path = OUTPUT / image_path.name

    cv2.imwrite(
        str(output_path),
        visualization
    )

    print(
        f"{image_path.name}: "
        f"{coverage:.2f}% predicted coverage"
    )

print("\nCoverage processing completed!")
print("Results saved to:", OUTPUT)
