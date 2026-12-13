
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent

STEM = (
    "kristineberg_1709_1_2_frame_68_jpg"
    ".rf.f433c6079e22c4aba2d9f9ce65d15e49"
)

DATASET = ROOT / "dataset/seagrass/test"

IMAGE = DATASET / "images" / f"{STEM}.jpg"
LABEL = DATASET / "labels" / f"{STEM}.txt"

OUTPUT = ROOT / "runs/annotation_audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE))

if image is None:
    raise RuntimeError("Image not found")

h, w = image.shape[:2]

mask = np.zeros((h, w), dtype=np.uint8)

print("===== ORIGINAL ANNOTATION AUDIT =====")
print("Image:", IMAGE.name)
print("Resolution:", w, "x", h)

for line in LABEL.read_text().splitlines():

    values = line.split()

    if not values:
        continue

    class_id = int(values[0])

    if class_id != 11:
        continue

    points = np.array(
        values[1:],
        dtype=np.float32
    ).reshape(-1, 2)

    points[:, 0] *= w
    points[:, 1] *= h

    points = np.round(points).astype(np.int32)

    cv2.fillPoly(mask, [points], 255)

    print("Class:", class_id)
    print("Species label: Zostera marina")
    print("Polygon vertices:", len(points))

overlay = image.copy()

overlay[mask > 0] = (
    0.55 * image[mask > 0].astype(np.float32)
    + 0.45 * np.array([255, 0, 255])
).astype(np.uint8)

contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

cv2.drawContours(
    overlay,
    contours,
    -1,
    (255, 255, 0),
    2
)

coverage = 100 * np.count_nonzero(mask) / mask.size

print(f"Original full-image coverage: {coverage:.2f}%")

comparison = np.hstack([
    image,
    overlay,
    cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
])

output_path = OUTPUT / "original_annotation_comparison.png"

if not cv2.imwrite(str(output_path), comparison):
    raise RuntimeError("Cannot save comparison")

print("Saved to:", output_path)
print("===== AUDIT COMPLETE =====")

