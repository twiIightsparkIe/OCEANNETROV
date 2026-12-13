from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import csv

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "dataset/seagrass_annotation_pilot"
XML_PATH = DATASET / "annotations.xml"

ROI_DIR = DATASET / "roi_masks"
MASK_DIR = DATASET / "seagrass_masks"
OVERLAY_DIR = DATASET / "overlays"

for folder in [ROI_DIR, MASK_DIR, OVERLAY_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

root = ET.parse(XML_PATH).getroot()
results = []

print("===== OCEAN-NET MASK CONVERSION =====")

for img in root.findall("image"):

    name = img.get("name")
    stem = Path(name).stem

    width = int(img.get("width"))
    height = int(img.get("height"))

    image = cv2.imread(str(DATASET / "images" / name))

    if image is None:
        raise ValueError(f"Cannot read image: {name}")

    if image.shape[:2] != (height, width):
        raise ValueError(f"Image size mismatch: {name}")

    roi_mask = np.zeros((height, width), dtype=np.uint8)
    grass_mask = np.zeros((height, width), dtype=np.uint8)

    for polygon in img.findall("polygon"):

        label = polygon.get("label")

        points = [
            [float(v) for v in p.split(",")]
            for p in polygon.get("points").split(";")
        ]

        points = np.rint(points).astype(np.int32)

        if label == "survey_roi":
            cv2.fillPoly(roi_mask, [points], 255)

        elif label == "seagrass":
            cv2.fillPoly(grass_mask, [points], 255)

    # Keep only seagrass inside the survey ROI
    grass_mask = cv2.bitwise_and(grass_mask, roi_mask)

    roi_pixels = np.count_nonzero(roi_mask)
    grass_pixels = np.count_nonzero(grass_mask)

    if roi_pixels == 0:
        raise ValueError(f"Empty ROI: {name}")

    coverage = 100 * grass_pixels / roi_pixels

    # Save binary masks
    cv2.imwrite(
        str(ROI_DIR / f"{stem}.png"),
        roi_mask
    )

    cv2.imwrite(
        str(MASK_DIR / f"{stem}.png"),
        grass_mask
    )

    # Create visual overlay
    overlay = image.copy()

    overlay[grass_mask > 0] = (255, 0, 255)

    overlay = cv2.addWeighted(
        image, 0.6, overlay, 0.4, 0
    )

    contours, _ = cv2.findContours(
        roi_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        overlay, contours, -1, (0, 255, 0), 2
    )

    cv2.putText(
        overlay,
        f"Coverage: {coverage:.2f}%",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.imwrite(
        str(OVERLAY_DIR / f"{stem}.jpg"),
        overlay
    )

    results.append([
        name,
        roi_pixels,
        grass_pixels,
        round(coverage, 4)
    ])

    print(
        f"Frame {img.get('id')} | "
        f"Coverage: {coverage:.2f}%"
    )

with open(
    DATASET / "ground_truth_coverage.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "image",
        "roi_pixels",
        "seagrass_pixels",
        "coverage_percent"
    ])

    writer.writerows(results)

print("\n===== CONVERSION COMPLETE =====")
print(f"Images processed: {len(results)}")
print("ROI masks saved")
print("Seagrass masks saved")
print("Visual overlays saved")
print("Ground truth CSV saved")