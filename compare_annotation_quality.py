from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

PILOT = ROOT / "dataset/seagrass_annotation_pilot"
ORIGINAL = ROOT / "dataset/seagrass_grouped/train/labels"

OUTPUT = ROOT / "runs/annotation_comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)

results = []

print("===== ANNOTATION MISMATCH ANALYSIS =====")

images = sorted(
    p for p in (PILOT / "images").iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

for index, image_path in enumerate(images):

    stem = image_path.stem
    image = cv2.imread(str(image_path))

    h, w = image.shape[:2]

    roi = cv2.imread(
        str(PILOT / "roi_masks" / f"{stem}.png"),
        cv2.IMREAD_GRAYSCALE
    ) > 0

    manual = cv2.imread(
        str(PILOT / "seagrass_masks" / f"{stem}.png"),
        cv2.IMREAD_GRAYSCALE
    ) > 0

    original = np.zeros((h, w), dtype=np.uint8)

    label_path = ORIGINAL / f"{stem}.txt"

    if not label_path.exists():
        print(f"Missing label: {stem}")
        continue

    for line in label_path.read_text().splitlines():

        values = line.split()

        if len(values) < 7:
            continue

        if int(values[0]) != 0:
            continue

        points = np.array(
            values[1:], dtype=float
        ).reshape(-1, 2)

        points[:, 0] *= w
        points[:, 1] *= h

        points = np.rint(points).astype(np.int32)

        cv2.fillPoly(original, [points], 255)

    original = (original > 0) & roi
    manual = manual & roi

    roi_pixels = np.count_nonzero(roi)

    original_cov = (
        100 * np.count_nonzero(original) / roi_pixels
    )

    manual_cov = (
        100 * np.count_nonzero(manual) / roi_pixels
    )

    difference = original_cov - manual_cov

    intersection = np.count_nonzero(original & manual)
    union = np.count_nonzero(original | manual)

    iou = intersection / union if union else np.nan

    results.append({
        "image": image_path.name,
        "original_coverage": original_cov,
        "manual_coverage": manual_cov,
        "difference_pp": difference,
        "iou": iou
    })

    # Create visual comparison
    old_overlay = image.copy()
    new_overlay = image.copy()

    old_overlay[original] = (255, 0, 0)
    new_overlay[manual] = (255, 0, 255)

    old_overlay = cv2.addWeighted(
        image, 0.5, old_overlay, 0.5, 0
    )

    new_overlay = cv2.addWeighted(
        image, 0.5, new_overlay, 0.5, 0
    )

    cv2.putText(
        old_overlay,
        f"Original: {original_cov:.2f}%",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    cv2.putText(
        new_overlay,
        f"Manual: {manual_cov:.2f}%",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    comparison = np.hstack([
        image,
        old_overlay,
        new_overlay
    ])

    cv2.imwrite(
        str(OUTPUT / f"{index:02d}_{stem}.jpg"),
        comparison
    )

    print(
        f"Image {index} | "
        f"Original: {original_cov:.2f}% | "
        f"Manual: {manual_cov:.2f}% | "
        f"Difference: {difference:+.2f} pp | "
        f"IoU: {iou:.4f}"
    )

df = pd.DataFrame(results)

if df.empty:
    raise RuntimeError("No images compared")

df.to_csv(
    OUTPUT / "annotation_comparison.csv",
    index=False
)

print("\n===== FINAL SUMMARY =====")
print(f"Images compared: {len(df)}")
print(f"Mean original coverage: {df['original_coverage'].mean():.2f}%")
print(f"Mean manual coverage: {df['manual_coverage'].mean():.2f}%")
print(f"Mean difference: {df['difference_pp'].mean():+.2f} pp")
print(f"Mean absolute difference: {df['difference_pp'].abs().mean():.2f} pp")
print(f"Mean annotation IoU: {df['iou'].mean():.4f}")

print("\nSaved to:", OUTPUT)
print("Annotation comparison completed!")