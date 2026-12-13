
from pathlib import Path
import cv2
import numpy as np
import csv

BASE = Path(__file__).resolve().parent
DATASET = BASE / "dataset/seagrass_grouped"

OUTPUT = BASE / "runs/seagrass_annotation_audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

rows = []

for split in ["train", "valid", "test"]:

    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    for image_path in sorted(image_dir.iterdir()):

        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png"
        ]:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        h, w = image.shape[:2]

        mask = np.zeros((h, w), dtype=np.uint8)

        label_path = (
            label_dir / f"{image_path.stem}.txt"
        )

        instances = 0

        if label_path.exists():

            for line in label_path.read_text().splitlines():

                values = list(map(float, line.split()))

                if len(values) < 7:
                    continue

                coords = np.array(
                    values[1:], dtype=np.float32
                ).reshape(-1, 2)

                coords[:, 0] *= w
                coords[:, 1] *= h

                polygon = coords.astype(np.int32)

                cv2.fillPoly(mask, [polygon], 255)

                instances += 1

        coverage = np.mean(mask > 0) * 100

        rows.append({
            "split": split,
            "image": image_path.name,
            "instances": instances,
            "gt_coverage_percent": round(coverage, 2)
        })

        if coverage > 0:

            overlay = image.copy()

            colored = np.zeros_like(image)
            colored[:] = (255, 0, 0)

            blended = cv2.addWeighted(
                image, 0.55,
                colored, 0.45,
                0
            )

            overlay[mask > 0] = blended[mask > 0]

            comparison = np.hstack([
                image, overlay
            ])

            save_dir = OUTPUT / split
            save_dir.mkdir(exist_ok=True)

            cv2.imwrite(
                str(save_dir / image_path.name),
                comparison
            )

csv_path = OUTPUT / "annotation_audit.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "split",
            "image",
            "instances",
            "gt_coverage_percent"
        ]
    )

    writer.writeheader()
    writer.writerows(rows)

print("\n===== ANNOTATION AUDIT =====")

for split in ["train", "valid", "test"]:

    subset = [
        r for r in rows
        if r["split"] == split
    ]

    positive = [
        r for r in subset
        if r["instances"] > 0
    ]

    large_masks = [
        r for r in positive
        if r["gt_coverage_percent"] >= 35
    ]

    print(f"\n{split.upper()}")
    print("Total images:", len(subset))
    print("Positive images:", len(positive))
    print("Masks covering >=35% of image:",
          len(large_masks))

    if positive:
        print(
            "Mean positive GT coverage:",
            round(
                np.mean([
                    r["gt_coverage_percent"]
                    for r in positive
                ]),
                2
            ),
            "%"
        )

print("\nSaved CSV:", csv_path)
print("Saved visualizations:", OUTPUT)
print("\nAnnotation audit completed!")
