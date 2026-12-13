from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
OUTPUT = ROOT / "runs" / "annotation_audit_v4"

TASKS = {
    "pilot": {
        "old": DATASET / "seagrass_annotation_pilot" / "annotations.xml",
        "new": DATASET / "seagrass_annotation_v4" / "pilot" / "annotations.xml",
        "images": DATASET / "seagrass_annotation_pilot" / "images",
        "expected": 10,
    },
    "development": {
        "old": DATASET / "seagrass_annotation_v2" / "development" / "annotations.xml",
        "new": DATASET / "seagrass_annotation_v4" / "development" / "annotations.xml",
        "images": DATASET / "seagrass_annotation_v2" / "development" / "images",
        "expected": 32,
    },
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_LABELS = {"seagrass", "survey_roi"}


def load_annotations(xml_path):
    if not xml_path.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {xml_path}"
        )

    root = ET.parse(xml_path).getroot()
    annotations = {}

    for image in root.findall("image"):
        name = Path(image.attrib["name"]).name

        if name in annotations:
            raise ValueError(f"Duplicate image: {name}")

        annotations[name] = {
            "width": int(image.attrib["width"]),
            "height": int(image.attrib["height"]),
            "polygons": image.findall("polygon"),
        }

        for shape in image:
            if shape.tag != "polygon":
                raise ValueError(
                    f"{name}: unsupported shape {shape.tag}"
                )

    return annotations


def create_masks(annotation, name):
    width = annotation["width"]
    height = annotation["height"]

    roi = np.zeros((height, width), dtype=np.uint8)
    seagrass = np.zeros((height, width), dtype=np.uint8)

    roi_count = 0
    seagrass_count = 0

    for polygon in annotation["polygons"]:
        label = polygon.attrib["label"]

        if label not in ALLOWED_LABELS:
            raise ValueError(
                f"{name}: unexpected label {label}"
            )

        points = np.array(
            [
                [float(value) for value in point.split(",")]
                for point in polygon.attrib["points"].split(";")
            ],
            dtype=np.float64,
        )

        if len(points) < 3:
            raise ValueError(
                f"{name}: polygon has fewer than 3 points"
            )

        if not np.isfinite(points).all():
            raise ValueError(
                f"{name}: invalid polygon coordinates"
            )

        points = np.rint(points).astype(np.int32)

        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)

        if cv2.contourArea(points) <= 0:
            raise ValueError(
                f"{name}: degenerate polygon"
            )

        if label == "survey_roi":
            cv2.fillPoly(roi, [points], 1)
            roi_count += 1

        elif label == "seagrass":
            cv2.fillPoly(seagrass, [points], 1)
            seagrass_count += 1

    if roi_count != 1:
        raise ValueError(
            f"{name}: expected 1 ROI, found {roi_count}"
        )

    roi_pixels = int(roi.sum())

    if roi_pixels == 0:
        raise ValueError(f"{name}: empty ROI")

    outside_pixels = int(
        np.logical_and(seagrass == 1, roi == 0).sum()
    )

    seagrass = np.logical_and(
        seagrass == 1,
        roi == 1
    ).astype(np.uint8)

    coverage = 100 * seagrass.sum() / roi_pixels

    return {
        "roi": roi,
        "seagrass": seagrass,
        "coverage": float(coverage),
        "roi_count": roi_count,
        "seagrass_count": seagrass_count,
        "outside_pixels": outside_pixels,
    }


def calculate_iou(mask_a, mask_b):
    intersection = np.logical_and(
        mask_a, mask_b
    ).sum()

    union = np.logical_or(
        mask_a, mask_b
    ).sum()

    if union == 0:
        return np.nan

    return float(intersection / union)


def create_overlay(image, mask, roi, title):
    result = image.copy()

    color_layer = np.zeros_like(image)
    color_layer[mask == 1] = (255, 0, 255)

    selected = mask == 1

    result[selected] = (
        0.45 * image[selected]
        + 0.55 * color_layer[selected]
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        roi.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    cv2.drawContours(
        result,
        contours,
        -1,
        (0, 255, 0),
        2,
    )

    result = cv2.resize(result, (640, 480))

    cv2.rectangle(
        result,
        (0, 0),
        (640, 42),
        (0, 0, 0),
        -1,
    )

    cv2.putText(
        result,
        title,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )

    return result


def create_difference_overlay(image, old_mask, new_mask):
    result = image.copy()

    old_only = np.logical_and(
        old_mask == 1,
        new_mask == 0,
    )

    new_only = np.logical_and(
        old_mask == 0,
        new_mask == 1,
    )

    agreement = np.logical_and(
        old_mask == 1,
        new_mask == 1,
    )

    colors = np.zeros_like(image)

    colors[old_only] = (0, 0, 255)
    colors[new_only] = (255, 0, 0)
    colors[agreement] = (0, 255, 0)

    selected = np.logical_or(
        old_mask == 1,
        new_mask == 1,
    )

    result[selected] = (
        0.40 * image[selected]
        + 0.60 * colors[selected]
    ).astype(np.uint8)

    result = cv2.resize(result, (640, 480))

    cv2.rectangle(
        result,
        (0, 0),
        (640, 42),
        (0, 0, 0),
        -1,
    )

    cv2.putText(
        result,
        "Red: Removed | Blue: Added | Green: Shared",
        (10, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )

    return result


def main():
    print("===== OCEAN-NET ANNOTATION AUDIT V4 =====")

    if OUTPUT.exists():
        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    OUTPUT.mkdir(parents=True)

    visual_dir = OUTPUT / "visual_comparison"
    visual_dir.mkdir()

    records = []
    issues = []

    for task_name, config in TASKS.items():

        print(f"\n===== {task_name.upper()} =====")

        old_annotations = load_annotations(config["old"])
        new_annotations = load_annotations(config["new"])

        print(f"Old images: {len(old_annotations)}")
        print(f"New images: {len(new_annotations)}")
        print(f"Expected images: {config['expected']}")

        if len(old_annotations) != config["expected"]:
            raise ValueError(
                f"{task_name}: incorrect old image count"
            )

        if len(new_annotations) != config["expected"]:
            raise ValueError(
                f"{task_name}: incorrect new image count"
            )

        if set(old_annotations) != set(new_annotations):
            missing = set(old_annotations) - set(new_annotations)
            extra = set(new_annotations) - set(old_annotations)

            raise ValueError(
                f"Image mismatch in {task_name}\n"
                f"Missing: {missing}\n"
                f"Extra: {extra}"
            )

        task_visual_dir = visual_dir / task_name
        task_visual_dir.mkdir()

        image_lookup = {}

        for path in config["images"].rglob("*"):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                if path.name in image_lookup:
                    raise ValueError(
                        f"Duplicate image file: {path.name}"
                    )

                image_lookup[path.name] = path

        for index, name in enumerate(sorted(new_annotations)):

            old = old_annotations[name]
            new = new_annotations[name]

            if (
                old["width"] != new["width"]
                or old["height"] != new["height"]
            ):
                raise ValueError(
                    f"Image dimensions changed: {name}"
                )

            if name not in image_lookup:
                raise FileNotFoundError(
                    f"Original image missing: {name}"
                )

            image = cv2.imread(str(image_lookup[name]))

            if image is None:
                raise ValueError(
                    f"Cannot read image: {name}"
                )

            if image.shape[:2] != (
                new["height"], new["width"]
            ):
                raise ValueError(
                    f"Image size mismatch: {name}"
                )

            old_masks = create_masks(old, name)
            new_masks = create_masks(new, name)

            old_coverage = old_masks["coverage"]
            new_coverage = new_masks["coverage"]

            difference = new_coverage - old_coverage

            mask_iou = calculate_iou(
                old_masks["seagrass"],
                new_masks["seagrass"],
            )

            roi_iou = calculate_iou(
                old_masks["roi"],
                new_masks["roi"],
            )

            if new_masks["outside_pixels"] > 0:
                issues.append({
                    "task": task_name,
                    "image": name,
                    "issue": "Seagrass pixels outside ROI",
                    "pixels": new_masks["outside_pixels"],
                })

            records.append({
                "task": task_name,
                "image": name,
                "old_polygons": old_masks["seagrass_count"],
                "new_polygons": new_masks["seagrass_count"],
                "polygon_difference": (
                    new_masks["seagrass_count"]
                    - old_masks["seagrass_count"]
                ),
                "old_coverage": old_coverage,
                "new_coverage": new_coverage,
                "coverage_difference_pp": difference,
                "absolute_difference_pp": abs(difference),
                "annotation_iou": mask_iou,
                "roi_iou": roi_iou,
                "old_outside_pixels": old_masks["outside_pixels"],
                "new_outside_pixels": new_masks["outside_pixels"],
            })

            original = cv2.resize(image, (640, 480))

            old_overlay = create_overlay(
                image,
                old_masks["seagrass"],
                old_masks["roi"],
                f"OLD | Coverage: {old_coverage:.2f}%",
            )

            new_overlay = create_overlay(
                image,
                new_masks["seagrass"],
                new_masks["roi"],
                f"V4 | Coverage: {new_coverage:.2f}%",
            )

            difference_overlay = create_difference_overlay(
                image,
                old_masks["seagrass"],
                new_masks["seagrass"],
            )

            top = np.hstack([original, old_overlay])
            bottom = np.hstack([
                new_overlay,
                difference_overlay,
            ])

            comparison = np.vstack([top, bottom])

            saved = cv2.imwrite(
                str(
                    task_visual_dir
                    / f"comparison_{index:02d}.jpg"
                ),
                comparison,
            )

            if not saved:
                raise RuntimeError(
                    f"Failed to save comparison: {name}"
                )

            print(
                f"Image {index:02d} | "
                f"Old: {old_coverage:.2f}% | "
                f"New: {new_coverage:.2f}% | "
                f"Change: {difference:+.2f} pp | "
                f"IoU: {mask_iou:.4f}"
            )

    df = pd.DataFrame(records)

    if len(df) != 42:
        raise ValueError(
            f"Expected 42 images, found {len(df)}"
        )

    if df["image"].duplicated().any():
        raise ValueError(
            "Duplicate images across tasks"
        )

    df.to_csv(
        OUTPUT / "annotation_comparison.csv",
        index=False,
    )

    summary = {
        "total_images": len(df),
        "old_total_polygons": int(df["old_polygons"].sum()),
        "new_total_polygons": int(df["new_polygons"].sum()),
        "old_positive_images": int(
            (df["old_coverage"] > 0).sum()
        ),
        "new_positive_images": int(
            (df["new_coverage"] > 0).sum()
        ),
        "old_empty_images": int(
            (df["old_coverage"] == 0).sum()
        ),
        "new_empty_images": int(
            (df["new_coverage"] == 0).sum()
        ),
        "old_mean_coverage": df["old_coverage"].mean(),
        "new_mean_coverage": df["new_coverage"].mean(),
        "mean_coverage_change_pp": (
            df["coverage_difference_pp"].mean()
        ),
        "mean_absolute_change_pp": (
            df["absolute_difference_pp"].mean()
        ),
        "mean_annotation_iou": df["annotation_iou"].mean(),
        "mean_roi_iou": df["roi_iou"].mean(),
        "images_with_increased_coverage": int(
            (df["coverage_difference_pp"] > 0).sum()
        ),
        "images_with_decreased_coverage": int(
            (df["coverage_difference_pp"] < 0).sum()
        ),
        "images_with_unchanged_coverage": int(
            (df["coverage_difference_pp"] == 0).sum()
        ),
        "images_with_outside_roi_pixels": int(
            (df["new_outside_pixels"] > 0).sum()
        ),
    }

    pd.DataFrame([summary]).to_csv(
        OUTPUT / "audit_summary.csv",
        index=False,
    )

    pd.DataFrame(
        issues,
        columns=["task", "image", "issue", "pixels"],
    ).to_csv(
        OUTPUT / "annotation_issues.csv",
        index=False,
    )

    df.sort_values(
        "absolute_difference_pp",
        ascending=False,
    ).to_csv(
        OUTPUT / "largest_annotation_changes.csv",
        index=False,
    )

    print("\n===== ANNOTATION SUMMARY =====")

    for key, value in summary.items():
        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\n===== LARGEST ANNOTATION CHANGES =====")

    print(
        df.nlargest(
            10,
            "absolute_difference_pp",
        )[
            [
                "task",
                "image",
                "old_coverage",
                "new_coverage",
                "coverage_difference_pp",
                "annotation_iou",
            ]
        ].to_string(index=False)
    )

    print("\n===== FINAL STATUS =====")
    print("Image matching: PASS")
    print("ROI structure: PASS")
    print("Expected image count: PASS")
    print(f"Outside ROI warnings: {len(issues)}")
    print("Original annotations: PRESERVED")
    print("Reserved test: NOT LOADED")
    print(f"Results: {OUTPUT}")
    print("\nANNOTATION AUDIT V4 COMPLETED")


if __name__ == "__main__":
    main()