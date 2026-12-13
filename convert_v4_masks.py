from pathlib import Path
import xml.etree.ElementTree as ET
import re

import cv2
import numpy as np
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"

OUTPUT = DATASET / "seagrass_masks_v4"

TASKS = {
    "pilot": {
        "xml": DATASET / "seagrass_annotation_v4/pilot/annotations.xml",
        "images": DATASET / "seagrass_annotation_pilot/images",
        "expected": 10,
    },
    "development": {
        "xml": DATASET / "seagrass_annotation_v4/development/annotations.xml",
        "images": DATASET / "seagrass_annotation_v2/development/images",
        "expected": 32,
    },
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

EXPECTED_IMAGES = 42


# ==========================================
# SESSION IDENTIFICATION
# ==========================================

def get_session(filename):

    match = re.match(
        r"(.+?)_frame_\d+",
        filename,
    )

    if match is None:
        raise ValueError(
            f"Cannot identify recording session: {filename}"
        )

    return match.group(1)


# ==========================================
# POLYGON CONVERSION
# ==========================================

def polygon_to_points(polygon, width, height):

    points = np.array(
        [
            [float(v) for v in point.split(",")]
            for point in polygon.attrib["points"].split(";")
        ],
        dtype=np.float64,
    )

    if len(points) < 3:
        raise ValueError("Invalid polygon")

    if not np.isfinite(points).all():
        raise ValueError("Invalid polygon coordinates")

    points = np.rint(points).astype(np.int32)

    points[:, 0] = np.clip(
        points[:, 0], 0, width - 1
    )

    points[:, 1] = np.clip(
        points[:, 1], 0, height - 1
    )

    return points


# ==========================================
# CREATE SEGMENTATION MASKS
# ==========================================

def create_masks(annotation, width, height):

    roi = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    seagrass = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    roi_count = 0
    seagrass_count = 0

    for polygon in annotation.findall("polygon"):

        label = polygon.attrib["label"]

        points = polygon_to_points(
            polygon,
            width,
            height,
        )

        if label == "survey_roi":

            cv2.fillPoly(
                roi,
                [points],
                255,
            )

            roi_count += 1

        elif label == "seagrass":

            cv2.fillPoly(
                seagrass,
                [points],
                255,
            )

            seagrass_count += 1

        else:

            raise ValueError(
                f"Unknown label: {label}"
            )

    if roi_count != 1:

        raise ValueError(
            f"Expected one ROI, found {roi_count}"
        )

    roi_pixels = int(
        np.count_nonzero(roi)
    )

    if roi_pixels == 0:
        raise ValueError("Empty survey ROI")

    raw_seagrass_pixels = int(
        np.count_nonzero(seagrass)
    )

    outside_pixels = int(
        np.logical_and(
            seagrass > 0,
            roi == 0,
        ).sum()
    )

    # Automatic ROI clipping

    clipped_seagrass = cv2.bitwise_and(
        seagrass,
        roi,
    )

    final_pixels = int(
        np.count_nonzero(clipped_seagrass)
    )

    remaining_outside = int(
        np.logical_and(
            clipped_seagrass > 0,
            roi == 0,
        ).sum()
    )

    if remaining_outside != 0:
        raise RuntimeError("ROI clipping failed")

    coverage = (
        100 * final_pixels / roi_pixels
    )

    outside_roi_percent = (
        100 * outside_pixels / roi_pixels
    )

    if raw_seagrass_pixels > 0:

        removed_seagrass_percent = (
            100 * outside_pixels
            / raw_seagrass_pixels
        )

    else:

        removed_seagrass_percent = 0.0

    return {
        "roi": roi,
        "seagrass": clipped_seagrass,
        "roi_pixels": roi_pixels,
        "raw_seagrass_pixels": raw_seagrass_pixels,
        "seagrass_pixels": final_pixels,
        "outside_pixels": outside_pixels,
        "outside_roi_percent": outside_roi_percent,
        "removed_seagrass_percent": removed_seagrass_percent,
        "remaining_outside_pixels": remaining_outside,
        "coverage": coverage,
        "roi_polygons": roi_count,
        "seagrass_polygons": seagrass_count,
    }


# ==========================================
# CREATE VISUAL OVERLAY
# ==========================================

def create_overlay(image, roi, seagrass, coverage):

    result = image.copy()

    selected = seagrass > 0

    color = np.array(
        [255, 0, 255],
        dtype=np.float32,
    )

    result[selected] = (
        0.45 * image[selected]
        + 0.55 * color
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

    cv2.rectangle(
        result,
        (0, 0),
        (result.shape[1], 42),
        (0, 0, 0),
        -1,
    )

    cv2.putText(
        result,
        f"V4 Ground Truth | Coverage: {coverage:.2f}%",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )

    return result


# ==========================================
# SAFE IMAGE SAVING
# ==========================================

def save_image(path, image):

    success = cv2.imwrite(
        str(path),
        image,
    )

    if not success:
        raise RuntimeError(
            f"Failed to save: {path}"
        )


# ==========================================
# MAIN CONVERSION
# ==========================================

def main():

    print("===== OCEAN-NET V4 MASK CONVERSION =====")

    if OUTPUT.exists():

        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    images_dir = OUTPUT / "images"
    roi_dir = OUTPUT / "roi_masks"
    seagrass_dir = OUTPUT / "seagrass_masks"
    overlay_dir = OUTPUT / "overlays"

    for folder in [
        images_dir,
        roi_dir,
        seagrass_dir,
        overlay_dir,
    ]:

        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    records = []

    processed_images = set()
    processed_stems = set()

    for task_name, config in TASKS.items():

        print(f"\n===== {task_name.upper()} =====")

        if not config["xml"].exists():

            raise FileNotFoundError(
                config["xml"]
            )

        root = ET.parse(
            config["xml"]
        ).getroot()

        annotations = root.findall("image")

        if len(annotations) != config["expected"]:

            raise ValueError(
                f"{task_name}: incorrect image count"
            )

        image_lookup = {}

        for path in config["images"].rglob("*"):

            if path.suffix.lower() in IMAGE_EXTENSIONS:

                if path.name in image_lookup:
                    raise ValueError(
                        f"Duplicate image file: {path.name}"
                    )

                image_lookup[path.name] = path

        for index, annotation in enumerate(annotations):

            name = Path(
                annotation.attrib["name"]
            ).name

            stem = Path(name).stem

            if name in processed_images:

                raise ValueError(
                    f"Duplicate image: {name}"
                )

            if stem in processed_stems:

                raise ValueError(
                    f"Duplicate image stem: {stem}"
                )

            processed_images.add(name)
            processed_stems.add(stem)

            if name not in image_lookup:

                raise FileNotFoundError(
                    f"Image not found: {name}"
                )

            image = cv2.imread(
                str(image_lookup[name])
            )

            if image is None:

                raise ValueError(
                    f"Cannot read image: {name}"
                )

            height, width = image.shape[:2]

            if width != int(annotation.attrib["width"]):

                raise ValueError(
                    f"Width mismatch: {name}"
                )

            if height != int(annotation.attrib["height"]):

                raise ValueError(
                    f"Height mismatch: {name}"
                )

            masks = create_masks(
                annotation,
                width,
                height,
            )

            roi = masks["roi"]
            seagrass = masks["seagrass"]

            # Preserve original image bytes

            import shutil

            shutil.copy2(
                image_lookup[name],
                images_dir / name,
            )

            save_image(
                roi_dir / f"{stem}.png",
                roi,
            )

            save_image(
                seagrass_dir / f"{stem}.png",
                seagrass,
            )

            overlay = create_overlay(
                image,
                roi,
                seagrass,
                masks["coverage"],
            )

            save_image(
                overlay_dir / f"{stem}.jpg",
                overlay,
            )

            records.append({
                "task": task_name,
                "image": name,
                "session": get_session(name),
                "width": width,
                "height": height,
                "roi_pixels": masks["roi_pixels"],
                "raw_seagrass_pixels": masks["raw_seagrass_pixels"],
                "seagrass_pixels": masks["seagrass_pixels"],
                "outside_pixels_removed": masks["outside_pixels"],
                "outside_pixels_percent_of_roi": masks["outside_roi_percent"],
                "removed_seagrass_percent": masks["removed_seagrass_percent"],
                "remaining_outside_pixels": masks["remaining_outside_pixels"],
                "coverage_percent": masks["coverage"],
                "seagrass_polygons": masks["seagrass_polygons"],
                "positive_image": int(
                    masks["seagrass_pixels"] > 0
                ),
            })

            print(
                f"Image {index:02d} | "
                f"Coverage: {masks['coverage']:.2f}% | "
                f"Clipped: {masks['outside_pixels']} px | "
                f"ROI equivalent: "
                f"{masks['outside_roi_percent']:.4f}%"
            )

    df = pd.DataFrame(records)

    if len(df) != EXPECTED_IMAGES:

        raise ValueError(
            f"Expected {EXPECTED_IMAGES}, found {len(df)}"
        )

    if df["remaining_outside_pixels"].sum() != 0:

        raise RuntimeError(
            "Seagrass pixels remain outside ROI"
        )

    df.to_csv(
        OUTPUT / "ground_truth_coverage.csv",
        index=False,
    )

    clipping_report = df[
        df["outside_pixels_removed"] > 0
    ].sort_values(
        "outside_pixels_percent_of_roi",
        ascending=False,
    )

    clipping_report.to_csv(
        OUTPUT / "roi_clipping_report.csv",
        index=False,
    )

    summary = {
        "total_images": len(df),
        "recording_sessions": df["session"].nunique(),
        "positive_images": int(df["positive_image"].sum()),
        "empty_images": int(
            (df["positive_image"] == 0).sum()
        ),
        "total_seagrass_polygons": int(
            df["seagrass_polygons"].sum()
        ),
        "mean_coverage_percent": df["coverage_percent"].mean(),
        "median_coverage_percent": df["coverage_percent"].median(),
        "maximum_coverage_percent": df["coverage_percent"].max(),
        "images_requiring_clipping": len(clipping_report),
        "total_pixels_removed": int(
            df["outside_pixels_removed"].sum()
        ),
        "maximum_outside_percent_of_roi": (
            df["outside_pixels_percent_of_roi"].max()
        ),
        "maximum_removed_seagrass_percent": (
            df["removed_seagrass_percent"].max()
        ),
        "remaining_outside_pixels": int(
            df["remaining_outside_pixels"].sum()
        ),
    }

    pd.DataFrame([summary]).to_csv(
        OUTPUT / "conversion_summary.csv",
        index=False,
    )

    print("\n===== CONVERSION SUMMARY =====")

    for key, value in summary.items():

        if isinstance(value, (float, np.floating)):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print("\n===== TOP ROI CLIPPING CASES =====")

    print(
        clipping_report[
            [
                "image",
                "outside_pixels_removed",
                "outside_pixels_percent_of_roi",
                "removed_seagrass_percent",
            ]
        ].head(5).to_string(index=False)
    )

    print("\n===== DATASET VERIFICATION =====")

    for folder in [
        images_dir,
        roi_dir,
        seagrass_dir,
        overlay_dir,
    ]:

        count = len([
            p for p in folder.iterdir()
            if p.is_file()
        ])

        if count != EXPECTED_IMAGES:

            raise RuntimeError(
                f"Incorrect file count in {folder}"
            )

        print(f"{folder.name}: {count} files | PASS")

    print("\n===== FINAL STATUS =====")

    print("Binary masks: GENERATED")
    print("ROI clipping: PASS")
    print("Remaining outside ROI pixels: 0")
    print("Original V2 dataset: PRESERVED")
    print("Previous reserved test: NOT LOADED")
    print("Dataset split: NOT CREATED")
    print("Model training: NOT STARTED")
    print(f"Output: {OUTPUT}")

    print("\nV4 MASK CONVERSION COMPLETED")


if __name__ == "__main__":
    main()