from pathlib import Path
import xml.etree.ElementTree as ET
import shutil

import cv2
import numpy as np
import pandas as pd

from convert_v4_masks import (
    create_masks,
    create_overlay,
    save_image,
    get_session,
)


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"

SOURCE = (
    DATASET / "seagrass_annotation_v4_expansion"
)

OUTPUT = (
    DATASET / "seagrass_masks_v4_expansion"
)

EXISTING = (
    DATASET / "seagrass_masks_v4"
)

XML = SOURCE / "annotations.xml"

EXPECTED_IMAGES = 38

EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ==========================================
# MAIN
# ==========================================

def main():

    print("===== OCEAN-NET V4 EXPANSION CONVERSION =====")

    if OUTPUT.exists():
        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    root = ET.parse(XML).getroot()
    annotations = root.findall("image")

    if len(annotations) != EXPECTED_IMAGES:
        raise ValueError("Incorrect annotation count")

    manifest = pd.read_csv(
        SOURCE / "selection_manifest.csv"
    )

    protected = pd.read_csv(
        SOURCE / "protected_sessions.csv"
    )

    protected_sessions = set(
        protected["session"]
    )

    expected_names = set(
        manifest["image"]
    )

    annotated_names = [
        Path(a.attrib["name"]).name
        for a in annotations
    ]

    if len(set(annotated_names)) != EXPECTED_IMAGES:
        raise ValueError("Duplicate annotations")

    if set(annotated_names) != expected_names:
        raise ValueError(
            "Annotations do not match selection manifest"
        )

    image_lookup = {
        p.name: p
        for p in (SOURCE / "images").iterdir()
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    }

    if set(image_lookup) != expected_names:
        raise ValueError(
            "Image files do not match selection manifest"
        )

    existing_names = {
        p.name.split(".rf.")[0]
        for p in (EXISTING / "images").iterdir()
        if p.suffix.lower() in EXTENSIONS
    }

    new_frames = {
        name.split(".rf.")[0]
        for name in annotated_names
    }

    if len(new_frames) != EXPECTED_IMAGES:
        raise ValueError("Duplicate source frames")

    if new_frames & existing_names:
        raise RuntimeError(
            "Existing development frame overlap"
        )

    sessions = {
        get_session(name)
        for name in annotated_names
    }

    if sessions & protected_sessions:
        raise RuntimeError(
            "Protected session overlap detected"
        )

    print("Annotation matching: PASS")
    print("Image matching: PASS")
    print("Protected session overlap: 0")
    print("Duplicate frame overlap: 0")

    images_dir = OUTPUT / "images"
    roi_dir = OUTPUT / "roi_masks"
    mask_dir = OUTPUT / "seagrass_masks"
    overlay_dir = OUTPUT / "overlays"

    for folder in [
        images_dir,
        roi_dir,
        mask_dir,
        overlay_dir,
    ]:
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    records = []

    # ======================================
    # CONVERT ANNOTATIONS
    # ======================================

    print("\n===== MASK CONVERSION =====")

    for index, annotation in enumerate(annotations):

        name = Path(
            annotation.attrib["name"]
        ).name

        stem = Path(name).stem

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

        for child in annotation:

            if child.tag not in {
                "polygon",
                "tag",
            }:
                raise ValueError(
                    f"Unexpected annotation shape: "
                    f"{name} | {child.tag}"
                )

        for polygon in annotation.findall("polygon"):

            points = np.array(
                [
                    [float(v) for v in p.split(",")]
                    for p in polygon.attrib[
                        "points"
                    ].split(";")
                ],
                dtype=np.float64,
            )

            if len(points) < 3:
                raise ValueError(
                    f"Invalid polygon: {name}"
                )

            if not np.isfinite(points).all():
                raise ValueError(
                    f"Invalid coordinates: {name}"
                )

            points = np.rint(points).astype(
                np.int32
            )

            points[:, 0] = np.clip(
                points[:, 0], 0, width - 1
            )

            points[:, 1] = np.clip(
                points[:, 1], 0, height - 1
            )

            if cv2.contourArea(points) <= 0:
                raise ValueError(
                    f"Degenerate polygon: {name}"
                )

        masks = create_masks(
            annotation,
            width,
            height,
        )

        roi = masks["roi"]
        seagrass = masks["seagrass"]

        shutil.copy2(
            image_lookup[name],
            images_dir / name,
        )

        save_image(
            roi_dir / f"{stem}.png",
            roi,
        )

        save_image(
            mask_dir / f"{stem}.png",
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
            "task": "expansion",
            "image": name,
            "session": get_session(name),
            "width": width,
            "height": height,
            "roi_pixels": masks["roi_pixels"],
            "raw_seagrass_pixels":
                masks["raw_seagrass_pixels"],
            "seagrass_pixels":
                masks["seagrass_pixels"],
            "outside_pixels_removed":
                masks["outside_pixels"],
            "outside_pixels_percent_of_roi":
                masks["outside_roi_percent"],
            "removed_seagrass_percent":
                masks["removed_seagrass_percent"],
            "remaining_outside_pixels":
                masks["remaining_outside_pixels"],
            "coverage_percent":
                masks["coverage"],
            "seagrass_polygons":
                masks["seagrass_polygons"],
            "positive_image": int(
                masks["seagrass_pixels"] > 0
            ),
        })

        print(
            f"Image {index:02d} | "
            f"Coverage: {masks['coverage']:.2f}% | "
            f"Polygons: "
            f"{masks['seagrass_polygons']} | "
            f"Clipped: "
            f"{masks['outside_pixels']} px"
        )

    # ======================================
    # SAVE RESULTS
    # ======================================

    df = pd.DataFrame(records)

    df.to_csv(
        OUTPUT / "ground_truth_coverage.csv",
        index=False,
    )

    clipping = df[
        df["outside_pixels_removed"] > 0
    ].sort_values(
        "outside_pixels_percent_of_roi",
        ascending=False,
    )

    clipping.to_csv(
        OUTPUT / "roi_clipping_report.csv",
        index=False,
    )

    # Empty masks require visual review.
    # Empty annotation does not automatically
    # prove absence of seagrass.

    empty = df[
        df["positive_image"] == 0
    ].copy()

    empty["review_status"] = "pending"

    empty.to_csv(
        OUTPUT / "empty_image_review.csv",
        index=False,
    )

    # ======================================
    # SUMMARY
    # ======================================

    summary = {
        "total_images": len(df),
        "recording_sessions":
            df["session"].nunique(),
        "positive_images":
            int(df["positive_image"].sum()),
        "empty_images":
            len(empty),
        "total_seagrass_polygons":
            int(df["seagrass_polygons"].sum()),
        "mean_coverage_percent":
            df["coverage_percent"].mean(),
        "median_coverage_percent":
            df["coverage_percent"].median(),
        "maximum_coverage_percent":
            df["coverage_percent"].max(),
        "images_requiring_clipping":
            len(clipping),
        "total_pixels_removed":
            int(df["outside_pixels_removed"].sum()),
        "maximum_outside_percent_of_roi":
            df["outside_pixels_percent_of_roi"].max(),
        "remaining_outside_pixels":
            int(df["remaining_outside_pixels"].sum()),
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

    print("\n===== EMPTY IMAGES FOR REVIEW =====")

    for name in empty["image"]:
        print(name)

    print("\n===== DATASET VERIFICATION =====")

    for folder in [
        images_dir,
        roi_dir,
        mask_dir,
        overlay_dir,
    ]:

        count = len([
            p for p in folder.iterdir()
            if p.is_file()
        ])

        if count != EXPECTED_IMAGES:
            raise RuntimeError(
                f"Incorrect file count: {folder}"
            )

        print(
            f"{folder.name}: {count} files | PASS"
        )

    if summary["remaining_outside_pixels"] != 0:
        raise RuntimeError("ROI clipping failed")

    print("\n===== FINAL STATUS =====")

    print("Mask conversion: PASS")
    print("ROI clipping: PASS")
    print("Protected sessions: PRESERVED")
    print("Existing 42 masks: PRESERVED")
    print("Empty image review: PENDING")
    print("Dataset merge: NOT STARTED")
    print("Model training: NOT STARTED")

    print(f"\nOutput: {OUTPUT}")

    print("\nV4 EXPANSION CONVERSION COMPLETED")


if __name__ == "__main__":
    main()