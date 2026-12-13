
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import pandas as pd
import re

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

SOURCES = {
    "pilot": ROOT / "dataset/seagrass_annotation_pilot",
    "development": ROOT / "dataset/seagrass_annotation_v2/development",
    "reserved_test": ROOT / "dataset/seagrass_annotation_v2/reserved_test"
}

OUTPUT = ROOT / "dataset/seagrass_masks_v2"

EXPECTED = {
    "pilot": 10,
    "development": 32,
    "reserved_test": 8
}

records = []

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def get_session(name):
    return re.split(r"_frame_\d+", name)[0]


def polygon_to_mask(polygons, height, width):

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    for polygon in polygons:

        points = np.array([
            list(map(float, point.split(",")))
            for point in polygon.attrib["points"].split(";")
        ])

        points = np.round(points).astype(np.int32)

        cv2.fillPoly(mask, [points], 255)

    return mask


def save_image(path, image):

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Cannot save: {path}")


# ==========================================
# MASK CONVERSION
# ==========================================

print("===== OCEAN-NET MASK CONVERSION V2 =====")

for split, source in SOURCES.items():

    print(f"\n===== {split.upper()} =====")

    xml_path = source / "annotations.xml"

    root = ET.parse(xml_path).getroot()
    entries = root.findall("image")

    if len(entries) != EXPECTED[split]:
        raise RuntimeError(
            f"Unexpected image count in {split}"
        )

    destination = OUTPUT / split

    image_output = destination / "images"
    roi_output = destination / "roi_masks"
    mask_output = destination / "seagrass_masks"
    overlay_output = destination / "overlays"

    for folder in [
        image_output,
        roi_output,
        mask_output,
        overlay_output
    ]:
        folder.mkdir(parents=True, exist_ok=True)

    for entry in entries:

        name = Path(entry.attrib["name"]).name
        stem = Path(name).stem

        image_path = source / "images" / name

        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(
                f"Cannot read image: {image_path}"
            )

        height, width = image.shape[:2]

        xml_width = int(entry.attrib["width"])
        xml_height = int(entry.attrib["height"])

        if (width, height) != (xml_width, xml_height):
            raise RuntimeError(
                f"Image dimension mismatch: {name}"
            )

        polygons = entry.findall("polygon")

        roi_polygons = [
            p for p in polygons
            if p.attrib.get("label") == "survey_roi"
        ]

        seagrass_polygons = [
            p for p in polygons
            if p.attrib.get("label") == "seagrass"
        ]

        if len(roi_polygons) != 1:
            raise RuntimeError(
                f"Invalid ROI count: {name}"
            )

        # Generate binary masks

        roi_mask = polygon_to_mask(
            roi_polygons,
            height,
            width
        )

        raw_seagrass_mask = polygon_to_mask(
            seagrass_polygons,
            height,
            width
        )

        # Restrict seagrass to survey ROI

        seagrass_mask = cv2.bitwise_and(
            raw_seagrass_mask,
            roi_mask
        )

        roi_pixels = int(
            np.count_nonzero(roi_mask)
        )

        seagrass_pixels = int(
            np.count_nonzero(seagrass_mask)
        )

        outside_pixels = int(
            np.count_nonzero(
                (raw_seagrass_mask > 0)
                & (roi_mask == 0)
            )
        )

        if roi_pixels == 0:
            raise RuntimeError(
                f"Empty ROI mask: {name}"
            )

        if seagrass_polygons and seagrass_pixels == 0:
            raise RuntimeError(
                f"Annotated seagrass produced empty mask: {name}"
            )

        coverage = (
            seagrass_pixels / roi_pixels
        ) * 100

        # Preserve original image bytes

        import shutil

        shutil.copy2(
            image_path,
            image_output / name
        )

        save_image(
            roi_output / f"{stem}.png",
            roi_mask
        )

        save_image(
            mask_output / f"{stem}.png",
            seagrass_mask
        )

        # ==================================
        # VISUAL OVERLAY
        # ==================================

        overlay = image.copy()

        positive = seagrass_mask > 0

        magenta = np.array(
            [255, 0, 255],
            dtype=np.float32
        )

        overlay[positive] = (
            0.55 * image[positive].astype(np.float32)
            + 0.45 * magenta
        ).astype(np.uint8)

        contours, _ = cv2.findContours(
            roi_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            overlay,
            contours,
            -1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            overlay,
            f"Coverage: {coverage:.2f}%",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        save_image(
            overlay_output / f"{stem}.jpg",
            overlay
        )

        records.append({
            "image": name,
            "source": split,
            "session": get_session(name),
            "width": width,
            "height": height,
            "roi_pixels": roi_pixels,
            "seagrass_pixels": seagrass_pixels,
            "outside_roi_pixels": outside_pixels,
            "coverage_percent": coverage,
            "seagrass_polygons": len(seagrass_polygons),
            "positive": int(seagrass_pixels > 0)
        })

        # Avoid displaying reserved-test coverage
        # during model development

        if split != "reserved_test":

            print(
                f"Frame {entry.attrib['id']} | "
                f"Coverage: {coverage:.2f}% | "
                f"Outside ROI: {outside_pixels} px"
            )

        else:

            print(
                f"Frame {entry.attrib['id']} | "
                f"Mask conversion: PASS"
            )


# ==========================================
# SAVE DATASET MANIFESTS
# ==========================================

df = pd.DataFrame(records)

development_df = df[
    df["source"] != "reserved_test"
].copy()

test_df = df[
    df["source"] == "reserved_test"
].copy()

development_df.to_csv(
    OUTPUT / "development_manifest.csv",
    index=False
)

test_df.to_csv(
    OUTPUT / "reserved_test_manifest.csv",
    index=False
)

# ==========================================
# FINAL VERIFICATION
# ==========================================

dev_sessions = set(development_df["session"])
test_sessions = set(test_df["session"])

overlap = dev_sessions & test_sessions

assert len(df) == 50
assert len(development_df) == 42
assert len(test_df) == 8
assert not overlap

print("\n===== DEVELOPMENT DATA SUMMARY =====")

print("Images:", len(development_df))

print(
    "Positive images:",
    development_df["positive"].sum()
)

print(
    "Negative images:",
    (development_df["positive"] == 0).sum()
)

print(
    "Mean coverage:",
    f"{development_df['coverage_percent'].mean():.2f}%"
)

print(
    "Images with pixels outside ROI:",
    (development_df["outside_roi_pixels"] > 0).sum()
)

print("\n===== FINAL RESULT =====")

print("Total images:", len(df))
print("Development pool:", len(development_df))
print("Reserved test:", len(test_df))
print("ROI masks:", len(df))
print("Seagrass masks:", len(df))
print("Session overlap:", len(overlap))

print("PASS: Mask conversion completed")
print("Saved to:", OUTPUT)
