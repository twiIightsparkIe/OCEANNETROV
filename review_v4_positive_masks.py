from pathlib import Path
import math

import cv2
import numpy as np
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT / "dataset"
    / "seagrass_masks_v4_expansion"
)

OUTPUT = (
    ROOT / "runs"
    / "v4_positive_review"
)

TILE_WIDTH = 800
TILE_HEIGHT = 460

COLS = 2
IMAGES_PER_PAGE = 4

EXPECTED_POSITIVE = 20


# ==========================================
# IMAGE RESIZING
# ==========================================

def fit_image(image, width, height):

    h, w = image.shape[:2]

    scale = min(width / w, height / h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=(
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_LINEAR
        ),
    )

    canvas = np.full(
        (height, width, 3),
        25,
        dtype=np.uint8,
    )

    x = (width - new_w) // 2
    y = (height - new_h) // 2

    canvas[
        y:y + new_h,
        x:x + new_w
    ] = resized

    return canvas


# ==========================================
# CREATE COMPARISON TILE
# ==========================================

def create_tile(row):

    name = row["image"]
    stem = Path(name).stem

    image = cv2.imread(
        str(SOURCE / "images" / name)
    )

    mask = cv2.imread(
        str(
            SOURCE / "seagrass_masks"
            / f"{stem}.png"
        ),
        cv2.IMREAD_GRAYSCALE,
    )

    roi = cv2.imread(
        str(
            SOURCE / "roi_masks"
            / f"{stem}.png"
        ),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None or mask is None or roi is None:
        raise RuntimeError(
            f"Missing image or mask: {name}"
        )

    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Mask dimension mismatch: {name}"
        )

    if image.shape[:2] != roi.shape:
        raise ValueError(
            f"ROI dimension mismatch: {name}"
        )

    mask_binary = mask > 0
    roi_binary = roi > 0

    if not roi_binary.any():
        raise ValueError(f"Empty ROI: {name}")

    if not mask_binary.any():
        raise ValueError(f"Empty positive mask: {name}")

    outside = np.count_nonzero(
        mask_binary & ~roi_binary
    )

    if outside != 0:
        raise ValueError(
            f"Outside ROI pixels: {name}"
        )

    coverage = (
        100 * mask_binary.sum()
        / roi_binary.sum()
    )

    if not np.isclose(
        coverage,
        row["coverage_percent"],
        atol=0.01,
    ):
        raise ValueError(
            f"Coverage mismatch: {name}"
        )

    # Pink seagrass overlay

    overlay = image.copy()

    pink = np.array(
        [174, 62, 232],
        dtype=np.float32,
    )

    overlay[mask_binary] = (
        0.45 * image[mask_binary]
        + 0.55 * pink
    ).astype(np.uint8)

    # Green ROI boundary

    roi_uint8 = (
        roi_binary.astype(np.uint8) * 255
    )

    contours, _ = cv2.findContours(
        roi_uint8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    cv2.drawContours(
        overlay,
        contours,
        -1,
        (0, 255, 0),
        2,
    )

    # Create side-by-side comparison

    tile = np.full(
        (TILE_HEIGHT, TILE_WIDTH, 3),
        20,
        dtype=np.uint8,
    )

    panel_width = TILE_WIDTH // 2
    panel_height = 360

    original_panel = fit_image(
        image,
        panel_width,
        panel_height,
    )

    overlay_panel = fit_image(
        overlay,
        panel_width,
        panel_height,
    )

    tile[
        60:420,
        :panel_width
    ] = original_panel

    tile[
        60:420,
        panel_width:
    ] = overlay_panel

    cv2.putText(
        tile,
        f"Positive {int(row['review_id']):02d}"
        f" | Coverage: {coverage:.2f}%",
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        tile,
        "ORIGINAL",
        (12, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
    )

    cv2.putText(
        tile,
        "ANNOTATION OVERLAY",
        (panel_width + 12, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
    )

    short_name = name.split("_jpg.rf.")[0]

    cv2.putText(
        tile,
        short_name,
        (12, 445),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
    )

    return tile


# ==========================================
# MAIN
# ==========================================

def main():

    print(
        "===== V4 POSITIVE MASK REVIEW ====="
    )

    if OUTPUT.exists():
        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    df = pd.read_csv(
        SOURCE / "ground_truth_coverage.csv"
    )

    positive = df[
        df["positive_image"] == 1
    ].copy()

    positive = positive.sort_values(
        ["coverage_percent", "image"],
        ascending=[False, True],
    ).reset_index(drop=True)

    if len(positive) != EXPECTED_POSITIVE:
        raise ValueError(
            f"Expected 20 positive images, "
            f"found {len(positive)}"
        )

    if positive["image"].duplicated().any():
        raise ValueError("Duplicate image names")

    positive["review_id"] = np.arange(
        len(positive)
    )

    positive["review_decision"] = "pending"
    positive["review_notes"] = ""

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    # ======================================
    # GENERATE CONTACT SHEETS
    # ======================================

    pages = math.ceil(
        len(positive) / IMAGES_PER_PAGE
    )

    for page in range(pages):

        start = page * IMAGES_PER_PAGE

        subset = positive.iloc[
            start:start + IMAGES_PER_PAGE
        ]

        rows = math.ceil(
            len(subset) / COLS
        )

        sheet = np.full(
            (
                rows * TILE_HEIGHT,
                COLS * TILE_WIDTH,
                3,
            ),
            15,
            dtype=np.uint8,
        )

        for index, (_, row) in enumerate(
            subset.iterrows()
        ):

            tile = create_tile(row)

            r = index // COLS
            c = index % COLS

            y = r * TILE_HEIGHT
            x = c * TILE_WIDTH

            sheet[
                y:y + TILE_HEIGHT,
                x:x + TILE_WIDTH
            ] = tile

        path = OUTPUT / (
            f"positive_review_page_{page + 1:02d}.jpg"
        )

        success = cv2.imwrite(
            str(path),
            sheet,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )

        if not success:
            raise RuntimeError(
                f"Failed to save: {path}"
            )

        print(f"Saved: {path.name}")

    # ======================================
    # SAVE REVIEW MANIFEST
    # ======================================

    positive.to_csv(
        OUTPUT / "positive_review_manifest.csv",
        index=False,
    )

    print("\n===== POSITIVE MASK DETAILS =====")

    for _, row in positive.iterrows():

        short_name = row["image"].split(
            "_jpg.rf."
        )[0]

        print(
            f"Positive {int(row['review_id']):02d}"
            f" | Coverage: "
            f"{row['coverage_percent']:.2f}%"
            f" | Polygons: "
            f"{int(row['seagrass_polygons'])}"
            f" | {short_name}"
        )

    print("\n===== REVIEW SUMMARY =====")

    print("Positive images:", len(positive))
    print("Contact sheets:", pages)

    print(
        "Mean positive coverage:",
        round(
            positive["coverage_percent"].mean(),
            4,
        ),
    )

    print("\n===== FINAL STATUS =====")

    print("Image-mask matching: PASS")
    print("Mask dimensions: PASS")
    print("ROI containment: PASS")
    print("Coverage consistency: PASS")
    print("Contact sheets: GENERATED")
    print("Manual positive review: REQUIRED")
    print("Original masks: PRESERVED")
    print("Files deleted: NONE")
    print("Dataset merge: NOT STARTED")
    print("Model training: NOT STARTED")

    print(f"\nOutput: {OUTPUT}")

    print("\nV4 POSITIVE REVIEW PREPARED")


if __name__ == "__main__":
    main()