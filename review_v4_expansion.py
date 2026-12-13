from pathlib import Path
import math

import cv2
import numpy as np
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"

SOURCE = DATASET / "seagrass_masks_v4_expansion"

MANIFEST = (
    DATASET
    / "seagrass_annotation_v4_expansion"
    / "selection_manifest.csv"
)

OUTPUT = ROOT / "runs" / "v4_expansion_review"

COLS = 3
IMAGES_PER_PAGE = 9

TILE_WIDTH = 480
TILE_HEIGHT = 540


# ==========================================
# CONTACT SHEET TILE
# ==========================================

def create_tile(row):

    name = row["image"]
    stem = Path(name).stem

    image = cv2.imread(
        str(SOURCE / "images" / name)
    )

    roi = cv2.imread(
        str(SOURCE / "roi_masks" / f"{stem}.png"),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None or roi is None:
        raise RuntimeError(
            f"Missing image or ROI: {name}"
        )

    if image.shape[:2] != roi.shape:
        raise ValueError(
            f"Dimension mismatch: {name}"
        )

    visual = image.copy()

    contours, _ = cv2.findContours(
        roi.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    cv2.drawContours(
        visual,
        contours,
        -1,
        (0, 255, 0),
        2,
    )

    tile = np.full(
        (TILE_HEIGHT, TILE_WIDTH, 3),
        25,
        dtype=np.uint8,
    )

    h, w = visual.shape[:2]

    scale = min(
        TILE_WIDTH / w,
        440 / h,
    )

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        visual,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
        if scale < 1
        else cv2.INTER_LINEAR,
    )

    x = (TILE_WIDTH - new_w) // 2
    y = 45 + (440 - new_h) // 2

    tile[
        y:y + new_h,
        x:x + new_w,
    ] = resized

    priority = row["review_priority"]

    color = (
        (0, 0, 255)
        if priority == "HIGH"
        else (0, 220, 255)
        if priority == "MEDIUM"
        else (220, 220, 220)
    )

    cv2.putText(
        tile,
        f"Review {int(row['review_id']):02d}"
        f" | {priority}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
    )

    cv2.putText(
        tile,
        f"Original proxy: "
        f"{row['proxy_coverage']:.2f}%",
        (12, 505),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )

    cv2.putText(
        tile,
        f"Manual coverage: "
        f"{row['coverage_percent']:.2f}%",
        (12, 528),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )

    return tile


# ==========================================
# MAIN
# ==========================================

def main():

    print("===== V4 EXPANSION QUALITY REVIEW =====")

    if OUTPUT.exists():
        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    coverage = pd.read_csv(
        SOURCE / "ground_truth_coverage.csv"
    )

    manifest = pd.read_csv(MANIFEST)

    df = coverage.merge(
        manifest[
            [
                "image",
                "proxy_coverage",
                "category",
                "label_status",
            ]
        ],
        on="image",
        how="left",
        validate="one_to_one",
    )

    if len(df) != 38:
        raise ValueError(
            "Expected 38 expansion images"
        )

    if df["proxy_coverage"].isna().any():
        raise ValueError(
            "Missing manifest information"
        )

    empty = df[
        df["positive_image"] == 0
    ].copy()

    # Original labels are used only
    # to prioritize manual review.

    def get_priority(proxy):

        if proxy >= 15:
            return "HIGH"

        if proxy > 0:
            return "MEDIUM"

        return "NORMAL"

    empty["review_priority"] = (
        empty["proxy_coverage"].apply(
            get_priority
        )
    )

    empty = empty.sort_values(
        ["proxy_coverage", "image"],
        ascending=[False, True],
    ).reset_index(drop=True)

    empty["review_id"] = np.arange(
        len(empty)
    )

    empty["review_decision"] = "pending"
    empty["review_notes"] = ""

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    empty.to_csv(
        OUTPUT / "empty_review_manifest.csv",
        index=False,
    )

    # Save the full comparison for
    # reviewing non-empty images too.

    df.to_csv(
        OUTPUT / "full_annotation_comparison.csv",
        index=False,
    )

    # ======================================
    # GENERATE CONTACT SHEETS
    # ======================================

    pages = math.ceil(
        len(empty) / IMAGES_PER_PAGE
    )

    for page in range(pages):

        start = page * IMAGES_PER_PAGE

        subset = empty.iloc[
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
                x:x + TILE_WIDTH,
            ] = tile

        path = OUTPUT / (
            f"empty_review_page_{page + 1:02d}.jpg"
        )

        success = cv2.imwrite(
            str(path),
            sheet,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )

        if not success:
            raise RuntimeError(
                f"Failed to save {path}"
            )

        print(f"Saved: {path.name}")

    # ======================================
    # SUMMARY
    # ======================================

    print("\n===== REVIEW SUMMARY =====")

    print("Expansion images:", len(df))
    print("Empty masks:", len(empty))

    for priority in [
        "HIGH",
        "MEDIUM",
        "NORMAL",
    ]:

        count = int(
            (
                empty["review_priority"]
                == priority
            ).sum()
        )

        print(
            f"{priority} priority: {count}"
        )

    print("\n===== EMPTY REVIEW DETAILS =====")

    for _, row in empty.iterrows():

        short_name = row["image"].split(
            "_jpg.rf."
        )[0]

        print(
            f"Review {int(row['review_id']):02d}"
            f" | {row['review_priority']:6s}"
            f" | Proxy: "
            f"{row['proxy_coverage']:.2f}%"
            f" | {short_name}"
        )

    print("\n===== FINAL STATUS =====")

    print("Contact sheets: GENERATED")
    print("Review manifest: GENERATED")
    print("Original annotations: PRESERVED")
    print("Existing masks: PRESERVED")
    print("Manual review: REQUIRED")
    print("Dataset merge: NOT STARTED")

    print(f"\nOutput: {OUTPUT}")


if __name__ == "__main__":
    main()