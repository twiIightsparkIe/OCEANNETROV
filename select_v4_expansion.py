from pathlib import Path
from collections import Counter
import re
import random
import shutil

import cv2
import numpy as np
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"

SOURCE = DATASET / "seagrass_grouped"

REVISED = (
    DATASET / "seagrass_masks_v4/images"
)

OLD_TEST = (
    DATASET / "seagrass_unet_v2/test/images"
)

OUTPUT = (
    DATASET / "seagrass_annotation_v4_expansion"
)

TARGET_IMAGES = 38
SEED = 42

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}

random.seed(SEED)


# ==========================================
# IMAGE IDENTIFICATION
# ==========================================

def get_images(folder):

    if not folder.exists():
        raise FileNotFoundError(folder)

    return sorted([
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ])


def frame_id(path):

    return path.name.split(".rf.")[0]


def session_id(path):

    match = re.match(
        r"(.+?)_frame_\d+",
        path.name,
    )

    if not match:
        raise ValueError(
            f"Unknown session: {path.name}"
        )

    return match.group(1)


def frame_number(path):

    match = re.search(
        r"_frame_(\d+)",
        path.name,
    )

    if not match:
        raise ValueError(
            f"Unknown frame number: {path.name}"
        )

    return int(match.group(1))


# ==========================================
# ORIGINAL LABEL COVERAGE PROXY
# ==========================================

def calculate_proxy_coverage(image_path):

    label_path = (
        image_path.parent.parent
        / "labels"
        / f"{image_path.stem}.txt"
    )

    if not label_path.exists():
        return 0.0, "missing_label"

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Cannot read: {image_path}"
        )

    height, width = image.shape[:2]

    mask = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    lines = label_path.read_text().splitlines()

    for line in lines:

        if not line.strip():
            continue

        values = line.split()

        class_id = int(values[0])

        if class_id != 0:
            raise ValueError(
                f"Unexpected class: {class_id}"
            )

        coords = np.array(
            values[1:],
            dtype=np.float64,
        )

        if len(coords) < 6 or len(coords) % 2:
            raise ValueError(
                f"Invalid polygon: {label_path}"
            )

        if not np.isfinite(coords).all():
            raise ValueError(
                f"Invalid coordinates: {label_path}"
            )

        points = coords.reshape(-1, 2)

        points[:, 0] *= width
        points[:, 1] *= height

        points = np.rint(points).astype(np.int32)

        points[:, 0] = np.clip(
            points[:, 0], 0, width - 1
        )

        points[:, 1] = np.clip(
            points[:, 1], 0, height - 1
        )

        cv2.fillPoly(
            mask,
            [points],
            255,
        )

    coverage = (
        100 * np.count_nonzero(mask)
        / mask.size
    )

    return float(coverage), "available"


def coverage_category(coverage):

    if coverage == 0:
        return "unlabeled"

    if coverage < 15:
        return "low"

    if coverage < 40:
        return "medium"

    return "high"


# ==========================================
# LOAD DATASET
# ==========================================

print("===== OCEAN-NET V4 EXPANSION =====")

if OUTPUT.exists():

    raise RuntimeError(
        f"Output already exists: {OUTPUT}"
    )

source = get_images(SOURCE)
revised = get_images(REVISED)
old_test = get_images(OLD_TEST)

source = list({
    frame_id(p): p
    for p in source
}.values())

development_sessions = {
    session_id(p)
    for p in revised
}

old_test_sessions = {
    session_id(p)
    for p in old_test
}

all_sessions = {
    session_id(p)
    for p in source
}

fresh_sessions = (
    all_sessions
    - development_sessions
    - old_test_sessions
)

protected_sessions = (
    old_test_sessions | fresh_sessions
)

used_frames = {
    frame_id(p)
    for p in revised + old_test
}

if development_sessions & protected_sessions:

    raise RuntimeError(
        "Session leakage detected"
    )


# ==========================================
# ELIGIBLE CANDIDATES
# ==========================================

eligible = [
    p for p in source

    if frame_id(p) not in used_frames

    and session_id(p)
    in development_sessions

    and session_id(p)
    not in protected_sessions
]

print("\n===== INVENTORY =====")

print("Source images:", len(source))
print("Existing V4 images:", len(revised))
print("Eligible candidates:", len(eligible))

print(
    "Eligible sessions:",
    len({
        session_id(p)
        for p in eligible
    })
)

print(
    "Protected sessions:",
    len(protected_sessions)
)

if len(eligible) < TARGET_IMAGES:

    raise RuntimeError(
        "Not enough eligible candidates"
    )


# ==========================================
# BUILD CANDIDATE RECORDS
# ==========================================

records = []

for path in eligible:

    coverage, label_status = (
        calculate_proxy_coverage(path)
    )

    records.append({
        "path": path,
        "image": path.name,
        "frame_id": frame_id(path),
        "session": session_id(path),
        "frame_number": frame_number(path),
        "original_split": path.parent.parent.name,
        "proxy_coverage": coverage,
        "category": coverage_category(coverage),
        "label_status": label_status,
        "random_tiebreak": random.random(),
    })

print("\n===== AVAILABLE COVERAGE CATEGORIES =====")

for category, count in sorted(
    Counter(
        r["category"]
        for r in records
    ).items()
):

    print(f"{category}: {count}")


# ==========================================
# EXISTING FRAME DISTRIBUTION
# ==========================================

existing_frames = {}

for path in revised:

    session = session_id(path)

    existing_frames.setdefault(
        session, []
    ).append(
        frame_number(path)
    )


# ==========================================
# DIVERSITY-AWARE SELECTION
# ==========================================

selected = []

session_counts = Counter()
category_counts = Counter()

remaining = records.copy()


def selection_score(record):

    session = record["session"]
    category = record["category"]
    number = record["frame_number"]

    reference_frames = (
        existing_frames.get(session, [])
        + [
            r["frame_number"]
            for r in selected
            if r["session"] == session
        ]
    )

    if reference_frames:

        min_distance = min(
            abs(number - previous)
            for previous in reference_frames
        )

    else:

        min_distance = 0

    return (
        session_counts[session],
        category_counts[category],
        -min_distance,
        record["random_tiebreak"],
    )


while len(selected) < TARGET_IMAGES:

    best = min(
        remaining,
        key=selection_score,
    )

    selected.append(best)
    remaining.remove(best)

    session_counts[
        best["session"]
    ] += 1

    category_counts[
        best["category"]
    ] += 1


# ==========================================
# FINAL LEAKAGE CHECK
# ==========================================

selected_sessions = {
    r["session"]
    for r in selected
}

selected_frames = {
    r["frame_id"]
    for r in selected
}

if selected_sessions & protected_sessions:

    raise RuntimeError(
        "Protected session selected"
    )

if selected_frames & used_frames:

    raise RuntimeError(
        "Previously annotated frame selected"
    )

if len(selected_frames) != TARGET_IMAGES:

    raise RuntimeError(
        "Duplicate selected frames"
    )


# ==========================================
# EXPORT SELECTED IMAGES
# ==========================================

images_dir = OUTPUT / "images"

images_dir.mkdir(
    parents=True,
    exist_ok=False,
)

manifest = []

print("\n===== SELECTED IMAGES =====")

for index, record in enumerate(selected):

    destination = (
        images_dir / record["image"]
    )

    shutil.copy2(
        record["path"],
        destination,
    )

    manifest.append({
        "selection_index": index,
        "image": record["image"],
        "frame_id": record["frame_id"],
        "session": record["session"],
        "frame_number": record["frame_number"],
        "original_split": record["original_split"],
        "proxy_coverage": record["proxy_coverage"],
        "category": record["category"],
        "label_status": record["label_status"],
        "assigned_split": "development",
        "selection_seed": SEED,
    })

    print(
        f"Image {index:02d} | "
        f"{record['category']:10s} | "
        f"Proxy: {record['proxy_coverage']:.2f}% | "
        f"{record['session']}"
    )

df = pd.DataFrame(manifest)

df.to_csv(
    OUTPUT / "selection_manifest.csv",
    index=False,
)


# ==========================================
# SAVE PROTECTED SESSION MANIFEST
# ==========================================

protected_records = []

for session in sorted(protected_sessions):

    status = (
        "previous_reserved_test"
        if session in old_test_sessions
        else "fresh_held_out"
    )

    protected_records.append({
        "session": session,
        "status": status,
    })

pd.DataFrame(
    protected_records
).to_csv(
    OUTPUT / "protected_sessions.csv",
    index=False,
)


# ==========================================
# SUMMARY
# ==========================================

print("\n===== SELECTED CATEGORY DISTRIBUTION =====")

for category, count in sorted(
    category_counts.items()
):

    print(f"{category}: {count}")


print("\n===== SELECTED SESSION DISTRIBUTION =====")

for session, count in sorted(
    session_counts.items()
):

    print(f"{session}: {count}")


print("\n===== EXPANSION SUMMARY =====")

print(
    "Existing annotated images:",
    len(revised)
)

print(
    "New annotation candidates:",
    len(selected)
)

print(
    "Future development images:",
    len(revised) + len(selected)
)

print(
    "Selected recording sessions:",
    len(selected_sessions)
)

print(
    "Old test session overlap:",
    len(
        selected_sessions
        & old_test_sessions
    )
)

print(
    "Fresh session overlap:",
    len(
        selected_sessions
        & fresh_sessions
    )
)

print(
    "Previously annotated frame overlap:",
    len(
        selected_frames
        & used_frames
    )
)

print(
    "Missing original label files:",
    sum(
        r["label_status"] == "missing_label"
        for r in selected
    )
)

print("\n===== FINAL STATUS =====")

print("Image selection: PASS")
print("Session protection: PASS")
print("Duplicate frame check: PASS")
print("Original datasets: PRESERVED")
print("Previous reserved test: PROTECTED")
print("Fresh held-out sessions: PROTECTED")
print("Manual annotations: REQUIRED")
print("Model training: NOT STARTED")

print(f"\nOutput: {OUTPUT}")

print("\nV4 EXPANSION SELECTION COMPLETED")