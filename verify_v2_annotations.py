from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET
import re
import math

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

DATASETS = {
    "Pilot": (
        ROOT / "dataset/seagrass_annotation_pilot", 10
    ),
    "Development": (
        ROOT / "dataset/seagrass_annotation_v2/development", 32
    ),
    "Reserved Test": (
        ROOT / "dataset/seagrass_annotation_v2/reserved_test", 8
    )
}

EXTENSIONS = {".jpg", ".jpeg", ".png"}

total_images = 0
total_seagrass = 0
total_roi = 0
total_empty = 0

issues = []
sessions = {}
frames = {}


def get_session(name):
    return re.split(r"_frame_\d+", name)[0]


def get_frame(name):
    return name.split(".rf.")[0]


# ==========================================
# VERIFY ANNOTATIONS
# ==========================================

print("===== OCEAN-NET ANNOTATION VERIFICATION =====")

for dataset_name, (folder, expected) in DATASETS.items():

    print(f"\n===== {dataset_name.upper()} =====")

    xml_path = folder / "annotations.xml"
    image_dir = folder / "images"

    sessions[dataset_name] = set()
    frames[dataset_name] = set()

    if not xml_path.exists():
        issues.append(f"{dataset_name}: XML not found")
        continue

    if not image_dir.exists():
        issues.append(f"{dataset_name}: Images folder not found")
        continue

    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as error:
        issues.append(f"{dataset_name}: Invalid XML: {error}")
        continue

    images = root.findall("image")

    local_images = {
        p.name for p in image_dir.iterdir()
        if p.suffix.lower() in EXTENSIONS
    }

    names = [
        Path(img.attrib["name"]).name
        for img in images
    ]

    duplicates = [
        name for name, count in Counter(names).items()
        if count > 1
    ]

    if duplicates:
        issues.append(
            f"{dataset_name}: Duplicate filenames {duplicates}"
        )

    if len(images) != expected:
        issues.append(
            f"{dataset_name}: Expected {expected} XML images, "
            f"found {len(images)}"
        )

    if len(local_images) != expected:
        issues.append(
            f"{dataset_name}: Expected {expected} local images, "
            f"found {len(local_images)}"
        )

    for name in local_images - set(names):
        issues.append(
            f"{dataset_name}: Missing XML entry: {name}"
        )

    seagrass_count = 0
    roi_count = 0
    empty_count = 0

    for img in images:

        name = Path(img.attrib["name"]).name

        sessions[dataset_name].add(get_session(name))
        frames[dataset_name].add(get_frame(name))

        if name not in local_images:
            issues.append(
                f"{dataset_name}: Missing image file: {name}"
            )

        polygons = img.findall("polygon")

        seagrass = [
            p for p in polygons
            if p.attrib.get("label") == "seagrass"
        ]

        roi = [
            p for p in polygons
            if p.attrib.get("label") == "survey_roi"
        ]

        seagrass_count += len(seagrass)
        roi_count += len(roi)

        if len(seagrass) == 0:
            empty_count += 1

        if len(roi) != 1:
            issues.append(
                f"{dataset_name}: {name} has "
                f"{len(roi)} survey ROI polygons"
            )

        # Verify polygon coordinates

        for polygon in polygons:

            label = polygon.attrib.get("label")

            if label not in {"seagrass", "survey_roi"}:
                issues.append(
                    f"{dataset_name}: Unexpected label {label}"
                )

            try:
                points = [
                    tuple(map(float, point.split(",")))
                    for point in polygon.attrib["points"].split(";")
                ]

                valid = (
                    len(set(points)) >= 3
                    and all(
                        len(p) == 2
                        and all(math.isfinite(v) for v in p)
                        for p in points
                    )
                )

                if not valid:
                    raise ValueError("Invalid polygon")

            except (ValueError, KeyError):
                issues.append(
                    f"{dataset_name}: Invalid polygon in {name}"
                )

        print(
            f"Frame {img.attrib.get('id')} | "
            f"Seagrass: {len(seagrass)} | "
            f"ROI: {len(roi)} | "
            f"{'PASS' if len(roi) == 1 else 'CHECK'}"
        )

    print("\nDataset summary:")
    print("Images:", len(images))
    print("Seagrass polygons:", seagrass_count)
    print("Survey ROI polygons:", roi_count)
    print("Images without seagrass:", empty_count)
    print("Recording sessions:", len(sessions[dataset_name]))

    total_images += len(images)
    total_seagrass += seagrass_count
    total_roi += roi_count
    total_empty += empty_count


# ==========================================
# SESSION LEAKAGE CHECK
# ==========================================

print("\n===== SESSION LEAKAGE CHECK =====")

development_sessions = (
    sessions["Pilot"] | sessions["Development"]
)

test_sessions = sessions["Reserved Test"]

overlap = development_sessions & test_sessions

print("Development vs reserved test overlap:", len(overlap))

if overlap:
    issues.append(f"Session leakage: {sorted(overlap)}")

# ==========================================
# FRAME DUPLICATION CHECK
# ==========================================

print("\n===== FRAME DUPLICATION CHECK =====")

pairs = [
    ("Pilot", "Development"),
    ("Pilot", "Reserved Test"),
    ("Development", "Reserved Test")
]

for first, second in pairs:

    overlap = frames[first] & frames[second]

    print(f"{first} vs {second}: {len(overlap)}")

    if overlap:
        issues.append(
            f"Duplicate frames: {first} vs {second}"
        )

# ==========================================
# FINAL RESULTS
# ==========================================

print("\n===== FINAL RESULTS =====")

print("Total images:", total_images)
print("Total seagrass polygons:", total_seagrass)
print("Total survey ROI polygons:", total_roi)
print("Images without seagrass:", total_empty)
print("Total issues:", len(issues))

if issues:

    print("\n===== ISSUES FOUND =====")

    for issue in issues:
        print("-", issue)

    print("\nFAIL: Annotation corrections required")
    raise SystemExit(1)

else:

    print("\nPASS: All annotation checks completed")
    print("Dataset ready for mask conversion")