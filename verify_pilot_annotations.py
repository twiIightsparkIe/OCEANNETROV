from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset/seagrass_annotation_pilot"
XML_PATH = DATASET / "annotations.xml"

root = ET.parse(XML_PATH).getroot()
images = root.findall("image")

total_seagrass = 0
total_roi = 0
issues = 0

print("===== OCEAN-NET ANNOTATION AUDIT =====")

for img in images:
    name = img.get("name")
    polygons = img.findall("polygon")

    seagrass = sum(
        p.get("label") == "seagrass"
        for p in polygons
    )

    roi = sum(
        p.get("label") == "survey_roi"
        for p in polygons
    )

    exists = (DATASET / "images" / name).is_file()
    valid = roi == 1 and exists

    total_seagrass += seagrass
    total_roi += roi
    issues += int(not valid)

    print(f"\nFrame {img.get('id')}")
    print(f"Seagrass polygons: {seagrass}")
    print(f"Survey ROI: {roi}")
    print(f"Image found: {exists}")
    print(f"Status: {'PASS' if valid else 'CHECK'}")

print("\n===== SUMMARY =====")
print(f"Total images: {len(images)}")
print(f"Total seagrass polygons: {total_seagrass}")
print(f"Total survey ROI: {total_roi}")
print(f"Frames requiring checks: {issues}")