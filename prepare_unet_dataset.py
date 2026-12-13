from pathlib import Path
from collections import defaultdict
import random
import shutil
import cv2
import numpy as np
import pandas as pd
import re

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "dataset/seagrass_annotation_pilot"
OUTPUT = ROOT / "dataset/seagrass_unet_pilot"

SEED = 42

images = sorted(
    p for p in (SOURCE / "images").iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

sessions = defaultdict(list)

for image in images:
    session = re.split(r"_frame_\d+", image.name)[0]
    sessions[session].append(image)

print("===== OCEAN-NET U-NET DATASET =====")
print(f"Total images: {len(images)}")
print(f"Total sessions: {len(sessions)}")

for session, files in sessions.items():
    print(f"{session}: {len(files)} images")

session_names = sorted(sessions.keys())

random.Random(SEED).shuffle(session_names)

n = len(session_names)

if n < 3:
    raise RuntimeError("Not enough independent sessions")

n_valid = max(1, round(n * 0.2))
n_test = max(1, round(n * 0.2))
n_train = n - n_valid - n_test

splits = {
    "train": session_names[:n_train],
    "valid": session_names[n_train:n_train + n_valid],
    "test": session_names[n_train + n_valid:]
}

if OUTPUT.exists():
    raise RuntimeError(
        f"Output already exists: {OUTPUT}"
    )

records = []

for split, selected_sessions in splits.items():

    for folder in ["images", "masks", "roi_masks"]:
        (OUTPUT / split / folder).mkdir(
            parents=True, exist_ok=True
        )

    print(f"\n===== {split.upper()} =====")

    image_count = 0
    positive_count = 0

    for session in selected_sessions:

        for image_path in sessions[session]:

            stem = image_path.stem

            mask_path = (
                SOURCE / "seagrass_masks" / f"{stem}.png"
            )

            roi_path = (
                SOURCE / "roi_masks" / f"{stem}.png"
            )

            image = cv2.imread(str(image_path))

            mask = cv2.imread(
                str(mask_path),
                cv2.IMREAD_GRAYSCALE
            )

            roi = cv2.imread(
                str(roi_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None or mask is None or roi is None:
                raise RuntimeError(f"Missing data: {stem}")

            if mask.shape != image.shape[:2]:
                raise RuntimeError(f"Mask mismatch: {stem}")

            if roi.shape != image.shape[:2]:
                raise RuntimeError(f"ROI mismatch: {stem}")

            roi = roi > 0
            mask = (mask > 0) & roi

            roi_pixels = np.count_nonzero(roi)

            if roi_pixels == 0:
                raise RuntimeError(f"Empty ROI: {stem}")

            coverage = (
                100 * np.count_nonzero(mask) / roi_pixels
            )

            shutil.copy2(
                image_path,
                OUTPUT / split / "images" / image_path.name
            )

            cv2.imwrite(
                str(OUTPUT / split / "masks" / f"{stem}.png"),
                mask.astype(np.uint8) * 255
            )

            cv2.imwrite(
                str(OUTPUT / split / "roi_masks" / f"{stem}.png"),
                roi.astype(np.uint8) * 255
            )

            image_count += 1
            positive_count += int(coverage > 0)

            records.append({
                "image": image_path.name,
                "session": session,
                "split": split,
                "coverage_percent": coverage
            })

            print(
                f"{image_path.name} | "
                f"Coverage: {coverage:.2f}%"
            )

    print(f"Sessions: {len(selected_sessions)}")
    print(f"Images: {image_count}")
    print(f"Positive images: {positive_count}")

    if positive_count == 0:
        print("WARNING: No positive seagrass images")

print("\n===== SESSION LEAKAGE CHECK =====")

pairs = [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test")
]

for a, b in pairs:

    overlap = set(splits[a]) & set(splits[b])

    print(f"{a} vs {b}: {len(overlap)} overlapping sessions")

    assert not overlap, "Session leakage detected"

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "dataset_manifest.csv",
    index=False
)

print("\n===== FINAL RESULT =====")
print("Dataset preparation completed")
print(f"Total images: {len(df)}")
print("PASS: No session overlap")
print(f"Saved to: {OUTPUT}")