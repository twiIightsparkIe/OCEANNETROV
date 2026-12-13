from pathlib import Path
from collections import defaultdict, Counter
import random
import shutil
import re
import cv2
import numpy as np
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "dataset/seagrass_grouped"
PILOT = ROOT / "dataset/seagrass_annotation_pilot"
OUTPUT = ROOT / "dataset/seagrass_annotation_v2"

TARGET = 40
TEST_TARGET = 8
SEED = 42

rng = random.Random(SEED)

EXTENSIONS = {".jpg", ".jpeg", ".png"}

if OUTPUT.exists():
    raise RuntimeError(f"Output already exists: {OUTPUT}")

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def get_session(name):
    return re.split(r"_frame_\d+", name)[0]


def get_frame(name):
    return name.split(".rf.")[0]


def estimate_coverage(image_path, label_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"Cannot read {image_path}")

    h, w = image.shape[:2]

    mask = np.zeros((h, w), dtype=np.uint8)

    if label_path.exists():

        for line in label_path.read_text().splitlines():

            values = line.split()

            if not values or int(values[0]) != 0:
                continue

            coords = np.array(
                values[1:],
                dtype=np.float32
            ).reshape(-1, 2)

            if len(coords) < 3:
                continue

            coords[:, 0] *= w
            coords[:, 1] *= h

            coords = np.round(coords).astype(np.int32)

            cv2.fillPoly(mask, [coords], 1)

    return 100 * mask.mean()


def coverage_category(coverage):

    if coverage == 0:
        return "unlabeled"

    if coverage < 15:
        return "low"

    if coverage < 40:
        return "medium"

    return "high"


# ==========================================
# EXISTING PILOT DATA
# ==========================================

pilot_images = [
    p for p in (PILOT / "images").iterdir()
    if p.suffix.lower() in EXTENSIONS
]

pilot_frames = {
    get_frame(p.name) for p in pilot_images
}

pilot_sessions = {
    get_session(p.name) for p in pilot_images
}

print("===== OCEAN-NET ANNOTATION V2 =====")
print("Existing pilot images:", len(pilot_images))
print("Existing pilot sessions:", len(pilot_sessions))

# ==========================================
# COLLECT CANDIDATES
# ==========================================

candidates = []
seen_frames = set(pilot_frames)

for split in ["train", "valid", "test"]:

    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"

    for path in sorted(image_dir.iterdir()):

        if path.suffix.lower() not in EXTENSIONS:
            continue

        frame = get_frame(path.name)

        if frame in seen_frames:
            continue

        seen_frames.add(frame)

        coverage = estimate_coverage(
            path,
            label_dir / f"{path.stem}.txt"
        )

        candidates.append({
            "path": path,
            "image": path.name,
            "session": get_session(path.name),
            "original_split": split,
            "proxy_coverage": coverage,
            "category": coverage_category(coverage)
        })

print("Available candidates:", len(candidates))

if len(candidates) < TARGET:
    raise RuntimeError("Not enough candidate images")

# ==========================================
# DIVERSE SAMPLING
# ==========================================

def select_diverse(pool, target):

    remaining = list(pool)
    selected = []

    session_counts = Counter()
    category_counts = Counter()

    rng.shuffle(remaining)

    while remaining and len(selected) < target:

        remaining.sort(
            key=lambda x: (
                session_counts[x["session"]],
                category_counts[x["category"]]
            )
        )

        item = remaining.pop(0)

        selected.append(item)

        session_counts[item["session"]] += 1
        category_counts[item["category"]] += 1

    return selected


# ==========================================
# RESERVE NEW TEST SESSIONS
# ==========================================

test_pool = [
    x for x in candidates
    if x["session"] not in pilot_sessions
]

test_selected = select_diverse(
    test_pool,
    TEST_TARGET
)

if len(test_selected) < TEST_TARGET:
    raise RuntimeError("Not enough new test candidates")

test_sessions = {
    x["session"] for x in test_selected
}

development_pool = [
    x for x in candidates
    if x["session"] not in test_sessions
]

development_selected = select_diverse(
    development_pool,
    TARGET - TEST_TARGET
)

if len(development_selected) < TARGET - TEST_TARGET:
    raise RuntimeError("Not enough development candidates")

# ==========================================
# EXPORT IMAGES
# ==========================================

records = []

for split, selected in [
    ("development", development_selected),
    ("reserved_test", test_selected)
]:

    destination = OUTPUT / split / "images"

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"\n===== {split.upper()} =====")

    for item in selected:

        shutil.copy2(
            item["path"],
            destination / item["image"]
        )

        records.append({
            "image": item["image"],
            "session": item["session"],
            "original_split": item["original_split"],
            "proxy_coverage": item["proxy_coverage"],
            "category": item["category"],
            "assigned_split": split
        })

    print("Images:", len(selected))

    print(
        "Sessions:",
        len({x["session"] for x in selected})
    )

    print(
        "Coverage categories:",
        dict(Counter(x["category"] for x in selected))
    )

# ==========================================
# LEAKAGE VERIFICATION
# ==========================================

development_sessions = {
    x["session"] for x in development_selected
}

assert not development_sessions & test_sessions
assert not pilot_sessions & test_sessions

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "annotation_manifest.csv",
    index=False
)

print("\n===== SESSION OVERLAP CHECK =====")

print(
    "Development vs reserved test:",
    len(development_sessions & test_sessions)
)

print(
    "Pilot vs reserved test:",
    len(pilot_sessions & test_sessions)
)

print("\n===== FINAL RESULT =====")
print("Additional images:", len(df))
print("Total planned annotations:", len(df) + len(pilot_images))
print("PASS: Reserved test sessions separated")
print("Saved to:", OUTPUT)