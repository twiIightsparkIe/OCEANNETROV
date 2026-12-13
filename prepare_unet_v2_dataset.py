
from pathlib import Path
import pandas as pd
import numpy as np
import random
import shutil
from collections import Counter

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "dataset/seagrass_masks_v2"
OUTPUT = ROOT / "dataset/seagrass_unet_v2"

SEED = 42
TARGET_VALID = 8
SEARCH_ITERATIONS = 10000

rng = random.Random(SEED)

if OUTPUT.exists():
    raise RuntimeError(
        f"Output already exists: {OUTPUT}"
    )

# ==========================================
# LOAD MANIFESTS
# ==========================================

dev = pd.read_csv(
    SOURCE / "development_manifest.csv"
)

test = pd.read_csv(
    SOURCE / "reserved_test_manifest.csv"
)

assert len(dev) == 42
assert len(test) == 8

assert not set(dev["session"]) & set(test["session"])

print("===== OCEAN-NET U-NET V2 DATASET =====")

print("Development images:", len(dev))
print("Development sessions:", dev["session"].nunique())
print("Reserved test images:", len(test))

# ==========================================
# COVERAGE CATEGORIES
# ==========================================

def coverage_category(value):

    if value == 0:
        return "empty"

    if value < 10:
        return "low"

    if value < 30:
        return "medium"

    return "high"


dev["category"] = dev[
    "coverage_percent"
].apply(coverage_category)

categories = [
    "empty",
    "low",
    "medium",
    "high"
]

def distribution(df):

    return np.array([
        (df["category"] == category).mean()
        for category in categories
    ])


overall_distribution = distribution(dev)

# ==========================================
# SESSION-BASED SPLIT SEARCH
# ==========================================

sessions = sorted(
    dev["session"].unique()
)

best_score = float("inf")
best_train = None
best_valid = None

for iteration in range(SEARCH_ITERATIONS):

    shuffled = sessions.copy()
    rng.shuffle(shuffled)

    selected = []
    count = 0

    for session in shuffled:

        selected.append(session)

        count += int(
            (dev["session"] == session).sum()
        )

        if count >= TARGET_VALID:
            break

    valid = dev[
        dev["session"].isin(selected)
    ].copy()

    train = dev[
        ~dev["session"].isin(selected)
    ].copy()

    if len(train) == 0 or len(valid) == 0:
        continue

    # Both splits must contain positive
    # and negative images

    if train["positive"].nunique() < 2:
        continue

    if valid["positive"].nunique() < 2:
        continue

    # Penalize deviations from target size

    size_error = abs(
        len(valid) - TARGET_VALID
    )

    # Compare coverage distributions

    distribution_error = np.abs(
        distribution(valid)
        - overall_distribution
    ).sum()

    distribution_error += np.abs(
        distribution(train)
        - overall_distribution
    ).sum()

    # Compare mean coverage

    coverage_error = abs(
        train["coverage_percent"].mean()
        - valid["coverage_percent"].mean()
    ) / 100

    # Prefer exact split size,
    # then balanced coverage

    score = (
        5.0 * size_error
        + distribution_error
        + coverage_error
    )

    if score < best_score:

        best_score = score

        best_train = train.copy()
        best_valid = valid.copy()

if best_train is None:
    raise RuntimeError(
        "Could not find a valid grouped split"
    )

train = best_train
valid = best_valid

# ==========================================
# LEAKAGE VERIFICATION
# ==========================================

train_sessions = set(train["session"])
valid_sessions = set(valid["session"])
test_sessions = set(test["session"])

assert not train_sessions & valid_sessions
assert not train_sessions & test_sessions
assert not valid_sessions & test_sessions

assert len(train) + len(valid) + len(test) == 50

assert not set(train["image"]) & set(valid["image"])
assert not set(train["image"]) & set(test["image"])
assert not set(valid["image"]) & set(test["image"])

# ==========================================
# EXPORT DATASET
# ==========================================

all_records = []

for split, df in [
    ("train", train),
    ("valid", valid),
    ("test", test)
]:

    destination = OUTPUT / split

    for folder in [
        "images",
        "roi_masks",
        "seagrass_masks"
    ]:

        (destination / folder).mkdir(
            parents=True,
            exist_ok=True
        )

    for _, row in df.iterrows():

        name = row["image"]
        stem = Path(name).stem

        source_folder = SOURCE / row["source"]

        files = [
            ("images", name),
            ("roi_masks", f"{stem}.png"),
            ("seagrass_masks", f"{stem}.png")
        ]

        for folder, filename in files:

            source_file = (
                source_folder / folder / filename
            )

            if not source_file.exists():
                raise FileNotFoundError(source_file)

            shutil.copy2(
                source_file,
                destination / folder / filename
            )

        record = row.to_dict()
        record["assigned_split"] = split

        all_records.append(record)

    print(f"\n===== {split.upper()} =====")

    print("Images:", len(df))
    print("Sessions:", df["session"].nunique())

    # Do not reveal reserved test coverage
    # during model development

    if split != "test":

        print(
            "Positive images:",
            int(df["positive"].sum())
        )

        print(
            "Negative images:",
            int((df["positive"] == 0).sum())
        )

        print(
            "Mean coverage:",
            f"{df['coverage_percent'].mean():.2f}%"
        )

        print(
            "Coverage categories:",
            dict(Counter(df["category"]))
        )

    else:

        print("Reserved test preserved")

# ==========================================
# SAVE MANIFESTS
# ==========================================

manifest = pd.DataFrame(all_records)

development_manifest = manifest[
    manifest["assigned_split"] != "test"
]

test_manifest = manifest[
    manifest["assigned_split"] == "test"
]

development_manifest.to_csv(
    OUTPUT / "development_manifest.csv",
    index=False
)

test_manifest.to_csv(
    OUTPUT / "test_manifest.csv",
    index=False
)

# ==========================================
# FINAL VERIFICATION
# ==========================================

print("\n===== SESSION LEAKAGE CHECK =====")

print(
    "Train vs valid:",
    len(train_sessions & valid_sessions)
)

print(
    "Train vs test:",
    len(train_sessions & test_sessions)
)

print(
    "Valid vs test:",
    len(valid_sessions & test_sessions)
)

print("\n===== FINAL RESULT =====")

print("Training images:", len(train))
print("Validation images:", len(valid))
print("Testing images:", len(test))
print("Total images:", len(manifest))
print("Split optimization score:", round(best_score, 4))

print("PASS: Session-based split completed")
print("Saved to:", OUTPUT)
