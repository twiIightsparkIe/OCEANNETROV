
from pathlib import Path
from collections import defaultdict
import hashlib
import re
import csv

BASE = Path(__file__).resolve().parent

DATASET = BASE / "dataset/seagrass_binary"
OUTPUT = BASE / "runs/dataset_leakage_audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "valid", "test"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Roboflow filenames often contain:
# original_name_jpg.rf.hash.jpg
def clean_filename(filename):
    name = re.sub(
        r"_jpg\.rf\.[^.]+$",
        "",
        Path(filename).stem,
        flags=re.IGNORECASE
    )
    name = re.sub(
        r"_png\.rf\.[^.]+$",
        "",
        name,
        flags=re.IGNORECASE
    )
    return name


def get_session_id(filename):
    name = clean_filename(filename)

    # Remove trailing frame number
    session = re.sub(
        r"_frame_\d+$",
        "",
        name,
        flags=re.IGNORECASE
    )

    return session


def file_hash(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


records = []

for split in SPLITS:
    image_dir = DATASET / split / "images"

    for path in sorted(image_dir.iterdir()):
        if path.suffix.lower() not in EXTENSIONS:
            continue

        records.append({
            "split": split,
            "filename": path.name,
            "session": get_session_id(path.name),
            "hash": file_hash(path)
        })

# Group by recording session
sessions = defaultdict(list)

for record in records:
    sessions[record["session"]].append(record)

print("\n===== DATASET LEAKAGE AUDIT =====")

for split in SPLITS:
    count = sum(
        r["split"] == split for r in records
    )
    print(f"{split}: {count} images")

print(f"\nTotal sessions: {len(sessions)}")

overlapping_sessions = {}

for session, items in sessions.items():
    splits = {item["split"] for item in items}

    if len(splits) > 1:
        overlapping_sessions[session] = items

print(
    f"Sessions appearing in multiple splits: "
    f"{len(overlapping_sessions)}"
)

for session, items in sorted(
    overlapping_sessions.items()
):
    counts = {
        split: sum(
            r["split"] == split for r in items
        )
        for split in SPLITS
    }

    print(f"\nSession: {session}")
    print(f"  Train: {counts['train']}")
    print(f"  Valid: {counts['valid']}")
    print(f"  Test: {counts['test']}")

# Check exact duplicate image files
hash_groups = defaultdict(list)

for record in records:
    hash_groups[record["hash"]].append(record)

duplicates = [
    items for items in hash_groups.values()
    if len({r["split"] for r in items}) > 1
]

print(
    f"\nExact duplicate groups across splits: "
    f"{len(duplicates)}"
)

# Save records
csv_path = OUTPUT / "dataset_audit.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "split", "filename", "session", "hash"
        ]
    )
    writer.writeheader()
    writer.writerows(records)

print(f"\nCSV saved to: {csv_path}")
print("Audit completed!")
