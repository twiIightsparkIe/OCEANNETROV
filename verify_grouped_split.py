
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent
DATASET = BASE / "dataset/seagrass_grouped"

def session_id(filename):
    name = Path(filename).stem

    # Remove Roboflow filename suffix
    name = re.sub(
        r"_(jpg|jpeg|png)\.rf\.[^.]+$",
        "",
        name,
        flags=re.IGNORECASE
    )

    # Remove frame number
    return re.sub(
        r"_frame_\d+$",
        "",
        name,
        flags=re.IGNORECASE
    )


session_sets = {}

for split in ["train", "valid", "test"]:

    image_dir = DATASET / split / "images"

    files = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }
    ]

    sessions = {
        session_id(p.name) for p in files
    }

    session_sets[split] = sessions

    positive = 0
    instances = 0

    for image in files:

        label = (
            DATASET / split / "labels"
            / f"{image.stem}.txt"
        )

        if label.exists():

            lines = [
                line for line in
                label.read_text().splitlines()
                if line.strip()
            ]

            if lines:
                positive += 1

            instances += len(lines)

    print(
        f"{split}: "
        f"{len(files)} images | "
        f"{len(sessions)} sessions | "
        f"{positive} positive images | "
        f"{instances} instances"
    )


print("\n===== SESSION OVERLAP CHECK =====")

pairs = [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test")
]

all_clear = True

for a, b in pairs:

    overlap = session_sets[a] & session_sets[b]

    print(
        f"{a} vs {b}: "
        f"{len(overlap)} overlapping sessions"
    )

    if overlap:
        all_clear = False
        print("Overlapping IDs:", sorted(overlap))


print("\n===== FINAL RESULT =====")

if all_clear:
    print("PASS: No session overlap detected!")
else:
    print("WARNING: Session overlap detected!")

print("\nVerification completed!")
