
from pathlib import Path
from collections import defaultdict
import random
import shutil
import re

BASE = Path(__file__).resolve().parent

SOURCE = BASE / "dataset/seagrass_binary"
DEST = BASE / "dataset/seagrass_grouped"

random.seed(42)

if DEST.exists():
    raise FileExistsError(
        f"{DEST} already exists. "
        "Existing dataset will not be overwritten."
    )

def session_id(filename):
    stem = Path(filename).stem

    # Remove Roboflow suffix
    stem = re.sub(
        r"_(jpg|jpeg|png)\.rf\.[^.]+$",
        "",
        stem,
        flags=re.IGNORECASE
    )

    # Remove frame number
    stem = re.sub(
        r"_frame_\d+$",
        "",
        stem,
        flags=re.IGNORECASE
    )

    return stem


# Collect all images from original splits
sessions = defaultdict(list)

for split in ["train", "valid", "test"]:
    image_dir = SOURCE / split / "images"

    for image_path in image_dir.iterdir():
        if image_path.suffix.lower() not in {
            ".jpg", ".jpeg", ".png"
        }:
            continue

        label_path = (
            SOURCE / split / "labels"
            / f"{image_path.stem}.txt"
        )

        sessions[session_id(image_path.name)].append(
            (image_path, label_path)
        )

# Shuffle sessions, not individual images
session_names = list(sessions.keys())
random.shuffle(session_names)

n = len(session_names)

n_train = round(n * 0.70)
n_valid = round(n * 0.15)

split_sessions = {
    "train": session_names[:n_train],
    "valid": session_names[n_train:n_train+n_valid],
    "test": session_names[n_train+n_valid:]
}

for split, names in split_sessions.items():
    images_out = DEST / split / "images"
    labels_out = DEST / split / "labels"

    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    count = 0
    positive_images = 0

    for name in names:
        for image_path, label_path in sessions[name]:
            shutil.copy2(
                image_path,
                images_out / image_path.name
            )

            output_label = (
                labels_out / f"{image_path.stem}.txt"
            )

            if label_path.exists():
                shutil.copy2(label_path, output_label)
                if label_path.read_text().strip():
                    positive_images += 1
            else:
                output_label.write_text("")

            count += 1

    print(
        f"{split}: {count} images, "
        f"{len(names)} sessions, "
        f"{positive_images} positive images"
    )

yaml_content = f"""path: {DEST}
train: train/images
val: valid/images
test: test/images

nc: 1
names:
  0: Zostera marina
"""

(DEST / "data.yaml").write_text(yaml_content)

print("\nGrouped dataset created successfully!")
print("Total sessions:", n)
print("Saved to:", DEST)

