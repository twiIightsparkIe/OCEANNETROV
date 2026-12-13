
from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parent

SOURCE = BASE / "dataset" / "seagrass"
DEST = BASE / "dataset" / "seagrass_binary"

TARGET_CLASS = 11  # Zostera marina
NEW_CLASS = 0

if DEST.exists():
    raise FileExistsError(
        f"{DEST} already exists. "
        "Dataset not overwritten."
    )

total_images = 0
total_masks = 0

for split in ["train", "valid", "test"]:

    source_images = SOURCE / split / "images"
    source_labels = SOURCE / split / "labels"

    dest_images = DEST / split / "images"
    dest_labels = DEST / split / "labels"

    dest_images.mkdir(parents=True, exist_ok=True)
    dest_labels.mkdir(parents=True, exist_ok=True)

    image_files = [
        p for p in source_images.iterdir()
        if p.suffix.lower() in
        [".jpg", ".jpeg", ".png"]
    ]

    split_masks = 0

    for image_path in image_files:

        shutil.copy2(
            image_path,
            dest_images / image_path.name
        )

        label_path = source_labels / (
            image_path.stem + ".txt"
        )

        new_labels = []

        if label_path.exists():

            for line in label_path.read_text().splitlines():

                values = line.strip().split()

                if not values:
                    continue

                class_id = int(values[0])

                if class_id == TARGET_CLASS:

                    # Keep original polygon coordinates
                    new_line = " ".join(
                        [str(NEW_CLASS)] + values[1:]
                    )

                    new_labels.append(new_line)
                    split_masks += 1

        output_label = dest_labels / (
            image_path.stem + ".txt"
        )

        output_label.write_text(
            "\n".join(new_labels)
            + ("\n" if new_labels else "")
        )

    total_images += len(image_files)
    total_masks += split_masks

    print(
        f"{split}: "
        f"{len(image_files)} images, "
        f"{split_masks} seagrass masks"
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

print("\nDataset preparation completed!")
print(f"Total images: {total_images}")
print(f"Total seagrass masks: {total_masks}")
print(f"Saved to: {DEST}")
