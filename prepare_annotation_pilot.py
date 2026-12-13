
from pathlib import Path
import shutil
import random

BASE = Path(__file__).resolve().parent

SOURCE = BASE / "dataset/seagrass_grouped/train"
OUTPUT = BASE / "dataset/seagrass_annotation_pilot"

IMAGE_OUTPUT = OUTPUT / "images"
IMAGE_OUTPUT.mkdir(parents=True, exist_ok=True)

random.seed(42)

positive = []
negative = []

for image in (SOURCE / "images").iterdir():

    if image.suffix.lower() not in [
        ".jpg", ".jpeg", ".png"
    ]:
        continue

    label = SOURCE / "labels" / f"{image.stem}.txt"

    if label.exists() and label.read_text().strip():
        positive.append(image)
    else:
        negative.append(image)

# Select 8 positive and 2 negative images
selected = (
    random.sample(positive, 8) +
    random.sample(negative, 2)
)

for image in selected:
    shutil.copy2(
        image,
        IMAGE_OUTPUT / image.name
    )

print("\n===== ANNOTATION PILOT =====")
print("Positive images:", 8)
print("Negative images:", 2)
print("Total images:", len(selected))

print("\nSaved to:", IMAGE_OUTPUT)

print("\nSelected images:")
for image in selected:
    print("-", image.name)

print("\nPilot preparation completed!")
