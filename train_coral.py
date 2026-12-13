
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO

# =========================================
# OCEANNET CORAL MORPHOLOGY AI
# =========================================

BASE = Path(__file__).resolve().parent
DATASET = BASE / "dataset" / "coral"
SOURCE_YAML = DATASET / "data.yaml"

if not SOURCE_YAML.exists():
    raise FileNotFoundError(
        f"Dataset not found: {SOURCE_YAML}"
    )

# Load original dataset configuration
with open(SOURCE_YAML, "r") as f:
    config = yaml.safe_load(f)

# Make paths absolute
config["path"] = str(DATASET)

for split in ["train", "val", "test"]:
    if split not in config:
        continue

    value = str(config[split])

    # Roboflow often exports ../train/images
    if value.startswith("../"):
        value = value[3:]

    config[split] = value

# Save adjusted configuration
CONFIG_PATH = BASE / "coral_training.yaml"

with open(CONFIG_PATH, "w") as f:
    yaml.safe_dump(config, f, sort_keys=False)

# Select device
DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("OCEANNET CORAL TRAINING")
print("Device:", DEVICE)
print("Classes:", config["names"])

# Load pretrained YOLO11
model = YOLO("yolo11n.pt")

# Fine-tune on Coral Quadrat MD
model.train(
    data=str(CONFIG_PATH),
    epochs=80,
    imgsz=640,
    batch=4,
    device=DEVICE,
    workers=0,
    patience=15,
    project=str(BASE / "runs"),
    name="coral_model",
    exist_ok=True,
    plots=True
)

# Load trained model
best_path = (
    BASE / "runs"
    / "coral_model"
    / "weights"
    / "best.pt"
)

trained_model = YOLO(str(best_path))

# Evaluate
split = "test" if "test" in config else "val"

metrics = trained_model.val(
    data=str(CONFIG_PATH),
    split=split,
    device=DEVICE
)

print("TRAINING COMPLETE")
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Model saved:", best_path)
