
from ultralytics import YOLO
from pathlib import Path

BASE = Path(__file__).resolve().parent

# Dataset configuration
DATA = BASE / "dataset/seagrass_binary/data.yaml"

# Load pretrained YOLO11 segmentation model
model = YOLO("yolo11n-seg.pt")

# Train seagrass-specific segmentation model
results = model.train(
    data=str(DATA),
    epochs=100,
    patience=25,
    imgsz=640,
    batch=4,
    device="mps",
    workers=0,
    project=str(BASE / "runs"),
    name="seagrass_binary",
    exist_ok=False,
    pretrained=True,
    seed=0,
    plots=True,
    val=True
)

print("\nSeagrass binary training completed!")
print("Best model:", results.save_dir / "weights/best.pt")
