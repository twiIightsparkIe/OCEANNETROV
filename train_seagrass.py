
from ultralytics import YOLO
from pathlib import Path

BASE = Path(__file__).resolve().parent

# Load pretrained segmentation model
model = YOLO("yolo11n-seg.pt")

# Train seagrass and marine habitat segmentation
model.train(
    data=str(BASE / "seagrass_training.yaml"),
    epochs=100,
    patience=25,
    imgsz=640,
    batch=4,
    device="mps",
    workers=0,
    project=str(BASE / "runs"),
    name="seagrass_segmentation",
    exist_ok=False,
    seed=0,
    plots=True,
    val=True,
)

print("Seagrass segmentation training completed!")
