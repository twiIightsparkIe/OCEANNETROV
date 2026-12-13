
from ultralytics import YOLO
from pathlib import Path

BASE = Path(__file__).resolve().parent

model = YOLO("yolo11s.pt")

model.train(
    data=str(BASE / "coral_training.yaml"),
    epochs=150,
    patience=30,
    imgsz=640,
    batch=4,
    device="mps",
    workers=0,
    project=str(BASE / "runs"),
    name="coral_model_v2",
    exist_ok=False,
    pretrained=True,
    seed=0,
    deterministic=True,
    save=True,
    save_period=5,
    plots=True,
    val=True
)
