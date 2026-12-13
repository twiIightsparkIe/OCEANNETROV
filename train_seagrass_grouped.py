
from pathlib import Path
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent

DATA = BASE / "dataset/seagrass_grouped/data.yaml"

# Start from pretrained weights, NOT the previous
# binary model trained on overlapping sessions.
model = YOLO("yolo11n-seg.pt")

results = model.train(
    data=str(DATA),
    epochs=100,
    patience=25,
    imgsz=640,
    batch=4,
    device="mps",
    workers=0,
    seed=42,
    deterministic=True,
    pretrained=True,
    plots=True,
    val=True,
    project=str(BASE / "runs"),
    name="seagrass_grouped",
    exist_ok=False
)

print("\n===== GROUPED TRAINING COMPLETE =====")
print("Best model:", results.save_dir / "weights/best.pt")
