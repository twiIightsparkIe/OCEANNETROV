
from ultralytics import YOLO
from pathlib import Path

BASE = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE / "runs" / "seagrass_binary"
    / "weights" / "best.pt"
)

DATA_PATH = (
    BASE / "dataset" / "seagrass_binary"
    / "data.yaml"
)

model = YOLO(str(MODEL_PATH))

metrics = model.val(
    data=str(DATA_PATH),
    split="test",
    imgsz=640,
    batch=4,
    device="mps",
    workers=0,
    plots=True,
    project=str(BASE / "runs"),
    name="seagrass_binary_test",
    exist_ok=False,
)

print("\n===== BINARY SEAGRASS TEST RESULTS =====")
print(f"Mask Precision: {metrics.seg.mp:.4f}")
print(f"Mask Recall: {metrics.seg.mr:.4f}")
print(f"Mask mAP50: {metrics.seg.map50:.4f}")
print(f"Mask mAP50-95: {metrics.seg.map:.4f}")

print("\nEvaluation completed!")
