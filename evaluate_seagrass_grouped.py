
from pathlib import Path
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE / "runs/seagrass_grouped/weights/best.pt"
)

DATA_PATH = (
    BASE / "dataset/seagrass_grouped/data.yaml"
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
    name="seagrass_grouped_test",
    exist_ok=False
)

print("\n===== INDEPENDENT SESSION TEST =====")

print("\nSEGMENTATION MASK METRICS")
print(f"Precision: {metrics.seg.mp:.4f}")
print(f"Recall: {metrics.seg.mr:.4f}")
print(f"mAP50: {metrics.seg.map50:.4f}")
print(f"mAP50-95: {metrics.seg.map:.4f}")

print("\nBOUNDING BOX METRICS")
print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall: {metrics.box.mr:.4f}")
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")

print("\nEvaluation completed!")
