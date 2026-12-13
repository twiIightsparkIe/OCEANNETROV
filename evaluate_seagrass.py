
from ultralytics import YOLO
from pathlib import Path

BASE = Path(__file__).resolve().parent

model = YOLO(
    str(
        BASE
        / "runs"
        / "seagrass_segmentation"
        / "weights"
        / "best.pt"
    )
)

metrics = model.val(
    data=str(BASE / "seagrass_training.yaml"),
    split="test",
    imgsz=640,
    batch=4,
    device="mps",
    workers=0,
    plots=True,
    project=str(BASE / "runs"),
    name="seagrass_final_test",
    exist_ok=False,
)

print("\n===== SEAGRASS TEST RESULTS =====")
print(f"Mask Precision: {metrics.seg.mp:.4f}")
print(f"Mask Recall: {metrics.seg.mr:.4f}")
print(f"Mask mAP50: {metrics.seg.map50:.4f}")
print(f"Mask mAP50-95: {metrics.seg.map:.4f}")

print("\nEvaluation completed!")
