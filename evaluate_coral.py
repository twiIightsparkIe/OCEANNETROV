
from ultralytics import YOLO
from pathlib import Path

BASE = Path(__file__).resolve().parent

# Load trained model
model = YOLO(
    str(BASE / "runs/coral_model/weights/best.pt")
)

# Display model information
print("\nOCEAN-NET AI MODEL EVALUATION")
print("Detection classes:", model.names)
print("Total classes:", len(model.names))

# Evaluate model using test dataset
metrics = model.val(
    data=str(BASE / "coral_training.yaml"),
    split="test",
    imgsz=640,
    batch=4,
    device="mps",
    workers=0,
    plots=True,
    project=str(BASE / "runs"),
    name="coral_evaluation"
)

# Display quantitative results
print("\n========== EVALUATION RESULTS ==========")

print(f"Precision : {metrics.box.mp * 100:.2f}%")
print(f"Recall    : {metrics.box.mr * 100:.2f}%")
print(f"mAP50     : {metrics.box.map50 * 100:.2f}%")
print(f"mAP50-95  : {metrics.box.map * 100:.2f}%")

print("\n========== CLASS PERFORMANCE ==========")

for class_id, class_map in enumerate(metrics.box.maps):
    print(
        f"{model.names[class_id]}: "
        f"{class_map * 100:.2f}%"
    )

print("\nResults saved to:", metrics.save_dir)
