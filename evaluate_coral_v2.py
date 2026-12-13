
from ultralytics import YOLO
from pathlib import Path

BASE = Path(__file__).resolve().parent

models = {
    "YOLO11n": BASE / "runs/coral_model/weights/best.pt",
    "YOLO11s": BASE / "runs/coral_model_v2-3/weights/best.pt"
}

results = {}

for model_name, model_path in models.items():

    print(f"\nEvaluating {model_name}...")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = YOLO(str(model_path))

    metrics = model.val(
        data=str(BASE / "coral_training.yaml"),
        split="test",
        imgsz=640,
        batch=4,
        device="mps",
        workers=0,
        plots=True,
        project=str(BASE / "runs"),
        name=f"final_test_{model_name}",
        exist_ok=False
    )

    results[model_name] = {
        "Precision": metrics.box.mp * 100,
        "Recall": metrics.box.mr * 100,
        "mAP50": metrics.box.map50 * 100,
        "mAP50-95": metrics.box.map * 100,
        "Inference (ms)": metrics.speed["inference"]
    }

print("\n========== FINAL MODEL COMPARISON ==========")
print(f"{'Metric':<20}{'YOLO11n':>12}{'YOLO11s':>12}")

for metric in results["YOLO11n"]:
    v1 = results["YOLO11n"][metric]
    v2 = results["YOLO11s"][metric]

    print(f"{metric:<20}{v1:>12.2f}{v2:>12.2f}")
