
import cv2
from ultralytics import YOLO
from pathlib import Path

# OCEAN-NET Project Directory
BASE = Path(__file__).resolve().parent

# Load trained YOLO11s coral detection model
model_path = BASE / "runs/coral_model_v2-3/weights/best.pt"

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

model = YOLO(str(model_path))

print("OCEAN-NET AI System Initialized")
print("Model: YOLO11s")
print("Opening camera...")

# Open MacBook camera
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    raise RuntimeError("Cannot access camera!")

print("Camera connected successfully!")
print("Press Q to exit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame.")
        break

    # YOLO11s coral detection
    results = model.predict(
        source=frame,
        conf=0.40,
        imgsz=640,
        verbose=False
    )

    annotated = results[0].plot()

    # Display system title
    cv2.putText(
        annotated,
        "OCEAN-NET | YOLO11s Coral Detection",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    # Show real-time detection
    cv2.imshow("OCEAN-NET AI Detection System", annotated)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("OCEAN-NET AI System Closed")
