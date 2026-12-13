
from pathlib import Path
import hashlib
import argparse
import csv
import json
import math
import time

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import efficientnet_b0
from torchvision.ops import batched_nms
from PIL import Image
from ultralytics import YOLO


# ============================================================
# OCEAN-NET
# CORAL V3 TWO-STAGE INFERENCE PIPELINE
# ============================================================

ROOT = Path(__file__).resolve().parent

YOLO_PATH = (
    ROOT / "runs/coral_model_v2-3/weights/best.pt"
)

CLASSIFIER_ROOT = (
    ROOT / "runs/coral_v3_classifiers"
)

OUTPUT_DIR = (
    ROOT / "runs/coral_v3_pipeline_pilot"
)

CLASS_NAMES = [
    "branching",
    "encrusting",
    "foliose",
    "massive",
    "mushroom",
    "submassive",
    "tabulate"
]

# Original YOLO classes -> harmonized classes
CLASS_MAPPING = {
    0: 0,
    1: 6,
    2: 1,
    3: 2,
    4: 3,
    5: 0,
    6: 5,
    7: 4
}

EXPECTED_YOLO_NAMES = [
    "Acropora Branching",
    "Acropora Tabulate",
    "Encrusting",
    "Foliose",
    "Massive",
    "Non-acropora branching",
    "Submassive",
    "mushroom"
]

EXPECTED_HASHES = {
    "YOLO": (
        "962fe01942cf01d657627cf37f48591a9"
        "3c9e04b58393344848d1c68becbc330"
    ),
    "V3B": (
        "4ebbd8bd1b1c6d6846873fdb5e8aa324"
        "815e91540c41f63478bef26bddbc9cad"
    ),
    "V3C": (
        "0ab04b3ca6880bd02eae9e5ee8452455"
        "f6d1e395b7712664d927399dd333245c"
    )
}

IMAGE_SIZE = 224
YOLO_IMAGE_SIZE = 640

CROP_PADDING = 0.10
MIN_CROP_SIZE = 16

DETECTION_CONFIDENCE = 0.001
DISPLAY_CONFIDENCE = 0.25
NMS_IOU = 0.70

MAX_YOLO_DETECTIONS = 300
MAX_FINAL_DETECTIONS = 100

CLASSIFIER_BATCH_SIZE = 16

COLORS = [
    (80, 220, 120),
    (255, 180, 60),
    (180, 100, 255),
    (60, 180, 255),
    (220, 80, 180),
    (100, 220, 220),
    (255, 120, 100)
]


# ============================================================
# UTILITIES
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def select_device():

    if torch.backends.mps.is_available():
        return "mps"

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


def synchronize(device):

    if device == "mps":
        torch.mps.synchronize()

    elif device == "cuda":
        torch.cuda.synchronize()


def verify_checkpoint(path, expected_hash):

    if not path.exists():
        raise FileNotFoundError(path)

    actual_hash = sha256_file(path)

    if actual_hash != expected_hash:
        raise RuntimeError(
            f"Checkpoint checksum mismatch: {path}"
        )

    return actual_hash


# ============================================================
# CLASSIFIER LOADING
# ============================================================

def load_classifier(path, device):

    model = efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(CLASS_NAMES)
    )

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state,
        strict=True
    )

    model = model.to(device)
    model.eval()

    return model


# ============================================================
# CORAL CROP PREPROCESSING
# ============================================================

def extract_crop(image, box):

    height, width = image.shape[:2]

    x1, y1, x2, y2 = map(float, box)

    box_width = x2 - x1
    box_height = y2 - y1

    if (
        box_width < MIN_CROP_SIZE
        or box_height < MIN_CROP_SIZE
    ):
        return None

    pad_x = box_width * CROP_PADDING
    pad_y = box_height * CROP_PADDING

    left = max(
        0,
        math.floor(x1 - pad_x)
    )

    top = max(
        0,
        math.floor(y1 - pad_y)
    )

    right = min(
        width,
        math.ceil(x2 + pad_x)
    )

    bottom = min(
        height,
        math.ceil(y2 + pad_y)
    )

    if (
        right - left < MIN_CROP_SIZE
        or bottom - top < MIN_CROP_SIZE
    ):
        return None

    crop = image[top:bottom, left:right]

    if crop.size == 0:
        return None

    return cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB
    )


PREPROCESS = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        antialias=True
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# FINAL CLASS-AWARE NMS
# ============================================================

def apply_final_nms(predictions):

    if not predictions:
        return []

    boxes = torch.tensor(
        [p["box"] for p in predictions],
        dtype=torch.float32
    )

    scores = torch.tensor(
        [p["confidence"] for p in predictions],
        dtype=torch.float32
    )

    classes = torch.tensor(
        [p["class_id"] for p in predictions],
        dtype=torch.int64
    )

    keep = batched_nms(
        boxes,
        scores,
        classes,
        NMS_IOU
    )

    keep = keep[:MAX_FINAL_DETECTIONS]

    return [
        predictions[int(index)]
        for index in keep
    ]


# ============================================================
# MAIN REUSABLE PIPELINE
# ============================================================

class CoralV3Pipeline:

    def __init__(self, device=None):

        self.device = device or select_device()

        print("Device:", self.device)

        self.paths = {
            "YOLO": YOLO_PATH,
            "V3B": CLASSIFIER_ROOT / "V3B/best.pt",
            "V3C": CLASSIFIER_ROOT / "V3C/best.pt"
        }

        self.initial_hashes = {}

        for name, path in self.paths.items():

            self.initial_hashes[name] = (
                verify_checkpoint(
                    path,
                    EXPECTED_HASHES[name]
                )
            )

            print(
                f"{name} checkpoint integrity: PASS"
            )

        print("Loading YOLO11s...")

        self.detector = YOLO(
            str(self.paths["YOLO"])
        )

        names = self.detector.names

        actual_names = [
            names[i] for i in range(len(names))
        ]

        if actual_names != EXPECTED_YOLO_NAMES:

            raise RuntimeError(
                "Original YOLO class mapping mismatch: "
                f"{actual_names}"
            )

        print("YOLO class mapping: PASS")

        self.classifiers = {}

        for variant in ["V3B", "V3C"]:

            print(f"Loading {variant}...")

            self.classifiers[variant] = (
                load_classifier(
                    self.paths[variant],
                    self.device
                )
            )

        print("All models loaded successfully")


    @torch.inference_mode()
    def detect_candidates(self, image):

        results = self.detector.predict(
            source=image,
            imgsz=YOLO_IMAGE_SIZE,
            conf=DETECTION_CONFIDENCE,
            iou=NMS_IOU,
            max_det=MAX_YOLO_DETECTIONS,
            agnostic_nms=False,
            device=self.device,
            verbose=False
        )

        result = results[0]

        candidates = []

        if result.boxes is None:
            return candidates

        boxes = (
            result.boxes.xyxy
            .detach().cpu().numpy()
        )

        scores = (
            result.boxes.conf
            .detach().cpu().numpy()
        )

        classes = (
            result.boxes.cls
            .detach().cpu().numpy()
        )

        for box, score, original_id in zip(
            boxes,
            scores,
            classes
        ):

            original_id = int(original_id)

            mapped_id = CLASS_MAPPING[
                original_id
            ]

            candidates.append({
                "box": [
                    float(value)
                    for value in box
                ],
                "original_class_id": original_id,
                "original_class": (
                    EXPECTED_YOLO_NAMES[
                        original_id
                    ]
                ),
                "class_id": mapped_id,
                "class_name": (
                    CLASS_NAMES[mapped_id]
                ),
                "yolo_confidence": float(score),
                "classifier_confidence": None,
                "confidence": float(score),
                "classification_status": (
                    "original_yolo"
                )
            })

        return candidates


    def prepare_crops(
        self,
        image,
        candidates
    ):

        tensors = []
        valid_indices = []

        for index, candidate in enumerate(
            candidates
        ):

            crop = extract_crop(
                image,
                candidate["box"]
            )

            if crop is None:
                continue

            tensor = PREPROCESS(
                Image.fromarray(crop)
            )

            tensors.append(tensor)
            valid_indices.append(index)

        return tensors, valid_indices


    @torch.inference_mode()
    def classify_crops(
        self,
        candidates,
        tensors,
        valid_indices,
        variant
    ):

        model = self.classifiers[variant]

        predictions = [
            dict(candidate)
            for candidate in candidates
        ]

        # Preserve small or invalid YOLO candidates.
        # Do not silently discard them.
        for prediction in predictions:

            prediction[
                "classification_status"
            ] = "yolo_fallback"

        for start in range(
            0,
            len(tensors),
            CLASSIFIER_BATCH_SIZE
        ):

            end = start + CLASSIFIER_BATCH_SIZE

            batch = torch.stack(
                tensors[start:end]
            ).to(self.device)

            logits = model(batch)

            if not torch.isfinite(logits).all().item():

                raise RuntimeError(
                    f"Non-finite logits: {variant}"
                )

            probabilities = torch.softmax(
                logits,
                dim=1
            ).cpu()

            confidences, class_ids = (
                probabilities.max(dim=1)
            )

            batch_indices = (
                valid_indices[start:end]
            )

            for local_index, candidate_index in (
                enumerate(batch_indices)
            ):

                prediction = predictions[
                    candidate_index
                ]

                class_id = int(
                    class_ids[local_index]
                )

                classifier_confidence = float(
                    confidences[local_index]
                )

                yolo_confidence = prediction[
                    "yolo_confidence"
                ]

                # Preliminary confidence fusion.
                # This is not a calibrated probability.
                fused_confidence = (
                    yolo_confidence
                    * classifier_confidence
                )

                prediction.update({
                    "class_id": class_id,
                    "class_name": (
                        CLASS_NAMES[class_id]
                    ),
                    "classifier_confidence": (
                        classifier_confidence
                    ),
                    "confidence": fused_confidence,
                    "classification_status": (
                        "reclassified"
                    )
                })

        return predictions


    def predict_all(self, image):

        synchronize(self.device)
        start = time.perf_counter()

        candidates = self.detect_candidates(
            image
        )

        synchronize(self.device)

        detector_ms = (
            time.perf_counter() - start
        ) * 1000

        baseline_start = time.perf_counter()

        baseline = apply_final_nms(
            candidates
        )

        baseline_nms_ms = (
            time.perf_counter()
            - baseline_start
        ) * 1000

        crop_start = time.perf_counter()

        tensors, valid_indices = (
            self.prepare_crops(
                image,
                candidates
            )
        )

        crop_ms = (
            time.perf_counter() - crop_start
        ) * 1000

        predictions = {
            "V3A": baseline
        }

        timings = {
            "detector_ms": detector_ms,
            "crop_preparation_ms": crop_ms,
            "V3A_estimated_ms": (
                detector_ms + baseline_nms_ms
            )
        }

        for variant in ["V3B", "V3C"]:

            synchronize(self.device)
            variant_start = time.perf_counter()

            reclassified = self.classify_crops(
                candidates,
                tensors,
                valid_indices,
                variant
            )

            predictions[variant] = (
                apply_final_nms(reclassified)
            )

            synchronize(self.device)

            classifier_nms_ms = (
                time.perf_counter()
                - variant_start
            ) * 1000

            timings[
                f"{variant}_classifier_nms_ms"
            ] = classifier_nms_ms

            timings[
                f"{variant}_estimated_ms"
            ] = (
                detector_ms
                + crop_ms
                + classifier_nms_ms
            )

        return {
            "predictions": predictions,
            "timings": timings,
            "raw_candidates": len(candidates),
            "valid_crops": len(valid_indices),
            "fallback_crops": (
                len(candidates)
                - len(valid_indices)
            )
        }


    def verify_integrity(self):

        for name, path in self.paths.items():

            current_hash = sha256_file(path)

            if (
                current_hash
                != self.initial_hashes[name]
            ):

                raise RuntimeError(
                    f"Checkpoint modified: {name}"
                )

        print("Final checkpoint integrity: PASS")


# ============================================================
# VISUALIZATION
# ============================================================

def draw_predictions(
    image,
    predictions,
    variant
):

    canvas = image.copy()

    visible = [
        prediction
        for prediction in predictions
        if prediction["confidence"]
        >= DISPLAY_CONFIDENCE
    ]

    for prediction in visible:

        x1, y1, x2, y2 = map(
            int,
            prediction["box"]
        )

        class_id = prediction["class_id"]

        color = COLORS[class_id]

        confidence = prediction[
            "confidence"
        ]

        label = (
            f"{prediction['class_name']} "
            f"{confidence:.2f}"
        )

        cv2.rectangle(
            canvas,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        (text_width, text_height), _ = (
            cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                1
            )
        )

        text_y = max(
            text_height + 8,
            y1
        )

        cv2.rectangle(
            canvas,
            (x1, text_y - text_height - 8),
            (x1 + text_width + 6, text_y),
            color,
            -1
        )

        cv2.putText(
            canvas,
            label,
            (x1 + 3, text_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

    cv2.rectangle(
        canvas,
        (0, 0),
        (canvas.shape[1], 38),
        (25, 25, 25),
        -1
    )

    cv2.putText(
        canvas,
        f"{variant} | Detections: {len(visible)}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    return canvas


# ============================================================
# DEVELOPMENT PILOT
# ============================================================

def select_development_image():

    manifest_path = (
        ROOT
        / "runs/coral_classifier_preparation_v3"
        / "crop_manifest.csv"
    )

    with open(
        manifest_path,
        newline=""
    ) as file:

        rows = list(
            csv.DictReader(file)
        )

    validation_rows = [
        row for row in rows
        if row["split"] == "valid"
    ]

    if not validation_rows:

        raise RuntimeError(
            "No development validation images"
        )

    row = sorted(
        validation_rows,
        key=lambda item: item["source_image"]
    )[0]

    image_path = (
        ROOT
        / "dataset/coral/valid/images"
        / Path(row["source_image"]).name
    )

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if (
        sha256_file(image_path)
        != row["source_image_sha256"]
    ):

        raise RuntimeError(
            "Development image checksum mismatch"
        )

    return image_path


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.pilot:

        parser.error(
            "Use --pilot for integration testing"
        )

    print("=" * 70)
    print("OCEAN-NET — CORAL V3 PIPELINE PILOT")
    print("=" * 70)

    if OUTPUT_DIR.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT_DIR}"
        )

    image_path = select_development_image()

    image_hash = sha256_file(image_path)

    image = cv2.imread(str(image_path))

    if image is None:

        raise RuntimeError(
            "Unable to decode development image"
        )

    print("Development image:", image_path.name)
    print("Image dimensions:", image.shape)
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")

    pipeline = CoralV3Pipeline()

    print("\nRunning model warm-up...")

    warmup_image = np.zeros(
        (640, 640, 3),
        dtype=np.uint8
    )

    pipeline.detect_candidates(
        warmup_image
    )

    with torch.inference_mode():

        for model in (
            pipeline.classifiers.values()
        ):

            dummy = torch.zeros(
                1, 3, 224, 224,
                device=pipeline.device
            )

            output = model(dummy)

            assert output.shape == (1, 7)

            assert (
                torch.isfinite(output)
                .all().item()
            )

    synchronize(pipeline.device)

    print("Warm-up: PASS")

    print("\nRunning development inference...")

    result = pipeline.predict_all(image)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    print(
        "Raw YOLO candidates:",
        result["raw_candidates"]
    )

    print(
        "Valid classifier crops:",
        result["valid_crops"]
    )

    print(
        "YOLO fallback crops:",
        result["fallback_crops"]
    )

    panels = []
    csv_rows = []

    for variant, predictions in (
        result["predictions"].items()
    ):

        visible = [
            p for p in predictions
            if p["confidence"]
            >= DISPLAY_CONFIDENCE
        ]

        print(f"\n--- {variant} ---")

        print(
            "Final predictions:",
            len(predictions)
        )

        print(
            "Displayed predictions:",
            len(visible)
        )

        print(
            "Estimated inference latency:",
            round(
                result["timings"][
                    f"{variant}_estimated_ms"
                ],
                2
            ),
            "ms"
        )

        for class_name in CLASS_NAMES:

            count = sum(
                p["class_name"] == class_name
                for p in visible
            )

            print(
                f"{class_name:15s}: {count}"
            )

        canvas = draw_predictions(
            image,
            predictions,
            variant
        )

        saved = cv2.imwrite(
            str(OUTPUT_DIR / f"{variant}.jpg"),
            canvas
        )

        if not saved:
            raise RuntimeError(
                f"Failed to save {variant} image"
            )

        panel_width = 640

        panel_height = int(
            canvas.shape[0]
            * panel_width
            / canvas.shape[1]
        )

        panels.append(
            cv2.resize(
                canvas,
                (panel_width, panel_height)
            )
        )

        for prediction in predictions:

            x1, y1, x2, y2 = (
                prediction["box"]
            )

            csv_rows.append({
                "variant": variant,
                "image": image_path.name,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "original_class": (
                    prediction["original_class"]
                ),
                "final_class": (
                    prediction["class_name"]
                ),
                "yolo_confidence": (
                    prediction["yolo_confidence"]
                ),
                "classifier_confidence": (
                    prediction[
                        "classifier_confidence"
                    ]
                ),
                "final_confidence": (
                    prediction["confidence"]
                ),
                "classification_status": (
                    prediction[
                        "classification_status"
                    ]
                ),
                "displayed": (
                    prediction["confidence"]
                    >= DISPLAY_CONFIDENCE
                )
            })

    comparison = np.hstack(panels)

    if not cv2.imwrite(
        str(OUTPUT_DIR / "comparison.jpg"),
        comparison
    ):
        raise RuntimeError(
            "Failed to save comparison image"
        )

    fields = [
        "variant",
        "image",
        "x1", "y1", "x2", "y2",
        "original_class",
        "final_class",
        "yolo_confidence",
        "classifier_confidence",
        "final_confidence",
        "classification_status",
        "displayed"
    ]

    with open(
        OUTPUT_DIR / "predictions.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(csv_rows)

    pipeline.verify_integrity()

    assert (
        sha256_file(image_path)
        == image_hash
    )

    receipt = {
        "experiment": "coral_v3_pipeline_pilot",
        "device": pipeline.device,
        "image": image_path.name,
        "image_sha256": image_hash,
        "checkpoint_hashes": (
            pipeline.initial_hashes
        ),
        "classes": CLASS_NAMES,
        "class_mapping": CLASS_MAPPING,
        "classifier_image_size": IMAGE_SIZE,
        "yolo_image_size": YOLO_IMAGE_SIZE,
        "crop_padding": CROP_PADDING,
        "min_crop_size": MIN_CROP_SIZE,
        "detection_confidence": (
            DETECTION_CONFIDENCE
        ),
        "display_confidence": (
            DISPLAY_CONFIDENCE
        ),
        "nms_iou": NMS_IOU,
        "confidence_fusion": (
            "yolo_score_times_classifier_score"
        ),
        "confidence_calibrated": False,
        "fallback_policy": (
            "preserve_original_yolo_prediction"
        ),
        "raw_candidates": (
            result["raw_candidates"]
        ),
        "valid_crops": result["valid_crops"],
        "fallback_crops": (
            result["fallback_crops"]
        ),
        "timings": result["timings"],
        "historical_test_loaded": False,
        "external_lini_loaded": False,
        "rov_footage_loaded": False,
        "retraining": False,
        "quantitative_accuracy_evaluated": False,
        "checkpoint_integrity": "PASS",
        "source_image_integrity": "PASS"
    }

    with open(
        OUTPUT_DIR / "pilot_receipt.json",
        "w"
    ) as file:

        json.dump(
            receipt,
            file,
            indent=4
        )

    print("\n" + "=" * 70)
    print("PIPELINE PILOT COMPLETED")
    print("=" * 70)
    print("Source image integrity: PASS")
    print("Checkpoint integrity: PASS")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")
    print("Accuracy evaluated: NO")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
