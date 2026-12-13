
from pathlib import Path
from collections import Counter
import hashlib
import json
import csv
import time
import math

import cv2
import torch
import numpy as np
import yaml
import matplotlib.pyplot as plt

from ultralytics import YOLO
from torchvision.ops import batched_nms
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# ============================================================
# OCEAN-NET
# STEP 82.1.6 — EXTERNAL CORAL EVALUATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATASET = (
    ROOT / "dataset/external_coral_lini_detection_v1"
)

PREPARATION = (
    ROOT / "runs/external_coral_preparation_v1"
)

SOURCE = ROOT / "dataset/external_coral_lini"

OUTPUT = ROOT / "runs/external_coral_evaluation_v1"

MODEL = ROOT / "runs/coral_model_v2-3/weights/best.pt"

EXPECTED_HASH = (
    "962fe01942cf01d657627cf37f48591a93"
    "c9e04b58393344848d1c68becbc330"
)

ORIGINAL_CLASSES = [
    "Acropora Branching",
    "Acropora Tabulate",
    "Encrusting",
    "Foliose",
    "Massive",
    "Non-acropora branching",
    "Submassive",
    "mushroom",
]

CLASSES = [
    "branching",
    "encrusting",
    "foliose",
    "massive",
    "mushroom",
    "submassive",
    "tabulate",
]

MAPPING = {
    0: 0,
    1: 6,
    2: 1,
    3: 2,
    4: 3,
    5: 0,
    6: 5,
    7: 4,
}

IMAGE_SIZE = 640

MIN_CONFIDENCE = 0.001

OPERATING_CONFIDENCE = 0.25

NMS_IOU = 0.70

MATCH_IOU = 0.50

MAX_DETECTIONS = 100

COLORS = [
    (70, 220, 70),
    (255, 180, 40),
    (220, 80, 220),
    (40, 180, 255),
    (255, 100, 100),
    (180, 220, 40),
    (80, 80, 255),
]


# ============================================================
# UTILITIES
# ============================================================

def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):

    if not rows:
        path.write_text("")
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            data,
            f,
            indent=4,
            allow_nan=False,
        )


def synchronize(device):

    if device == "mps":
        torch.mps.synchronize()

    elif device == "cuda":
        torch.cuda.synchronize()


def get_device():

    if torch.backends.mps.is_available():
        return "mps"

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


def snapshot_dataset():

    return {
        str(p.relative_to(DATASET)): sha256_file(p)
        for p in sorted(DATASET.rglob("*"))
        if p.is_file()
    }


def safe_divide(a, b):
    return a / b if b else 0.0


# ============================================================
# BOUNDING BOX UTILITIES
# ============================================================

def normalized_to_xyxy(values, width, height):

    xc, yc, bw, bh = values

    return [
        (xc - bw / 2) * width,
        (yc - bh / 2) * height,
        (xc + bw / 2) * width,
        (yc + bh / 2) * height,
    ]


def xyxy_to_xywh(box):

    x1, y1, x2, y2 = box

    return [
        float(x1),
        float(y1),
        float(x2 - x1),
        float(y2 - y1),
    ]


def box_iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0.0, x2 - x1)
        * max(0.0, y2 - y1)
    )

    area_a = (
        max(0.0, a[2] - a[0])
        * max(0.0, a[3] - a[1])
    )

    area_b = (
        max(0.0, b[2] - b[0])
        * max(0.0, b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return safe_divide(intersection, union)


# ============================================================
# VERIFY GROUND TRUTH
# ============================================================

def load_ground_truth():

    manifest = read_csv(
        PREPARATION / "conversion_manifest.csv"
    )

    retained = [
        row for row in manifest
        if row["retained"].lower() == "true"
    ]

    if len(retained) != 226:
        raise RuntimeError(
            "Unexpected benchmark image count"
        )

    images = []
    annotations = []
    records = []

    annotation_id = 1

    for image_id, row in enumerate(
        retained,
        start=1,
    ):

        image_path = (
            DATASET / "test/images" / row["image"]
        )

        label_path = (
            DATASET / "test/labels" /
            f"{image_path.stem}.txt"
        )

        original_label = (
            SOURCE / row["original_split"] /
            "labels" / f"{image_path.stem}.txt"
        )

        if sha256_file(image_path) != row["image_sha256"]:
            raise RuntimeError(
                f"Image hash mismatch: {image_path}"
            )

        if (
            sha256_file(original_label)
            != row["polygon_label_sha256"]
        ):
            raise RuntimeError(
                "Original polygon label changed"
            )

        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(
                f"Unreadable image: {image_path}"
            )

        height, width = image.shape[:2]

        gt = []

        lines = [
            line.split()
            for line in label_path.read_text().splitlines()
            if line.strip()
        ]

        source_lines = [
            line.split()
            for line in original_label.read_text().splitlines()
            if line.strip()
        ]

        if len(lines) != int(row["box_count"]):
            raise RuntimeError(
                "Ground truth count mismatch"
            )

        if len(lines) != len(source_lines):
            raise RuntimeError(
                "Polygon-to-box count mismatch"
            )

        for parts, source_parts in zip(
            lines,
            source_lines,
        ):

            if len(parts) != 5:
                raise RuntimeError(
                    "Invalid detection annotation"
                )

            cls = int(parts[0])

            if not 0 <= cls < len(CLASSES):
                raise RuntimeError("Invalid class ID")

            if cls != int(source_parts[0]):
                raise RuntimeError(
                    "Polygon class mismatch"
                )

            values = list(map(float, parts[1:]))

            points = np.asarray(
                list(map(float, source_parts[1:])),
                dtype=np.float64,
            ).reshape(-1, 2)

            points = np.clip(points, 0, 1)

            xmin, ymin = points.min(axis=0)
            xmax, ymax = points.max(axis=0)

            expected = [
                (xmin + xmax) / 2,
                (ymin + ymax) / 2,
                xmax - xmin,
                ymax - ymin,
            ]

            if not np.allclose(
                values,
                expected,
                atol=1e-9,
                rtol=0,
            ):
                raise RuntimeError(
                    "Converted box differs from polygon"
                )

            box = normalized_to_xyxy(
                values,
                width,
                height,
            )

            bbox = xyxy_to_xywh(box)

            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": cls + 1,
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0,
            })

            gt.append({
                "class": cls,
                "box": box,
            })

            annotation_id += 1

        images.append({
            "id": image_id,
            "file_name": image_path.name,
            "width": width,
            "height": height,
        })

        records.append({
            "image_id": image_id,
            "path": image_path,
            "original_split": row["original_split"],
            "ground_truth": gt,
        })

    if len(annotations) != 251:
        raise RuntimeError(
            "Unexpected ground truth object count"
        )

    coco_data = {
        "info": {
            "description": (
                "OCEAN-NET external LINI benchmark"
            ),
            "version": "1.0",
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {
                "id": i + 1,
                "name": name,
                "supercategory": "coral",
            }
            for i, name in enumerate(CLASSES)
        ],
    }

    return coco_data, records


# ============================================================
# HARMONIZED INFERENCE
# ============================================================

def predict_image(model, path, device):

    synchronize(device)

    start = time.perf_counter()

    result = model.predict(
        source=str(path),
        imgsz=IMAGE_SIZE,
        conf=MIN_CONFIDENCE,
        iou=NMS_IOU,
        max_det=300,
        device=device,
        verbose=False,
        augment=False,
        agnostic_nms=False,
    )[0]

    predictions = []

    if result.boxes is not None:

        boxes = result.boxes.xyxy.cpu()

        scores = result.boxes.conf.cpu()

        original_classes = (
            result.boxes.cls.cpu().long()
        )

        mapped_classes = torch.tensor(
            [
                MAPPING[int(cls)]
                for cls in original_classes
            ],
            dtype=torch.int64,
        )

        if len(boxes):

            # Second NMS after merging the two
            # original branching classes.

            keep = batched_nms(
                boxes,
                scores,
                mapped_classes,
                NMS_IOU,
            )

            keep = keep[:MAX_DETECTIONS]

            for index in keep.tolist():

                predictions.append({
                    "class": int(
                        mapped_classes[index]
                    ),
                    "original_class": int(
                        original_classes[index]
                    ),
                    "confidence": float(
                        scores[index]
                    ),
                    "box": [
                        float(v)
                        for v in boxes[index].tolist()
                    ],
                })

    synchronize(device)

    latency = (
        time.perf_counter() - start
    ) * 1000

    return predictions, latency


# ============================================================
# FIXED-THRESHOLD METRICS
# ============================================================

def match_predictions(predictions, ground_truth):

    counts = {
        cls: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
        for cls in range(len(CLASSES))
    }

    selected = sorted(
        [
            p for p in predictions
            if p["confidence"] >= OPERATING_CONFIDENCE
        ],
        key=lambda p: p["confidence"],
        reverse=True,
    )

    matched_gt = set()

    for pred in selected:

        cls = pred["class"]

        best_index = None
        best_iou = MATCH_IOU

        for index, gt in enumerate(ground_truth):

            if index in matched_gt:
                continue

            if gt["class"] != cls:
                continue

            iou = box_iou(
                pred["box"],
                gt["box"],
            )

            if iou >= best_iou:
                best_iou = iou
                best_index = index

        if best_index is not None:

            counts[cls]["tp"] += 1
            matched_gt.add(best_index)

        else:

            counts[cls]["fp"] += 1

    for index, gt in enumerate(ground_truth):

        if index not in matched_gt:
            counts[gt["class"]]["fn"] += 1

    return counts


# ============================================================
# CONFUSION MATRIX
# ============================================================

def update_confusion_matrix(
    matrix,
    predictions,
    ground_truth,
):

    background = len(CLASSES)

    selected = sorted(
        [
            p for p in predictions
            if p["confidence"] >= OPERATING_CONFIDENCE
        ],
        key=lambda p: p["confidence"],
        reverse=True,
    )

    matched_gt = set()

    for pred in selected:

        best_index = None
        best_iou = MATCH_IOU

        for index, gt in enumerate(ground_truth):

            if index in matched_gt:
                continue

            iou = box_iou(
                pred["box"],
                gt["box"],
            )

            if iou >= best_iou:
                best_iou = iou
                best_index = index

        if best_index is not None:

            actual = ground_truth[
                best_index
            ]["class"]

            matrix[
                actual,
                pred["class"],
            ] += 1

            matched_gt.add(best_index)

        else:

            matrix[
                background,
                pred["class"],
            ] += 1

    for index, gt in enumerate(ground_truth):

        if index not in matched_gt:

            matrix[
                gt["class"],
                background,
            ] += 1


# ============================================================
# VISUALIZATION
# ============================================================

def draw_box(image, box, cls, label):

    x1, y1, x2, y2 = [
        round(v) for v in box
    ]

    color = COLORS[cls]

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2,
    )

    cv2.putText(
        image,
        label,
        (x1, max(18, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )


def save_preview(
    record,
    predictions,
    destination,
):

    image = cv2.imread(
        str(record["path"])
    )

    left = image.copy()
    right = image.copy()

    for gt in record["ground_truth"]:

        draw_box(
            left,
            gt["box"],
            gt["class"],
            CLASSES[gt["class"]],
        )

    for pred in predictions:

        if (
            pred["confidence"]
            < OPERATING_CONFIDENCE
        ):
            continue

        draw_box(
            right,
            pred["box"],
            pred["class"],
            (
                f"{CLASSES[pred['class']]} "
                f"{pred['confidence']:.2f}"
            ),
        )

    left = cv2.copyMakeBorder(
        left,
        35, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(20, 20, 20),
    )

    right = cv2.copyMakeBorder(
        right,
        35, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(20, 20, 20),
    )

    cv2.putText(
        left,
        "LINI GROUND TRUTH",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )

    cv2.putText(
        right,
        "OCEAN-NET PREDICTION",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )

    combined = np.hstack([left, right])

    if not cv2.imwrite(
        str(destination),
        combined,
    ):
        raise RuntimeError(
            "Preview writing failed"
        )


def save_confusion_matrix(matrix):

    labels = CLASSES + ["background"]

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    im = ax.imshow(
        matrix,
        cmap="Blues",
    )

    ax.set_xticks(
        range(len(labels)),
        labels,
        rotation=45,
        ha="right",
    )

    ax.set_yticks(
        range(len(labels)),
        labels,
    )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Ground truth class")

    ax.set_title(
        "OCEAN-NET — External Coral Confusion Matrix"
    )

    for i in range(len(labels)):
        for j in range(len(labels)):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > matrix.max() / 2
                    else "black"
                ),
            )

    fig.colorbar(im, ax=ax)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "confusion_matrix.png",
        dpi=200,
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "OCEAN-NET — EXTERNAL CORAL EVALUATION"
    )
    print("=" * 70)

    if OUTPUT.exists():
        raise FileExistsError(
            "Evaluation output already exists. "
            "Existing results will not be overwritten."
        )

    model_hash = sha256_file(MODEL)

    if model_hash != EXPECTED_HASH:
        raise RuntimeError(
            "Locked model integrity failure"
        )

    dataset_snapshot = snapshot_dataset()

    with open(
        DATASET / "data.yaml",
        encoding="utf-8",
    ) as f:

        config = yaml.safe_load(f)

    if config["names"] != CLASSES:
        raise RuntimeError(
            "External class mapping mismatch"
        )

    device = get_device()

    print("Device:", device)
    print("Model integrity: PASS")

    model = YOLO(str(MODEL))

    model_names = [
        model.names[i]
        for i in range(len(model.names))
    ]

    if model_names != ORIGINAL_CLASSES:
        raise RuntimeError(
            "Model class mapping mismatch"
        )

    print("Model class mapping: PASS")

    coco_data, records = load_ground_truth()

    print("Ground truth integrity: PASS")
    print("Evaluation images:", len(records))
    print(
        "Ground truth objects:",
        len(coco_data["annotations"]),
    )

    OUTPUT.mkdir(parents=True)

    preview_dir = OUTPUT / "visual_comparison"
    preview_dir.mkdir()

    write_json(
        OUTPUT / "ground_truth_coco.json",
        coco_data,
    )

    protocol = {
        "system": "OCEAN-NET",
        "model_sha256": model_hash,
        "image_size": IMAGE_SIZE,
        "minimum_confidence": MIN_CONFIDENCE,
        "operating_confidence": OPERATING_CONFIDENCE,
        "nms_iou": NMS_IOU,
        "match_iou": MATCH_IOU,
        "max_detections": MAX_DETECTIONS,
        "class_mapping": MAPPING,
        "device": device,
        "threshold_optimization": False,
        "retraining": False,
        "annotation_completeness_verified": False,
        "class_semantics_verified": False,
        "source_independence_confirmed": False,
        "augmentation_provenance_verified": False,
        "evaluation_status": (
            "provisional_external_benchmark"
        ),
    }

    write_json(
        OUTPUT / "evaluation_protocol.json",
        protocol,
    )

    print("\n--- MODEL WARMUP ---")

    dummy = np.zeros(
        (640, 640, 3),
        dtype=np.uint8,
    )

    model.predict(
        dummy,
        imgsz=IMAGE_SIZE,
        device=device,
        verbose=False,
    )

    synchronize(device)

    coco_predictions = []
    per_image = []
    all_predictions = []
    latencies = []

    totals = {
        cls: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
        for cls in range(len(CLASSES))
    }

    confusion = np.zeros(
        (8, 8),
        dtype=np.int64,
    )

    previewed = set()

    print("\n--- EXTERNAL INFERENCE ---")

    for index, record in enumerate(
        records,
        start=1,
    ):

        predictions, latency = predict_image(
            model,
            record["path"],
            device,
        )

        latencies.append(latency)

        gt = record["ground_truth"]

        counts = match_predictions(
            predictions,
            gt,
        )

        update_confusion_matrix(
            confusion,
            predictions,
            gt,
        )

        for cls in totals:

            for key in ("tp", "fp", "fn"):

                totals[cls][key] += (
                    counts[cls][key]
                )

        for pred in predictions:

            coco_predictions.append({
                "image_id": record["image_id"],
                "category_id": pred["class"] + 1,
                "bbox": xyxy_to_xywh(
                    pred["box"]
                ),
                "score": pred["confidence"],
            })

            all_predictions.append({
                "image": record["path"].name,
                "original_class": ORIGINAL_CLASSES[
                    pred["original_class"]
                ],
                "mapped_class": CLASSES[
                    pred["class"]
                ],
                "confidence": pred["confidence"],
                "x1": pred["box"][0],
                "y1": pred["box"][1],
                "x2": pred["box"][2],
                "y2": pred["box"][3],
            })

        tp = sum(
            row["tp"]
            for row in counts.values()
        )

        fp = sum(
            row["fp"]
            for row in counts.values()
        )

        fn = sum(
            row["fn"]
            for row in counts.values()
        )

        per_image.append({
            "image": record["path"].name,
            "original_split": record["original_split"],
            "ground_truth_objects": len(gt),
            "predicted_objects": tp + fp,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": safe_divide(
                tp,
                tp + fp,
            ),
            "recall": safe_divide(
                tp,
                tp + fn,
            ),
            "latency_ms": latency,
        })

        present = {
            row["class"]
            for row in gt
        }

        new_classes = present - previewed

        for cls in sorted(new_classes):

            save_preview(
                record,
                predictions,
                preview_dir /
                f"{cls}_{CLASSES[cls]}.jpg",
            )

            previewed.add(cls)

        if index % 10 == 0 or index == len(records):

            print(
                f"[{index:03d}/{len(records)}] "
                f"GT={len(gt)} | "
                f"Pred={tp + fp} | "
                f"TP={tp} | "
                f"{latency:.1f} ms"
            )

    # ========================================================
    # COCO EVALUATION
    # ========================================================

    print("\n--- COCO EVALUATION ---")

    write_json(
        OUTPUT / "predictions_coco.json",
        coco_predictions,
    )

    coco_gt = COCO(
        str(OUTPUT / "ground_truth_coco.json")
    )

    if coco_predictions:

        coco_dt = coco_gt.loadRes(
            coco_predictions
        )

    else:

        coco_dt = COCO()

        coco_dt.dataset = {
            "images": coco_data["images"],
            "categories": coco_data["categories"],
            "annotations": [],
        }

        coco_dt.createIndex()

    evaluator = COCOeval(
        coco_gt,
        coco_dt,
        "bbox",
    )

    evaluator.params.imgIds = [
        record["image_id"]
        for record in records
    ]

    evaluator.params.catIds = list(
        range(1, 8)
    )

    evaluator.params.maxDets = [
        1, 10, MAX_DETECTIONS
    ]

    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    map50_95 = float(
        evaluator.stats[0]
    )

    map50 = float(
        evaluator.stats[1]
    )

    map75 = float(
        evaluator.stats[2]
    )

    # ========================================================
    # PER-CLASS METRICS
    # ========================================================

    precision_array = evaluator.eval[
        "precision"
    ]

    class_results = []

    for cls, name in enumerate(CLASSES):

        # Dimensions:
        # IoU, recall, class, area, max detections

        values = precision_array[
            :, :, cls, 0, -1
        ]

        values50 = precision_array[
            0, :, cls, 0, -1
        ]

        valid = values[values >= 0]
        valid50 = values50[values50 >= 0]

        ap = (
            float(valid.mean())
            if len(valid)
            else None
        )

        ap50 = (
            float(valid50.mean())
            if len(valid50)
            else None
        )

        tp = totals[cls]["tp"]
        fp = totals[cls]["fp"]
        fn = totals[cls]["fn"]

        precision = safe_divide(
            tp,
            tp + fp,
        )

        recall = safe_divide(
            tp,
            tp + fn,
        )

        f1 = safe_divide(
            2 * precision * recall,
            precision + recall,
        )

        class_results.append({
            "class": name,
            "ground_truth_objects": tp + fn,
            "predicted_objects": tp + fp,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "ap50": ap50,
            "ap50_95": ap,
        })

    # ========================================================
    # GLOBAL METRICS
    # ========================================================

    total_tp = sum(
        row["tp"]
        for row in totals.values()
    )

    total_fp = sum(
        row["fp"]
        for row in totals.values()
    )

    total_fn = sum(
        row["fn"]
        for row in totals.values()
    )

    precision = safe_divide(
        total_tp,
        total_tp + total_fp,
    )

    recall = safe_divide(
        total_tp,
        total_tp + total_fn,
    )

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall,
    )

    mean_latency = float(
        np.mean(latencies)
    )

    summary = {
        "system": "OCEAN-NET",
        "benchmark": "LINI Coral Forms 3.0 v10",
        "images": len(records),
        "ground_truth_objects": len(
            coco_data["annotations"]
        ),
        "classes": len(CLASSES),
        "mAP50": map50,
        "mAP75": map75,
        "mAP50_95": map50_95,
        "operating_confidence": OPERATING_CONFIDENCE,
        "operating_iou": MATCH_IOU,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "macro_precision": float(np.mean([
            row["precision"]
            for row in class_results
        ])),
        "macro_recall": float(np.mean([
            row["recall"]
            for row in class_results
        ])),
        "macro_f1": float(np.mean([
            row["f1"]
            for row in class_results
        ])),
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "mean_latency_ms": mean_latency,
        "median_latency_ms": float(
            np.median(latencies)
        ),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "estimated_sequential_fps": (
            1000 / mean_latency
        ),
        "latency_scope": (
            "image-path prediction including "
            "preprocessing, inference, postprocessing "
            "and class harmonization"
        ),
        "model_sha256": model_hash,
        "model_modified": False,
        "dataset_modified": False,
        "manual_annotation": False,
        "retraining": False,
        "threshold_optimization": False,
        "evaluation_status": (
            "provisional_external_benchmark"
        ),
    }

    if total_tp + total_fn != 251:
        raise RuntimeError(
            "Ground truth matching count mismatch"
        )

    write_csv(
        OUTPUT / "per_class_metrics.csv",
        class_results,
    )

    write_csv(
        OUTPUT / "per_image_metrics.csv",
        per_image,
    )

    write_csv(
        OUTPUT / "all_predictions.csv",
        all_predictions,
    )

    np.savetxt(
        OUTPUT / "confusion_matrix.csv",
        confusion,
        delimiter=",",
        fmt="%d",
    )

    save_confusion_matrix(confusion)

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.bar(
        CLASSES,
        [
            row["ap50"] * 100
            if row["ap50"] is not None
            else 0
            for row in class_results
        ],
    )

    ax.set_ylabel("AP@50 (%)")
    ax.set_ylim(0, 100)

    ax.set_title(
        "External Coral Detection — Per-class AP"
    )

    plt.xticks(rotation=30)
    fig.tight_layout()

    fig.savefig(
        OUTPUT / "per_class_ap50.png",
        dpi=200,
    )

    plt.close(fig)

    # ========================================================
    # FINAL INTEGRITY CHECK
    # ========================================================

    if sha256_file(MODEL) != model_hash:
        raise RuntimeError(
            "Model modified during evaluation"
        )

    if snapshot_dataset() != dataset_snapshot:
        raise RuntimeError(
            "Benchmark dataset modified"
        )

    summary["model_integrity"] = "PASS"
    summary["dataset_integrity"] = "PASS"

    write_json(
        OUTPUT / "evaluation_summary.json",
        summary,
    )

    print("\n" + "=" * 70)
    print("PER-CLASS EXTERNAL RESULTS")
    print("=" * 70)

    for row in class_results:

        print(
            f"{row['class']:15s} | "
            f"GT={row['ground_truth_objects']:3d} | "
            f"P={row['precision']:.4f} | "
            f"R={row['recall']:.4f} | "
            f"F1={row['f1']:.4f} | "
            f"AP50={row['ap50']:.4f}"
        )

    print("\n" + "=" * 70)
    print("FINAL EXTERNAL EVALUATION SUMMARY")
    print("=" * 70)

    for key, value in summary.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")

        else:
            print(f"{key}: {value}")

    print("\nModel modification: NO")
    print("Dataset modification: NO")
    print("Retraining: NO")
    print("Manual annotation: NO")

    print(
        "\nResults saved to:",
        OUTPUT.relative_to(ROOT),
    )

    print("\nEXTERNAL EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
