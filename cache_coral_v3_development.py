from pathlib import Path
from collections import Counter
import argparse
import csv
import json
import time
import hashlib
import math

import cv2
import numpy as np
import torch

from coral_v3_pipeline import (
    CoralV3Pipeline,
    CLASS_NAMES,
    CLASS_MAPPING,
    CLASSIFIER_BATCH_SIZE,
    sha256_file,
    synchronize,
    apply_final_nms
)


# ============================================================
# OCEAN-NET
# CORAL V3 DEVELOPMENT INFERENCE CACHE
# ============================================================

ROOT = Path(__file__).resolve().parent

MANIFEST = (
    ROOT
    / "runs/coral_classifier_preparation_v3"
    / "crop_manifest.csv"
)

IMAGE_DIR = ROOT / "dataset/coral/valid/images"
LABEL_DIR = ROOT / "dataset/coral/valid/labels"

EXPECTED_IMAGES = 54
EXPECTED_BOXES = 779

EXPECTED_COUNTS = [
    268, 181, 31, 152, 76, 51, 20
]

VARIANTS = ["V3B", "V3C"]

CANDIDATE_THRESHOLDS = [
    0.001,
    0.01,
    0.025,
    0.05,
    0.10,
    0.15,
    0.25
]


# ============================================================
# DATASET VERIFICATION
# ============================================================

def load_development_manifest():

    with MANIFEST.open(newline="") as file:
        rows = list(csv.DictReader(file))

    valid_rows = [
        row for row in rows
        if row["split"] == "valid"
    ]

    images = {}

    for row in valid_rows:

        name = Path(row["source_image"]).name
        digest = row["source_image_sha256"]

        if name in images:
            assert images[name] == digest

        images[name] = digest

    assert len(images) == EXPECTED_IMAGES
    assert len(valid_rows) == EXPECTED_BOXES

    return images


def load_ground_truth(label_path, width, height):

    objects = []

    for line in label_path.read_text().splitlines():

        if not line.strip():
            continue

        parts = line.split()

        assert len(parts) == 5

        original_id = int(parts[0])

        cx, cy, bw, bh = map(float, parts[1:])

        assert original_id in CLASS_MAPPING
        assert 0 <= cx <= 1
        assert 0 <= cy <= 1
        assert 0 < bw <= 1
        assert 0 < bh <= 1

        x1 = max(0.0, (cx - bw / 2) * width)
        y1 = max(0.0, (cy - bh / 2) * height)

        x2 = min(
            float(width),
            (cx + bw / 2) * width
        )

        y2 = min(
            float(height),
            (cy + bh / 2) * height
        )

        assert x2 > x1
        assert y2 > y1

        class_id = CLASS_MAPPING[original_id]

        objects.append({
            "box": [x1, y1, x2, y2],
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "original_class_id": original_id
        })

    return objects


def verify_dataset():

    images = load_development_manifest()

    records = []
    counts = Counter()

    for name, expected_hash in sorted(images.items()):

        image_path = IMAGE_DIR / name

        label_path = (
            LABEL_DIR
            / f"{Path(name).stem}.txt"
        )

        assert image_path.exists(), image_path
        assert label_path.exists(), label_path

        assert (
            sha256_file(image_path)
            == expected_hash
        ), f"Image checksum mismatch: {name}"

        image = cv2.imread(str(image_path))

        assert image is not None

        height, width = image.shape[:2]

        ground_truth = load_ground_truth(
            label_path,
            width,
            height
        )

        for obj in ground_truth:
            counts[obj["class_id"]] += 1

        records.append({
            "image": name,
            "image_path": str(image_path),
            "label_path": str(label_path),
            "image_sha256": expected_hash,
            "label_sha256": sha256_file(label_path),
            "width": width,
            "height": height,
            "ground_truth": ground_truth
        })

        del image

    assert sum(counts.values()) == EXPECTED_BOXES

    assert [
        counts[i] for i in range(7)
    ] == EXPECTED_COUNTS

    print("Development images:", len(records))
    print("Ground truth boxes:", sum(counts.values()))
    print("Dataset integrity: PASS")

    return records


# ============================================================
# CLASSIFIER PROBABILITY EXTRACTION
# ============================================================

@torch.inference_mode()
def extract_probabilities(
    model,
    tensors,
    valid_indices,
    device
):

    output = {}

    for start in range(
        0,
        len(tensors),
        CLASSIFIER_BATCH_SIZE
    ):

        end = start + CLASSIFIER_BATCH_SIZE

        batch = torch.stack(
            tensors[start:end]
        ).to(device)

        logits = model(batch)

        assert torch.isfinite(logits).all().item()

        probabilities = torch.softmax(
            logits,
            dim=1
        ).cpu().numpy()

        assert probabilities.shape[1] == 7

        assert np.isfinite(probabilities).all()

        assert np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-5
        )

        for index, probability in zip(
            valid_indices[start:end],
            probabilities
        ):

            class_id = int(np.argmax(probability))

            output[index] = {
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "confidence": float(
                    probability[class_id]
                ),
                "probabilities": [
                    float(value)
                    for value in probability
                ]
            }

        del batch, logits, probabilities

    return output


# ============================================================
# CACHE ONE IMAGE
# ============================================================

def cache_image(pipeline, record):

    image = cv2.imread(record["image_path"])

    assert image is not None

    device = pipeline.device

    synchronize(device)

    start = time.perf_counter()

    candidates = pipeline.detect_candidates(image)

    synchronize(device)

    detector_ms = (
        time.perf_counter() - start
    ) * 1000

    start = time.perf_counter()

    baseline = apply_final_nms(candidates)

    baseline_nms_ms = (
        time.perf_counter() - start
    ) * 1000

    start = time.perf_counter()

    tensors, valid_indices = (
        pipeline.prepare_crops(
            image,
            candidates
        )
    )

    crop_ms = (
        time.perf_counter() - start
    ) * 1000

    valid_set = set(valid_indices)

    cached_candidates = []

    for index, candidate in enumerate(candidates):

        cached_candidates.append({
            "candidate_id": index,
            "box": candidate["box"],
            "original_class_id": (
                candidate["original_class_id"]
            ),
            "yolo_class_id": candidate["class_id"],
            "yolo_class_name": candidate["class_name"],
            "yolo_confidence": (
                candidate["yolo_confidence"]
            ),
            "valid_crop": index in valid_set,
            "V3B": None,
            "V3C": None
        })

    timings = {
        "detector_ms": detector_ms,
        "baseline_nms_ms": baseline_nms_ms,
        "crop_preparation_ms": crop_ms
    }

    for variant in VARIANTS:

        synchronize(device)

        start = time.perf_counter()

        probabilities = extract_probabilities(
            pipeline.classifiers[variant],
            tensors,
            valid_indices,
            device
        )

        synchronize(device)

        timings[f"{variant}_classifier_ms"] = (
            time.perf_counter() - start
        ) * 1000

        assert len(probabilities) == len(valid_indices)

        for index, result in probabilities.items():

            cached_candidates[index][variant] = result

    threshold_counts = {}

    for threshold in CANDIDATE_THRESHOLDS:

        retained = [
            candidate
            for candidate in cached_candidates
            if candidate["yolo_confidence"] >= threshold
        ]

        threshold_counts[str(threshold)] = {
            "candidates": len(retained),
            "valid_crops": sum(
                candidate["valid_crop"]
                for candidate in retained
            ),
            "fallback_crops": sum(
                not candidate["valid_crop"]
                for candidate in retained
            )
        }

    result = {
        "image": record["image"],
        "image_sha256": record["image_sha256"],
        "label_sha256": record["label_sha256"],
        "width": record["width"],
        "height": record["height"],
        "ground_truth": record["ground_truth"],
        "raw_candidates": len(candidates),
        "valid_crops": len(valid_indices),
        "fallback_crops": (
            len(candidates) - len(valid_indices)
        ),
        "baseline_predictions": baseline,
        "candidates": cached_candidates,
        "threshold_counts": threshold_counts,
        "timings": timings
    }

    del image, tensors

    return result


# ============================================================
# PILOT GROUND TRUTH MATCHING
# ============================================================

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

    return intersection / union if union > 0 else 0.0


def fixed_threshold_metrics(
    predictions,
    ground_truth,
    confidence=0.25,
    iou_threshold=0.50
):

    predictions = sorted(
        [
            p for p in predictions
            if p["confidence"] >= confidence
        ],
        key=lambda p: p["confidence"],
        reverse=True
    )

    matched = set()
    tp = 0
    fp = 0

    for prediction in predictions:

        eligible = []

        for index, target in enumerate(ground_truth):

            if index in matched:
                continue

            if (
                target["class_id"]
                != prediction["class_id"]
            ):
                continue

            overlap = box_iou(
                prediction["box"],
                target["box"]
            )

            if overlap >= iou_threshold:
                eligible.append((overlap, index))

        if eligible:

            _, best_index = max(eligible)

            matched.add(best_index)
            tp += 1

        else:

            fp += 1

    fn = len(ground_truth) - tp

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def reconstruct_predictions(record, variant):

    if variant == "V3A":
        return record["baseline_predictions"]

    predictions = []

    for candidate in record["candidates"]:

        classifier = candidate[variant]

        if classifier is None:

            class_id = candidate["yolo_class_id"]
            score = candidate["yolo_confidence"]

        else:

            class_id = classifier["class_id"]

            score = (
                candidate["yolo_confidence"]
                * classifier["confidence"]
            )

        predictions.append({
            "box": candidate["box"],
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "confidence": score
        })

    return apply_final_nms(predictions)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true"
    )

    args = parser.parse_args()

    output_dir = ROOT / "runs" / (
        "coral_v3_development_cache_pilot"
        if args.pilot
        else "coral_v3_development_cache"
    )

    if output_dir.exists():

        raise FileExistsError(
            f"Output already exists: {output_dir}"
        )

    print("=" * 70)
    print("OCEAN-NET — CORAL V3 DEVELOPMENT CACHE")
    print("=" * 70)

    print("Pilot mode:", args.pilot)
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")

    manifest_hash = sha256_file(MANIFEST)

    records = verify_dataset()

    if args.pilot:

        records = records[:3]

    print("Images selected:", len(records))

    pipeline = CoralV3Pipeline()

    print("\nRunning warm-up...")

    pipeline.detect_candidates(
        np.zeros(
            (640, 640, 3),
            dtype=np.uint8
        )
    )

    with torch.inference_mode():

        for model in pipeline.classifiers.values():

            dummy = torch.zeros(
                1, 3, 224, 224,
                device=pipeline.device
            )

            output = model(dummy)

            assert output.shape == (1, 7)
            assert torch.isfinite(output).all().item()

    synchronize(pipeline.device)

    print("Warm-up: PASS")

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    cache_path = output_dir / "predictions.jsonl"

    total_candidates = 0
    total_valid_crops = 0
    total_fallbacks = 0

    timing_rows = []

    threshold_totals = {
        str(threshold): Counter()
        for threshold in CANDIDATE_THRESHOLDS
    }

    metric_totals = {
        variant: Counter()
        for variant in ["V3A", "V3B", "V3C"]
    }

    started = time.perf_counter()

    with cache_path.open("w") as cache_file:

        for index, record in enumerate(records, 1):

            result = cache_image(
                pipeline,
                record
            )

            total_candidates += result["raw_candidates"]
            total_valid_crops += result["valid_crops"]
            total_fallbacks += result["fallback_crops"]

            timing_rows.append({
                "image": result["image"],
                "raw_candidates": result["raw_candidates"],
                "valid_crops": result["valid_crops"],
                "fallback_crops": result["fallback_crops"],
                **result["timings"]
            })

            for threshold, counts in (
                result["threshold_counts"].items()
            ):

                threshold_totals[threshold].update(
                    counts
                )

            result["fixed_threshold_metrics"] = {}

            for variant in ["V3A", "V3B", "V3C"]:

                predictions = reconstruct_predictions(
                    result,
                    variant
                )

                metrics = fixed_threshold_metrics(
                    predictions,
                    result["ground_truth"]
                )

                result["fixed_threshold_metrics"][
                    variant
                ] = metrics

                metric_totals[variant].update({
                    key: metrics[key]
                    for key in ["TP", "FP", "FN"]
                })

            cache_file.write(
                json.dumps(
                    result,
                    allow_nan=False
                ) + "\n"
            )

            cache_file.flush()

            print(
                f"[{index:02d}/{len(records):02d}] "
                f"{result['image']} | "
                f"GT={len(result['ground_truth'])} | "
                f"Candidates={result['raw_candidates']} | "
                f"Crops={result['valid_crops']} | "
                f"Fallback={result['fallback_crops']}",
                flush=True
            )

            if args.pilot:

                for variant, metrics in (
                    result["fixed_threshold_metrics"]
                    .items()
                ):

                    print(
                        f"  {variant}: "
                        f"TP={metrics['TP']} "
                        f"FP={metrics['FP']} "
                        f"FN={metrics['FN']} "
                        f"F1={metrics['f1']:.4f}"
                    )

            del result

    elapsed = time.perf_counter() - started

    # Verify source data and checkpoints remain unchanged.

    pipeline.verify_integrity()

    assert sha256_file(MANIFEST) == manifest_hash

    for record in records:

        assert (
            sha256_file(Path(record["image_path"]))
            == record["image_sha256"]
        )

        assert (
            sha256_file(Path(record["label_path"]))
            == record["label_sha256"]
        )

    print("\n--- CANDIDATE FILTERING ANALYSIS ---")

    threshold_rows = []

    for threshold in CANDIDATE_THRESHOLDS:

        counts = threshold_totals[str(threshold)]

        reduction = (
            100 * (
                1 - counts["valid_crops"]
                / total_valid_crops
            )
            if total_valid_crops else 0.0
        )

        row = {
            "threshold": threshold,
            "candidates": counts["candidates"],
            "valid_crops": counts["valid_crops"],
            "fallback_crops": counts["fallback_crops"],
            "crop_reduction_percent": reduction
        }

        threshold_rows.append(row)

        print(
            f"Threshold={threshold:.3f} | "
            f"Candidates={counts['candidates']} | "
            f"Crops={counts['valid_crops']} | "
            f"Reduction={reduction:.2f}%"
        )

    print("\n--- FIXED THRESHOLD DEVELOPMENT METRICS ---")

    summary_metrics = {}

    for variant, counts in metric_totals.items():

        tp = counts["TP"]
        fp = counts["FP"]
        fn = counts["FN"]

        precision = tp / (tp + fp) if tp + fp else 0.0

        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall else 0.0
        )

        summary_metrics[variant] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "micro_precision": precision,
            "micro_recall": recall,
            "micro_f1": f1
        }

        print(
            f"{variant} | "
            f"TP={tp} FP={fp} FN={fn} | "
            f"P={precision:.4f} | "
            f"R={recall:.4f} | "
            f"F1={f1:.4f}"
        )

    def save_csv(path, rows):

        with path.open("w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys())
            )

            writer.writeheader()
            writer.writerows(rows)

    save_csv(
        output_dir / "candidate_threshold_summary.csv",
        threshold_rows
    )

    save_csv(
        output_dir / "inference_timings.csv",
        timing_rows
    )

    receipt = {
        "experiment": "coral_v3_development_cache",
        "pilot": args.pilot,
        "device": pipeline.device,
        "images": len(records),
        "ground_truth_boxes": sum(
            len(record["ground_truth"])
            for record in records
        ),
        "raw_candidates": total_candidates,
        "valid_crops": total_valid_crops,
        "fallback_crops": total_fallbacks,
        "class_names": CLASS_NAMES,
        "candidate_thresholds": CANDIDATE_THRESHOLDS,
        "cached_minimum_yolo_confidence": 0.001,
        "cached_maximum_yolo_candidates": 300,
        "fixed_confidence_threshold": 0.25,
        "fixed_iou_threshold": 0.50,
        "two_stage_score": "multiplication",
        "fixed_threshold_metrics": summary_metrics,
        "elapsed_seconds": elapsed,
        "checkpoint_hashes": pipeline.initial_hashes,
        "manifest_sha256": manifest_hash,
        "cache_sha256": sha256_file(cache_path),
        "source_integrity": "PASS",
        "checkpoint_integrity": "PASS",
        "historical_test_loaded": False,
        "external_lini_loaded": False,
        "rov_footage_loaded": False,
        "retraining": False,
        "manual_annotation": False,
        "completed": True
    }

    with (
        output_dir / "cache_receipt.json"
    ).open("w") as file:

        json.dump(
            receipt,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("DEVELOPMENT CACHE COMPLETED")
    print("=" * 70)

    print("Images processed:", len(records))
    print("Total raw candidates:", total_candidates)
    print("Total valid crops:", total_valid_crops)
    print("Total fallback crops:", total_fallbacks)
    print("Elapsed seconds:", round(elapsed, 2))

    print("Source integrity: PASS")
    print("Checkpoint integrity: PASS")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")

    print("Results saved to:", output_dir)


if __name__ == "__main__":
    main()
