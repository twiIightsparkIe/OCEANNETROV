import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from coral_v3_pipeline import (
    CoralV3Pipeline,
    apply_final_nms,
    synchronize,
)

ROOT = Path(__file__).resolve().parent

CACHE = (
    ROOT / "runs"
    / "coral_v3_development_cache"
    / "predictions.jsonl"
)

MANIFEST = (
    ROOT / "runs"
    / "coral_classifier_preparation_v3"
    / "crop_manifest.csv"
)

CONFIGS = [
    ("V3A_baseline", "V3A", 0.001, "F0", 0.40),
    ("V3B_T0.001_F1", "V3B", 0.001, "F1", 0.25),
    ("V3B_T0.010_F4", "V3B", 0.010, "F4", 0.60),
    ("V3B_T0.025_F1", "V3B", 0.025, "F1", 0.25),
    ("V3B_T0.050_F1", "V3B", 0.050, "F1", 0.25),
    ("V3B_T0.250_F1", "V3B", 0.250, "F1", 0.25),
    ("V3B_T0.250_F4", "V3B", 0.250, "F4", 0.55),
    ("V3C_T0.250_F1", "V3C", 0.250, "F1", 0.30),
]


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def valid_box(box):
    if len(box) != 4:
        return False

    if not all(math.isfinite(float(v)) for v in box):
        return False

    x1, y1, x2, y2 = box

    return x2 > x1 and y2 > y1


def fusion_score(yolo, classifier, method):
    if classifier is None:
        return yolo

    if method == "F0":
        return yolo

    if method == "F1":
        return yolo * classifier

    if method == "F2":
        return math.sqrt(yolo * classifier)

    if method == "F3":
        return 0.7 * yolo + 0.3 * classifier

    if method == "F4":
        return 0.5 * yolo + 0.5 * classifier

    raise ValueError(method)


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area_a = (
        max(0, a[2] - a[0])
        * max(0, a[3] - a[1])
    )

    area_b = (
        max(0, b[2] - b[0])
        * max(0, b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def match_predictions(predictions, ground_truth):
    matched = set()
    tp = 0
    fp = 0

    predictions = sorted(
        predictions,
        key=lambda p: p["confidence"],
        reverse=True,
    )

    for pred in predictions:
        best_index = None
        best_iou = 0.5

        for index, gt in enumerate(ground_truth):
            if index in matched:
                continue

            if pred["class_id"] != gt["class_id"]:
                continue

            overlap = iou(pred["box"], gt["box"])

            if overlap >= best_iou:
                best_iou = overlap
                best_index = index

        if best_index is None:
            fp += 1
        else:
            matched.add(best_index)
            tp += 1

    fn = len(ground_truth) - len(matched)

    return tp, fp, fn


def calculate_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return precision, recall, f1


def write_csv(path, rows):
    if not rows:
        return

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def resolve_images():
    image_map = {}

    with open(MANIFEST, newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != "valid":
                continue

            source = Path(row["source_image"])

            possibilities = [
                source,
                ROOT / source,
                ROOT / "dataset" / "coral"
                / "valid" / "images" / source.name,
            ]

            for path in possibilities:
                if path.is_file():
                    image_map[source.name] = path
                    break

    return image_map


def sync(pipeline):
    synchronize(pipeline.device)


def infer(pipeline, image, config):
    name, variant, candidate_t, fusion, operating_t = config

    sync(pipeline)
    start = time.perf_counter()

    candidates = pipeline.detect_candidates(image)

    sync(pipeline)
    detector_end = time.perf_counter()

    raw_count = len(candidates)

    candidates = [
        dict(p) for p in candidates
        if valid_box(p["box"])
    ]

    valid_count = len(candidates)

    crop_ms = 0.0
    classifier_ms = 0.0
    crop_count = 0
    fallback_count = 0

    if variant == "V3A":
        predictions = candidates

        for pred in predictions:
            pred["confidence"] = float(
                pred["yolo_confidence"]
            )

    else:
        candidates = [
            p for p in candidates
            if p["yolo_confidence"] >= candidate_t
        ]

        crop_start = time.perf_counter()

        tensors, valid_indices = (
            pipeline.prepare_crops(image, candidates)
        )

        sync(pipeline)
        crop_end = time.perf_counter()

        crop_count = len(valid_indices)
        fallback_count = len(candidates) - crop_count

        crop_ms = (crop_end - crop_start) * 1000

        classifier_start = time.perf_counter()

        if crop_count:
            predictions = pipeline.classify_crops(
                candidates,
                tensors,
                valid_indices,
                variant,
            )
        else:
            predictions = candidates

        sync(pipeline)
        classifier_end = time.perf_counter()

        classifier_ms = (
            classifier_end - classifier_start
        ) * 1000

    fusion_start = time.perf_counter()

    for pred in predictions:
        yolo = float(pred["yolo_confidence"])

        classifier = pred.get(
            "classifier_confidence"
        )

        if classifier is not None:
            classifier = float(classifier)

        pred["confidence"] = fusion_score(
            yolo, classifier, fusion
        )

    predictions = apply_final_nms(predictions)

    predictions = [
        p for p in predictions
        if p["confidence"] >= operating_t
    ]

    sync(pipeline)
    end = time.perf_counter()

    timings = {
        "detector_ms": (
            detector_end - start
        ) * 1000,

        "crop_preparation_ms": crop_ms,

        "classifier_ms": classifier_ms,

        "fusion_nms_ms": (
            end - fusion_start
        ) * 1000,

        "total_ms": (end - start) * 1000,

        "raw_candidates": raw_count,

        "valid_candidates": valid_count,

        "classifier_crops": crop_count,

        "fallback_crops": fallback_count,

        "final_predictions": len(predictions),
    }

    return predictions, timings


def reconstruct_cached(row, config):
    name, variant, candidate_t, fusion, operating_t = config

    if variant == "V3A":
        predictions = [
            dict(p)
            for p in row["baseline_predictions"]
            if valid_box(p["box"])
        ]

    else:
        predictions = []

        for candidate in row["candidates"]:
            if not valid_box(candidate["box"]):
                continue

            yolo = float(
                candidate["yolo_confidence"]
            )

            if yolo < candidate_t:
                continue

            classification = candidate.get(variant)

            if classification is None:
                class_id = candidate["yolo_class_id"]
                classifier = None
            else:
                class_id = classification["class_id"]
                classifier = classification["confidence"]

            predictions.append({
                "box": candidate["box"],
                "class_id": class_id,
                "confidence": fusion_score(
                    yolo, classifier, fusion
                ),
            })

        predictions = apply_final_nms(predictions)

    return [
        p for p in predictions
        if p["confidence"] >= operating_t
    ]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot", action="store_true"
    )

    parser.add_argument(
        "--repeats", type=int, default=2
    )

    args = parser.parse_args()

    if args.repeats < 1:
        raise ValueError("Repeats must be positive.")

    output = ROOT / "runs" / (
        "coral_v3_latency_pilot"
        if args.pilot
        else "coral_v3_latency_benchmark"
    )

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}"
        )

    cache_hash = sha256_file(CACHE)
    manifest_hash = sha256_file(MANIFEST)

    with open(CACHE) as f:
        rows = [
            json.loads(line)
            for line in f if line.strip()
        ]

    assert len(rows) == 54

    assert sum(
        len(r["ground_truth"]) for r in rows
    ) == 779

    image_map = resolve_images()

    if args.pilot:
        rows = rows[:3]

    print("=" * 72)
    print("OCEAN-NET — ACTUAL LATENCY BENCHMARK")
    print("=" * 72)

    print("Pilot:", args.pilot)
    print("Images:", len(rows))
    print("Configurations:", len(CONFIGS))
    print("Repeats:", args.repeats)

    print(
        "Measured inference runs:",
        len(rows) * len(CONFIGS) * args.repeats,
    )

    print("Neural network inference: YES")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")

    pipeline = CoralV3Pipeline()

    print("Device:", pipeline.device)

    for row in rows:
        path = image_map[Path(row["image"]).name]

        assert sha256_file(path) == row["image_sha256"]

    print("Source image integrity: PASS")

    warmup_image = cv2.imread(
        str(image_map[Path(rows[0]["image"]).name])
    )

    assert warmup_image is not None

    print("\n--- WARMUP ---")

    for config in CONFIGS:
        infer(pipeline, warmup_image, config)
        print("Warmup completed:", config[0])

    del warmup_image

    records = []
    consistency = []

    start_all = time.perf_counter()

    for image_index, row in enumerate(rows):
        image_name = Path(row["image"]).name
        path = image_map[image_name]

        image = cv2.imread(str(path))

        assert image is not None

        gt = row["ground_truth"]

        print(
            f"\n[{image_index + 1}/{len(rows)}] "
            f"{image_name}"
        )

        for repeat in range(args.repeats):

            # Rotate execution order to reduce
            # systematic ordering and thermal bias.
            offset = (
                image_index + repeat
            ) % len(CONFIGS)

            ordered = (
                CONFIGS[offset:]
                + CONFIGS[:offset]
            )

            for config in ordered:
                predictions, timings = infer(
                    pipeline, image, config
                )

                tp, fp, fn = match_predictions(
                    predictions, gt
                )

                records.append({
                    "configuration": config[0],
                    "image": image_name,
                    "repeat": repeat + 1,
                    **timings,
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                })

                cached = reconstruct_cached(
                    row, config
                )

                cached_metrics = match_predictions(
                    cached, gt
                )

                consistent = (
                    (tp, fp, fn) == cached_metrics
                    and len(predictions) == len(cached)
                )

                consistency.append({
                    "configuration": config[0],
                    "image": image_name,
                    "repeat": repeat + 1,
                    "actual_predictions": len(predictions),
                    "cached_predictions": len(cached),
                    "actual_TP": tp,
                    "cached_TP": cached_metrics[0],
                    "actual_FP": fp,
                    "cached_FP": cached_metrics[1],
                    "actual_FN": fn,
                    "cached_FN": cached_metrics[2],
                    "aggregate_metrics_match": consistent,
                })

                print(
                    f"  {config[0]:22s} "
                    f"repeat={repeat + 1} "
                    f"ms={timings['total_ms']:.2f} "
                    f"crops={timings['classifier_crops']} "
                    f"cache_match={consistent}"
                )

        del image

    summary = []

    for config in CONFIGS:
        name = config[0]

        selected = [
            r for r in records
            if r["configuration"] == name
        ]

        first_repeat = [
            r for r in selected
            if r["repeat"] == 1
        ]

        times = [
            r["total_ms"] for r in selected
        ]

        mean_ms = statistics.mean(times)

        tp = sum(r["TP"] for r in first_repeat)
        fp = sum(r["FP"] for r in first_repeat)
        fn = sum(r["FN"] for r in first_repeat)

        precision, recall, f1 = calculate_metrics(
            tp, fp, fn
        )

        matching = [
            r for r in consistency
            if r["configuration"] == name
        ]

        summary.append({
            "configuration": name,
            "variant": config[1],
            "candidate_threshold": config[2],
            "fusion": config[3],
            "operating_threshold": config[4],
            "images": len(rows),
            "measured_runs": len(selected),
            "mean_latency_ms": mean_ms,
            "median_latency_ms": statistics.median(times),
            "p95_latency_ms": float(
                np.percentile(times, 95)
            ),
            "min_latency_ms": min(times),
            "max_latency_ms": max(times),
            "effective_inference_fps": 1000 / mean_ms,
            "mean_detector_ms": statistics.mean(
                r["detector_ms"] for r in selected
            ),
            "mean_crop_preparation_ms": statistics.mean(
                r["crop_preparation_ms"] for r in selected
            ),
            "mean_classifier_ms": statistics.mean(
                r["classifier_ms"] for r in selected
            ),
            "mean_fusion_nms_ms": statistics.mean(
                r["fusion_nms_ms"] for r in selected
            ),
            "mean_classifier_crops": statistics.mean(
                r["classifier_crops"] for r in selected
            ),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "micro_precision": precision,
            "micro_recall": recall,
            "micro_f1": f1,
            "aggregate_cache_match_rate": (
                sum(
                    r["aggregate_metrics_match"]
                    for r in matching
                ) / len(matching)
            ),
        })

    baseline_ms = summary[0]["mean_latency_ms"]
    unfiltered_ms = summary[1]["mean_latency_ms"]

    for row in summary:
        row["speedup_vs_yolo"] = (
            baseline_ms / row["mean_latency_ms"]
        )

        row["speedup_vs_unfiltered_v3b"] = (
            unfiltered_ms / row["mean_latency_ms"]
        )

    assert sha256_file(CACHE) == cache_hash
    assert sha256_file(MANIFEST) == manifest_hash

    pipeline.verify_integrity()

    for row in rows:
        path = image_map[Path(row["image"]).name]
        assert sha256_file(path) == row["image_sha256"]

    output.mkdir(parents=True, exist_ok=False)

    write_csv(
        output / "per_inference_timings.csv",
        records,
    )

    write_csv(
        output / "configuration_summary.csv",
        summary,
    )

    write_csv(
        output / "cache_consistency.csv",
        consistency,
    )

    elapsed = time.perf_counter() - start_all

    receipt = {
        "experiment": "coral_v3_actual_latency",
        "pilot": args.pilot,
        "device": str(pipeline.device),
        "images": len(rows),
        "configurations": len(CONFIGS),
        "repeats": args.repeats,
        "measured_runs": len(records),
        "elapsed_seconds": elapsed,
        "cache_integrity": "PASS",
        "checkpoint_integrity": "PASS",
        "source_image_integrity": "PASS",
        "cache_sha256": cache_hash,
        "manifest_sha256": manifest_hash,
        "image_decoding_included": False,
        "visualization_included": False,
        "warmup_included": False,
        "cache_comparison_included_in_latency": False,
        "retraining": False,
        "manual_annotation": False,
        "historical_test_loaded": False,
        "external_lini_loaded": False,
        "rov_footage_loaded": False,
        "final_model_selected": False,
        "summary": summary,
    }

    with open(
        output / "benchmark_receipt.json", "w"
    ) as f:
        json.dump(receipt, f, indent=2)

    print("\n--- BENCHMARK SUMMARY ---")

    for row in summary:
        print(
            f"{row['configuration']:22s} "
            f"Mean={row['mean_latency_ms']:.2f}ms "
            f"P95={row['p95_latency_ms']:.2f}ms "
            f"FPS={row['effective_inference_fps']:.2f} "
            f"F1={row['micro_f1']:.4f} "
            f"Crops={row['mean_classifier_crops']:.2f} "
            f"CacheMatch="
            f"{row['aggregate_cache_match_rate']:.2%}"
        )

    print("\n" + "=" * 72)
    print("ACTUAL LATENCY BENCHMARK COMPLETED")
    print("=" * 72)

    print("Measured inference runs:", len(records))
    print("Elapsed seconds:", round(elapsed, 2))
    print("Cache integrity: PASS")
    print("Checkpoint integrity: PASS")
    print("Source image integrity: PASS")

    if all(
        r["aggregate_metrics_match"]
        for r in consistency
    ):
        print("Aggregate cache consistency: PASS")
    else:
        print("Aggregate cache consistency: REVIEW")

    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")
    print("Final model selected: NO")
    print("Results:", output)


if __name__ == "__main__":
    main()
