from pathlib import Path
from collections import Counter
from contextlib import redirect_stdout
import argparse
import csv
import hashlib
import io
import json
import math
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from coral_v3_pipeline import apply_final_nms

from cache_coral_v3_development import (
    fixed_threshold_metrics
)


# ============================================================
# OCEAN-NET
# CORAL V3 CONFIDENCE FUSION OPTIMIZATION
# ============================================================

ROOT = Path(__file__).resolve().parent

CLASSES = [
    "branching",
    "encrusting",
    "foliose",
    "massive",
    "mushroom",
    "submassive",
    "tabulate"
]

THRESHOLDS = [
    0.001,
    0.01,
    0.025,
    0.05,
    0.10,
    0.15,
    0.25
]

FUSIONS = [
    "F0",
    "F1",
    "F2",
    "F3",
    "F4"
]

FUSION_NAMES = {
    "F0": "YOLO confidence",
    "F1": "Multiplication",
    "F2": "Geometric mean",
    "F3": "YOLO weighted average",
    "F4": "Equal weighted average"
}

CONFIDENCE = 0.25
IOU_THRESHOLD = 0.50

EXPECTED_HASHES = {
    "V3A": (
        "962fe01942cf01d657627cf37f48591a93"
        "c9e04b58393344848d1c68becbc330"
    ),
    "V3B": (
        "4ebbd8bd1b1c6d6846873fdb5e8aa3248"
        "15e91540c41f63478bef26bddbc9cad"
    ),
    "V3C": (
        "0ab04b3ca6880bd02eae9e5ee8452455"
        "f6d1e395b7712664d927399dd333245c"
    )
}

MODEL_PATHS = {
    "V3A": ROOT / "runs/coral_model_v2-3/weights/best.pt",
    "V3B": ROOT / "runs/coral_v3_classifiers/V3B/best.pt",
    "V3C": ROOT / "runs/coral_v3_classifiers/V3C/best.pt"
}


# ============================================================
# INTEGRITY
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def verify_checkpoints():

    for variant, path in MODEL_PATHS.items():

        assert path.exists(), path

        actual = sha256_file(path)

        assert actual == EXPECTED_HASHES[variant], (
            f"{variant} checkpoint mismatch"
        )

    print("Checkpoint integrity: PASS")


def load_cache(pilot):

    directory = ROOT / "runs" / (
        "coral_v3_development_cache_pilot"
        if pilot
        else "coral_v3_development_cache"
    )

    receipt_path = directory / "cache_receipt.json"
    cache_path = directory / "predictions.jsonl"

    receipt = json.loads(
        receipt_path.read_text()
    )

    assert receipt["completed"]
    assert receipt["pilot"] == pilot

    assert not receipt["historical_test_loaded"]
    assert not receipt["external_lini_loaded"]
    assert not receipt["rov_footage_loaded"]

    assert (
        sha256_file(cache_path)
        == receipt["cache_sha256"]
    )

    records = [
        json.loads(line)
        for line in cache_path.read_text().splitlines()
        if line.strip()
    ]

    assert len(records) == (3 if pilot else 54)

    assert sum(
        len(record["ground_truth"])
        for record in records
    ) == (53 if pilot else 779)

    assert len({
        record["image"]
        for record in records
    }) == len(records)

    assert sum(
        len(record["candidates"])
        for record in records
    ) == receipt["raw_candidates"]

    for record in records:

        image_path = (
            ROOT / "dataset/coral/valid/images"
            / record["image"]
        )

        label_path = (
            ROOT / "dataset/coral/valid/labels"
            / f"{Path(record['image']).stem}.txt"
        )

        assert (
            sha256_file(image_path)
            == record["image_sha256"]
        )

        assert (
            sha256_file(label_path)
            == record["label_sha256"]
        )

        for candidate in record["candidates"]:

            score = candidate["yolo_confidence"]

            assert math.isfinite(score)
            assert 0 <= score <= 1

            for variant in ["V3B", "V3C"]:

                classifier = candidate[variant]

                if classifier is None:

                    assert not candidate["valid_crop"]
                    continue

                assert candidate["valid_crop"]

                probabilities = np.asarray(
                    classifier["probabilities"],
                    dtype=float
                )

                assert probabilities.shape == (7,)
                assert np.isfinite(probabilities).all()
                assert (probabilities >= 0).all()

                assert np.isclose(
                    probabilities.sum(),
                    1.0,
                    atol=1e-5
                )

                assert int(
                    probabilities.argmax()
                ) == classifier["class_id"]

                assert np.isclose(
                    probabilities.max(),
                    classifier["confidence"],
                    atol=1e-5
                )

    print("Cache integrity: PASS")
    print("Source image and label integrity: PASS")
    print("Images:", len(records))

    return records, receipt, cache_path


# ============================================================
# CONFIDENCE FUSION
# ============================================================

def fuse(yolo_score, classifier_score, method):

    if method == "F0":
        return yolo_score

    if method == "F1":
        return yolo_score * classifier_score

    if method == "F2":
        return math.sqrt(
            yolo_score * classifier_score
        )

    if method == "F3":
        return (
            0.7 * yolo_score
            + 0.3 * classifier_score
        )

    if method == "F4":
        return (
            0.5 * yolo_score
            + 0.5 * classifier_score
        )

    raise ValueError(method)


def reconstruct(record, variant, threshold, method):

    if variant == "V3A":

        return (
            record["baseline_predictions"],
            0,
            len(record["candidates"]),
            0
        )

    predictions = []
    crops = 0
    retained = 0
    fallbacks = 0

    for candidate in record["candidates"]:

        yolo_score = candidate["yolo_confidence"]

        if yolo_score < threshold:
            continue

        retained += 1

        classifier = candidate[variant]

        if classifier is None:

            class_id = candidate["yolo_class_id"]
            confidence = yolo_score

            fallbacks += 1

        else:

            class_id = classifier["class_id"]

            confidence = fuse(
                yolo_score,
                classifier["confidence"],
                method
            )

            crops += 1

        predictions.append({
            "box": candidate["box"],
            "class_id": class_id,
            "class_name": CLASSES[class_id],
            "confidence": float(confidence)
        })

    if predictions:
        predictions = apply_final_nms(predictions)

    return predictions, crops, retained, fallbacks


# ============================================================
# COCO GROUND TRUTH
# ============================================================

def xyxy_to_xywh(box):

    x1, y1, x2, y2 = map(float, box)

    assert x2 > x1
    assert y2 > y1

    return [
        x1,
        y1,
        x2 - x1,
        y2 - y1
    ]


def build_coco_ground_truth(records):

    images = []
    annotations = []

    categories = [
        {
            "id": index + 1,
            "name": name,
            "supercategory": "coral"
        }
        for index, name in enumerate(CLASSES)
    ]

    annotation_id = 1

    for image_id, record in enumerate(records, 1):

        images.append({
            "id": image_id,
            "file_name": record["image"],
            "width": record["width"],
            "height": record["height"]
        })

        for target in record["ground_truth"]:

            box = xyxy_to_xywh(target["box"])

            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": target["class_id"] + 1,
                "bbox": box,
                "area": box[2] * box[3],
                "iscrowd": 0
            })

            annotation_id += 1

    dataset = {
        "info": {
            "description": "OCEAN-NET development set"
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories
    }

    coco = COCO()
    coco.dataset = dataset

    with redirect_stdout(io.StringIO()):
        coco.createIndex()

    return coco


# ============================================================
# COCO EVALUATION
# ============================================================

def evaluate_coco(coco_gt, predictions):

    if not predictions:

        return {
            "mAP50": 0.0,
            "mAP75": 0.0,
            "mAP50_95": 0.0,
            "per_class_ap50": {
                name: 0.0 for name in CLASSES
            }
        }

    with redirect_stdout(io.StringIO()):

        coco_dt = coco_gt.loadRes(predictions)

        evaluator = COCOeval(
            coco_gt,
            coco_dt,
            "bbox"
        )

        evaluator.params.maxDets = [
            1, 10, 100
        ]

        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    precision = evaluator.eval["precision"]

    per_class_ap50 = {}

    for index, name in enumerate(CLASSES):

        values = precision[
            0, :, index, 0, -1
        ]

        values = values[values > -1]

        per_class_ap50[name] = (
            float(values.mean())
            if values.size
            else None
        )

    return {
        "mAP50": float(evaluator.stats[1]),
        "mAP75": float(evaluator.stats[2]),
        "mAP50_95": float(evaluator.stats[0]),
        "per_class_ap50": per_class_ap50
    }


# ============================================================
# FIXED OPERATING POINT METRICS
# ============================================================

def calculate_metrics(tp, fp, fn):

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else 0.0
    )

    return precision, recall, f1


def evaluate_configuration(
    records,
    coco_gt,
    variant,
    threshold,
    method,
    total_cached_crops
):

    start = time.perf_counter()

    totals = Counter()

    class_totals = {
        index: Counter()
        for index in range(7)
    }

    coco_predictions = []

    total_crops = 0
    total_candidates = 0
    total_fallbacks = 0

    per_image = []

    for image_id, record in enumerate(records, 1):

        predictions, crops, retained, fallbacks = (
            reconstruct(
                record,
                variant,
                threshold,
                method
            )
        )

        total_crops += crops
        total_candidates += retained
        total_fallbacks += fallbacks

        metrics = fixed_threshold_metrics(
            predictions,
            record["ground_truth"],
            confidence=CONFIDENCE,
            iou_threshold=IOU_THRESHOLD
        )

        totals.update({
            key: metrics[key]
            for key in ["TP", "FP", "FN"]
        })

        per_image.append({
            "image": record["image"],
            "classifier_crops": crops,
            **metrics
        })

        for class_id in range(7):

            class_predictions = [
                prediction
                for prediction in predictions
                if prediction["class_id"] == class_id
            ]

            class_targets = [
                target
                for target in record["ground_truth"]
                if target["class_id"] == class_id
            ]

            class_metrics = fixed_threshold_metrics(
                class_predictions,
                class_targets,
                confidence=CONFIDENCE,
                iou_threshold=IOU_THRESHOLD
            )

            class_totals[class_id].update({
                key: class_metrics[key]
                for key in ["TP", "FP", "FN"]
            })

        for prediction in predictions:

            coco_predictions.append({
                "image_id": image_id,
                "category_id": (
                    prediction["class_id"] + 1
                ),
                "bbox": xyxy_to_xywh(
                    prediction["box"]
                ),
                "score": float(
                    prediction["confidence"]
                )
            })

    assert (
        totals["TP"] + totals["FN"]
        == sum(
            len(record["ground_truth"])
            for record in records
        )
    )

    coco_metrics = evaluate_coco(
        coco_gt,
        coco_predictions
    )

    precision, recall, f1 = calculate_metrics(
        totals["TP"],
        totals["FP"],
        totals["FN"]
    )

    config_id = (
        "V3A_baseline"
        if variant == "V3A"
        else f"{variant}_T{threshold:.3f}_{method}"
    )

    class_rows = []

    for class_id, counts in class_totals.items():

        p, r, f = calculate_metrics(
            counts["TP"],
            counts["FP"],
            counts["FN"]
        )

        class_rows.append({
            "configuration": config_id,
            "class_name": CLASSES[class_id],
            "support": counts["TP"] + counts["FN"],
            "TP": counts["TP"],
            "FP": counts["FP"],
            "FN": counts["FN"],
            "precision": p,
            "recall": r,
            "f1": f,
            "AP50": coco_metrics[
                "per_class_ap50"
            ][CLASSES[class_id]]
        })

    supported = [
        row for row in class_rows
        if row["support"] > 0
    ]

    macro_f1 = float(np.mean([
        row["f1"] for row in supported
    ]))

    macro_recall = float(np.mean([
        row["recall"] for row in supported
    ]))

    crop_reduction = (
        100 * (
            1 - total_crops / total_cached_crops
        )
        if variant != "V3A"
        else None
    )

    result = {
        "configuration": config_id,
        "variant": variant,
        "candidate_threshold": threshold,
        "fusion": method,
        "fusion_name": FUSION_NAMES.get(
            method,
            "YOLO baseline"
        ),
        "TP": totals["TP"],
        "FP": totals["FP"],
        "FN": totals["FN"],
        "precision": precision,
        "recall": recall,
        "micro_f1": f1,
        "macro_f1": macro_f1,
        "macro_recall": macro_recall,
        "mAP50": coco_metrics["mAP50"],
        "mAP75": coco_metrics["mAP75"],
        "mAP50_95": coco_metrics["mAP50_95"],
        "classifier_crops": total_crops,
        "mean_crops_per_image": (
            total_crops / len(records)
        ),
        "retained_candidates": total_candidates,
        "fallback_crops": total_fallbacks,
        "crop_reduction_percent": crop_reduction,
        "offline_evaluation_seconds": (
            time.perf_counter() - start
        )
    }

    for row in per_image:
        row["configuration"] = config_id

    return result, class_rows, per_image


# ============================================================
# BASELINE REPRODUCTION
# ============================================================

def verify_reproduction(result, receipt):

    variant = result["variant"]

    reference = receipt[
        "fixed_threshold_metrics"
    ][variant]

    for key in ["TP", "FP", "FN"]:

        assert result[key] == reference[key], (
            f"{variant} reproduction failed: {key}"
        )

    assert np.isclose(
        result["micro_f1"],
        reference["micro_f1"],
        atol=1e-8
    )

    print(
        f"{variant} cached baseline reproduction: PASS"
    )


# ============================================================
# PARETO FRONTIER
# ============================================================

def pareto_frontier(rows):

    frontier = []

    for candidate in rows:

        dominated = False

        for other in rows:

            if other is candidate:
                continue

            no_worse = (
                other["mAP50_95"]
                >= candidate["mAP50_95"]
                and other["micro_f1"]
                >= candidate["micro_f1"]
                and other["classifier_crops"]
                <= candidate["classifier_crops"]
            )

            strictly_better = (
                other["mAP50_95"]
                > candidate["mAP50_95"]
                or other["micro_f1"]
                > candidate["micro_f1"]
                or other["classifier_crops"]
                < candidate["classifier_crops"]
            )

            if no_worse and strictly_better:

                dominated = True
                break

        if not dominated:
            frontier.append(candidate)

    return sorted(
        frontier,
        key=lambda row: (
            row["classifier_crops"],
            -row["mAP50_95"],
            -row["micro_f1"]
        )
    )


# ============================================================
# OUTPUT UTILITIES
# ============================================================

def save_csv(path, rows):

    if not rows:
        return

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def create_plots(rows, frontier, output_dir):

    for metric, label in [
        ("micro_f1", "Detection Micro F1"),
        ("mAP50", "mAP50"),
        ("mAP50_95", "mAP50-95")
    ]:

        plt.figure(figsize=(10, 6))

        for variant in ["V3B", "V3C"]:

            subset = [
                row for row in rows
                if row["variant"] == variant
            ]

            plt.scatter(
                [
                    row["mean_crops_per_image"]
                    for row in subset
                ],
                [
                    row[metric] * 100
                    for row in subset
                ],
                label=variant,
                alpha=0.65
            )

        baseline = next(
            row for row in rows
            if row["variant"] == "V3A"
        )

        plt.axhline(
            baseline[metric] * 100,
            linestyle="--",
            label="V3A baseline"
        )

        selected = [
            row for row in frontier
            if row["variant"] != "V3A"
        ]

        plt.scatter(
            [
                row["mean_crops_per_image"]
                for row in selected
            ],
            [
                row[metric] * 100
                for row in selected
            ],
            facecolors="none",
            edgecolors="black",
            s=100,
            label="Pareto candidates"
        )

        plt.xlabel("Mean classifier crops per image")
        plt.ylabel(f"{label} (%)")
        plt.title(
            f"OCEAN-NET: {label} vs workload"
        )

        plt.grid(alpha=0.2)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            output_dir / f"{metric}_vs_workload.png",
            dpi=200
        )

        plt.close()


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
        "coral_v3_fusion_optimization_pilot"
        if args.pilot
        else "coral_v3_fusion_optimization"
    )

    if output_dir.exists():

        raise FileExistsError(
            f"Output already exists: {output_dir}"
        )

    print("=" * 72)
    print("OCEAN-NET — CORAL V3 FUSION OPTIMIZATION")
    print("=" * 72)

    print("Pilot:", args.pilot)
    print("Neural network inference: NO")
    print("Retraining: NO")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")

    verify_checkpoints()

    records, receipt, cache_path = load_cache(
        args.pilot
    )

    cache_hash = sha256_file(cache_path)

    coco_gt = build_coco_ground_truth(records)

    total_cached_crops = receipt["valid_crops"]

    thresholds = (
        [0.001, 0.05, 0.25]
        if args.pilot
        else THRESHOLDS
    )

    methods = (
        ["F1", "F2"]
        if args.pilot
        else FUSIONS
    )

    configurations = [
        ("V3A", 0.001, "BASELINE")
    ]

    # Reproduce the existing two-stage results first.

    configurations.extend([
        ("V3B", 0.001, "F1"),
        ("V3C", 0.001, "F1")
    ])

    for variant in ["V3B", "V3C"]:

        for threshold in thresholds:

            for method in methods:

                config = (
                    variant,
                    threshold,
                    method
                )

                if config not in configurations:
                    configurations.append(config)

    print(
        "Total configurations:",
        len(configurations)
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    rows = []
    class_rows = []
    image_rows = []

    started = time.perf_counter()

    for index, config in enumerate(
        configurations,
        1
    ):

        variant, threshold, method = config

        result, classes, images = (
            evaluate_configuration(
                records,
                coco_gt,
                variant,
                threshold,
                method,
                total_cached_crops
            )
        )

        if (
            variant == "V3A"
            or (
                threshold == 0.001
                and method == "F1"
            )
        ):

            verify_reproduction(
                result,
                receipt
            )

        rows.append(result)
        class_rows.extend(classes)
        image_rows.extend(images)

        print(
            f"[{index:02d}/{len(configurations):02d}] "
            f"{result['configuration']} | "
            f"mAP50={result['mAP50']:.4f} | "
            f"mAP50-95={result['mAP50_95']:.4f} | "
            f"F1={result['micro_f1']:.4f} | "
            f"MacroF1={result['macro_f1']:.4f} | "
            f"Crops={result['classifier_crops']}",
            flush=True
        )

    two_stage = [
        row for row in rows
        if row["variant"] != "V3A"
    ]

    baseline = rows[0]

    ranked_map = sorted(
        two_stage,
        key=lambda row: (
            -row["mAP50_95"],
            -row["micro_f1"],
            row["classifier_crops"]
        )
    )

    ranked_f1 = sorted(
        two_stage,
        key=lambda row: (
            -row["micro_f1"],
            -row["mAP50_95"],
            row["classifier_crops"]
        )
    )

    frontier = pareto_frontier(rows)

    # Provisional efficiency shortlist:
    # At least 80% fewer crops, and no reduction
    # below baseline mAP50-95 or micro F1.

    efficient = [
        row for row in two_stage
        if row["crop_reduction_percent"] >= 80
        and row["mAP50_95"] >= baseline["mAP50_95"]
        and row["micro_f1"] >= baseline["micro_f1"]
    ]

    efficient.sort(
        key=lambda row: (
            -row["mAP50_95"],
            -row["micro_f1"],
            row["classifier_crops"]
        )
    )

    save_csv(
        output_dir / "all_configurations.csv",
        rows
    )

    save_csv(
        output_dir / "ranked_by_map.csv",
        ranked_map
    )

    save_csv(
        output_dir / "ranked_by_f1.csv",
        ranked_f1
    )

    save_csv(
        output_dir / "per_class_metrics.csv",
        class_rows
    )

    save_csv(
        output_dir / "per_image_metrics.csv",
        image_rows
    )

    save_csv(
        output_dir / "pareto_frontier.csv",
        frontier
    )

    save_csv(
        output_dir / "efficient_shortlist.csv",
        efficient
    )

    create_plots(
        rows,
        frontier,
        output_dir
    )

    def print_result(row):

        print(
            f"{row['configuration']} | "
            f"mAP50={row['mAP50']:.4f} | "
            f"mAP50-95={row['mAP50_95']:.4f} | "
            f"F1={row['micro_f1']:.4f} | "
            f"MacroF1={row['macro_f1']:.4f} | "
            f"Crops/image="
            f"{row['mean_crops_per_image']:.2f}"
        )

    print("\n--- V3A BASELINE ---")
    print_result(baseline)

    print("\n--- TOP 5 BY mAP50-95 ---")

    for row in ranked_map[:5]:
        print_result(row)

    print("\n--- TOP 5 BY MICRO F1 ---")

    for row in ranked_f1[:5]:
        print_result(row)

    print("\n--- EFFICIENT SHORTLIST ---")

    if efficient:

        for row in efficient[:5]:
            print_result(row)

    else:

        print(
            "No configuration met the "
            "provisional efficiency constraints."
        )

    print("\n--- PARETO FRONTIER ---")

    for row in frontier:
        print_result(row)

    verify_checkpoints()

    assert sha256_file(cache_path) == cache_hash

    elapsed = time.perf_counter() - started

    summary = {
        "pilot": args.pilot,
        "images": len(records),
        "configurations": len(rows),
        "two_stage_configurations": len(two_stage),
        "fixed_confidence": CONFIDENCE,
        "fixed_iou": IOU_THRESHOLD,
        "cache_sha256": cache_hash,
        "checkpoint_hashes": EXPECTED_HASHES,
        "baseline": baseline,
        "best_by_map": ranked_map[0],
        "best_by_f1": ranked_f1[0],
        "best_efficient": (
            efficient[0]
            if efficient else None
        ),
        "pareto_configurations": len(frontier),
        "elapsed_seconds": elapsed,
        "neural_network_inference": False,
        "retraining": False,
        "manual_annotation": False,
        "historical_test_loaded": False,
        "external_lini_loaded": False,
        "rov_footage_loaded": False,
        "actual_latency_benchmarked": False,
        "independent_test": False,
        "final_model_selected": False,
        "completed": True
    }

    with (
        output_dir / "optimization_summary.json"
    ).open("w") as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 72)
    print("FUSION OPTIMIZATION COMPLETED")
    print("=" * 72)

    print("Configurations evaluated:", len(rows))
    print("Pareto candidates:", len(frontier))
    print("Efficient candidates:", len(efficient))
    print("Elapsed seconds:", round(elapsed, 2))
    print("Cache integrity: PASS")
    print("Checkpoint integrity: PASS")
    print("Neural network inference: NO")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")
    print("Actual latency benchmarked: NO")
    print("Final model selected: NO")
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    main()
