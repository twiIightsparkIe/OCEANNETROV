from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import time
import inspect
import contextlib
import io

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import benchmark_coral_v3_latency as bench

from coral_v3_pipeline import (
    CoralV3Pipeline,
    CLASS_NAMES,
)

ROOT = Path("dataset/external_coral_lini_detection_v1")
IMAGE_DIR = ROOT / "test/images"
LABEL_DIR = ROOT / "test/labels"

CLASSES = list(CLASS_NAMES)

CONFIGS = [
    {
        "configuration": "V3A_original",
        "variant": "V3A",
        "candidate_threshold": 0.001,
        "fusion": "F0",
        "operating_threshold": 0.25,
        "development_f1": 0.4882198953,
    },
    {
        "configuration": "V3A_optimized",
        "variant": "V3A",
        "candidate_threshold": 0.001,
        "fusion": "F0",
        "operating_threshold": 0.40,
        "development_f1": 0.498107,
    },
    {
        "configuration": "V3B_T0.250_F1",
        "variant": "V3B",
        "candidate_threshold": 0.250,
        "fusion": "F1",
        "operating_threshold": 0.25,
        "development_f1": 0.521498,
    },
    {
        "configuration": "V3B_T0.250_F4",
        "variant": "V3B",
        "candidate_threshold": 0.250,
        "fusion": "F4",
        "operating_threshold": 0.55,
        "development_f1": 0.521860,
    },
]


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def snapshot():
    paths = sorted(
        list(IMAGE_DIR.iterdir())
        + list(LABEL_DIR.glob("*.txt"))
    )

    return {
        str(p): sha256(p)
        for p in paths
        if p.is_file()
    }


def ratio(a, b):
    return float(a / b) if b else 0.0


def metrics(tp, fp, fn):
    p = ratio(tp, tp + fp)
    r = ratio(tp, tp + fn)

    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "precision": p,
        "recall": r,
        "f1": ratio(2 * p * r, p + r),
    }


def load_records():
    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in (
            ".jpg", ".jpeg", ".png", ".webp"
        )
    )

    labels = sorted(LABEL_DIR.glob("*.txt"))

    assert len(images) == 226
    assert len(labels) == 226

    assert {p.stem for p in images} == {
        p.stem for p in labels
    }

    records = []

    for image_id, path in enumerate(images, 1):
        image = cv2.imread(str(path))

        assert image is not None, path

        h, w = image.shape[:2]

        label = LABEL_DIR / f"{path.stem}.txt"

        ground_truth = []

        for line in label.read_text().splitlines():
            if not line.strip():
                continue

            values = line.split()

            assert len(values) == 5, line

            cls = int(values[0])
            cx, cy, bw, bh = map(float, values[1:])

            assert 0 <= cls < len(CLASSES)

            box = [
                max(0.0, (cx - bw / 2) * w),
                max(0.0, (cy - bh / 2) * h),
                min(float(w), (cx + bw / 2) * w),
                min(float(h), (cy + bh / 2) * h),
            ]

            assert box[2] > box[0]
            assert box[3] > box[1]

            ground_truth.append({
                "box": box,
                "class_id": cls,
                "class_name": CLASSES[cls],
            })

        records.append({
            "image_id": image_id,
            "image": path.name,
            "path": path,
            "width": w,
            "height": h,
            "ground_truth": ground_truth,
        })

    assert sum(
        len(r["ground_truth"])
        for r in records
    ) == 251

    return records


def xywh(box):
    x1, y1, x2, y2 = map(float, box)

    return [x1, y1, x2 - x1, y2 - y1]


def valid_prediction(pred, width, height):
    box = np.asarray(pred["box"], dtype=float)
    score = float(pred["confidence"])
    cls = int(pred["class_id"])

    return (
        box.shape == (4,)
        and np.isfinite(box).all()
        and np.isfinite(score)
        and 0 <= score <= 1
        and 0 <= cls < len(CLASSES)
        and 0 <= box[0] < box[2] <= width + 1e-3
        and 0 <= box[1] < box[3] <= height + 1e-3
    )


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
        (a[2] - a[0])
        * (a[3] - a[1])
    )

    area_b = (
        (b[2] - b[0])
        * (b[3] - b[1])
    )

    return ratio(
        intersection,
        area_a + area_b - intersection,
    )


def match(predictions, ground_truth, threshold):
    counts = np.zeros(
        (len(CLASSES), 3),
        dtype=np.int64,
    )

    used = set()

    accepted = sorted(
        [
            p for p in predictions
            if p["confidence"] >= threshold
        ],
        key=lambda p: p["confidence"],
        reverse=True,
    )

    for pred in accepted:
        cls = int(pred["class_id"])

        best_index = None
        best_iou = 0.5

        for j, gt in enumerate(ground_truth):
            if j in used:
                continue

            if gt["class_id"] != cls:
                continue

            overlap = iou(
                pred["box"],
                gt["box"],
            )

            if overlap >= best_iou:
                best_iou = overlap
                best_index = j

        if best_index is None:
            counts[cls, 1] += 1

        else:
            counts[cls, 0] += 1
            used.add(best_index)

    for j, gt in enumerate(ground_truth):
        if j not in used:
            counts[gt["class_id"], 2] += 1

    assert (
        counts[:, 0].sum()
        + counts[:, 2].sum()
        == len(ground_truth)
    )

    return counts


def build_coco(records):
    dataset = {
        "info": {
            "description": "OCEAN-NET LINI benchmark"
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": i + 1, "name": name}
            for i, name in enumerate(CLASSES)
        ],
    }

    annotation_id = 1

    for record in records:
        dataset["images"].append({
            "id": record["image_id"],
            "file_name": record["image"],
            "width": record["width"],
            "height": record["height"],
        })

        for gt in record["ground_truth"]:
            box = xywh(gt["box"])

            dataset["annotations"].append({
                "id": annotation_id,
                "image_id": record["image_id"],
                "category_id": gt["class_id"] + 1,
                "bbox": box,
                "area": box[2] * box[3],
                "iscrowd": 0,
            })

            annotation_id += 1

    coco = COCO()
    coco.dataset = dataset

    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()

    return coco


def evaluate_ap(coco, predictions):
    if not predictions:
        return {
            "mAP50": 0.0,
            "mAP75": 0.0,
            "mAP50_95": 0.0,
            "per_class_ap50": [
                0.0 for _ in CLASSES
            ],
        }

    with contextlib.redirect_stdout(io.StringIO()):
        detected = coco.loadRes(predictions)

        evaluator = COCOeval(
            coco,
            detected,
            "bbox",
        )

        evaluator.params.maxDets = [1, 10, 100]

        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    precision = evaluator.eval["precision"]

    class_ap = []

    for cls in range(len(CLASSES)):
        values = precision[0, :, cls, 0, 2]
        values = values[values >= 0]

        class_ap.append(
            float(values.mean())
            if len(values) else None
        )

    return {
        "mAP50": float(evaluator.stats[1]),
        "mAP75": float(evaluator.stats[2]),
        "mAP50_95": float(evaluator.stats[0]),
        "per_class_ap50": class_ap,
    }


def run_inference(pipeline, image, config):
    # Convert dictionary into the exact five-element
    # tuple expected by benchmark_coral_v3_latency.

    cfg = (
        config["configuration"],
        config["variant"],
        float(config["candidate_threshold"]),
        config["fusion"],
        float(config["operating_threshold"]),
    )

    assert len(cfg) == 5

    bench.sync(pipeline)

    start = time.perf_counter()

    result = bench.infer(
        pipeline,
        image,
        cfg,
    )

    bench.sync(pipeline)

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    if isinstance(result, dict):
        predictions = result.get("predictions")

    elif isinstance(result, tuple):
        predictions = result[0]

    elif isinstance(result, list):
        predictions = result

    else:
        raise TypeError(
            f"Unexpected inference result: {type(result)}"
        )

    if not isinstance(predictions, list):
        raise TypeError(
            "Unexpected prediction format: "
            f"{type(predictions)}"
        )

    for pred in predictions:
        assert isinstance(pred, dict)

        for key in (
            "box",
            "class_id",
            "confidence",
        ):
            assert key in pred, key

    return predictions, elapsed


def run_ranking_inference(pipeline, image, config):
    """
    Return post-NMS predictions before the final
    operating confidence threshold.

    Candidate filtering and fusion remain unchanged.
    This extra inference is excluded from deployment
    latency measurements.
    """

    ranking_config = dict(config)

    ranking_config["operating_threshold"] = 0.0

    predictions, _ = run_inference(
        pipeline,
        image,
        ranking_config,
    )

    return predictions



def save_preview(image, predictions, config, path):
    display = image.copy()

    threshold = config["operating_threshold"]

    for pred in predictions:
        score = float(pred["confidence"])

        if score < threshold:
            continue

        x1, y1, x2, y2 = map(
            int, pred["box"]
        )

        cls = int(pred["class_id"])

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            (0, 220, 120),
            2,
        )

        cv2.putText(
            display,
            f"{CLASSES[cls]} {score:.2f}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 220, 120),
            1,
            cv2.LINE_AA,
        )

    assert cv2.imwrite(str(path), display)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    start = time.perf_counter()

    print("=" * 72)
    print("OCEAN-NET — EXTERNAL CORAL V3 EVALUATION")
    print("=" * 72)

    print("Pilot:", args.pilot)

    print("\n--- SOURCE INTEGRITY ---")

    source_before = snapshot()

    records = load_records()

    if args.pilot:
        # Select samples across the seven classes.
        selected = {}

        for record in records:
            for gt in record["ground_truth"]:
                cls = gt["class_id"]

                if cls not in selected:
                    selected[cls] = record

        assert len(selected) == len(CLASSES)

        records = sorted(
            {
                r["image_id"]: r
                for r in selected.values()
            }.values(),
            key=lambda r: r["image_id"],
        )

    total_gt = sum(
        len(r["ground_truth"])
        for r in records
    )

    print("Images:", len(records))
    print("Ground truth:", total_gt)
    print("Configurations:", len(CONFIGS))

    print(
        "Expected inference runs:",
        len(records) * len(CONFIGS),
    )

    print("Threshold tuning: NO")
    print("Retraining: NO")
    print("Manual annotation: NO")

    suffix = "_pilot" if args.pilot else ""

    output = Path(
        f"runs/external_coral_v3_evaluation{suffix}"
    )

    if output.exists():
        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        output = output.with_name(
            f"{output.name}_{stamp}"
        )

    output.mkdir(parents=True)

    preview_dir = output / "visual_comparison"
    preview_dir.mkdir()

    (output / "evaluation_protocol.json").write_text(
        json.dumps({
            "configurations": CONFIGS,
            "matching_iou": 0.5,
            "ap_protocol": (
                "Post-NMS predictions before final "
                "operating confidence cutoff"
            ),
            "ap_ranking_operating_threshold": 0.0,
            "candidate_filtering_retained_for_ap": True,
            "ranking_inference_included_in_latency": False,
            "operating_point_consistency_checked": True,
            "max_detections": 100,
            "enhancement": "E0_original",
            "threshold_tuning": False,
            "independent_blind_test": False,
            "external_dataset_previously_inspected": True,
        }, indent=2)
    )

    coco = build_coco(records)

    print("\n--- LOADING MODELS ---")

    pipeline = CoralV3Pipeline()

    print(
        "Inference function:",
        inspect.signature(bench.infer),
    )

    print("\n--- WARMUP ---")

    dummy = np.zeros(
        (640, 640, 3),
        dtype=np.uint8,
    )

    for config in CONFIGS:
        run_inference(
            pipeline,
            dummy,
            config,
        )

        print(
            "Warmup:",
            config["configuration"],
        )

    states = {}

    for config in CONFIGS:
        states[config["configuration"]] = {
            "counts": np.zeros(
                (len(CLASSES), 3),
                dtype=np.int64,
            ),
            "coco_predictions": [],
            "latencies": [],
        }

    per_image = []
    all_predictions = []

    for index, record in enumerate(records):
        image = cv2.imread(
            str(record["path"])
        )

        assert image is not None

        print(
            f"\n[{index + 1}/{len(records)}] "
            f"{record['image']}"
        )

        # Rotate execution order to reduce order bias.
        offset = index % len(CONFIGS)

        ordered = (
            CONFIGS[offset:]
            + CONFIGS[:offset]
        )

        for config in ordered:
            name = config["configuration"]

            predictions, elapsed = run_inference(
                pipeline,
                image,
                config,
            )

            predictions = [
                p for p in predictions
                if valid_prediction(
                    p,
                    record["width"],
                    record["height"],
                )
            ]

            assert len(predictions) <= 100

            ranking_predictions = run_ranking_inference(
                pipeline,
                image,
                config,
            )

            ranking_predictions = [
                p for p in ranking_predictions
                if valid_prediction(
                    p,
                    record["width"],
                    record["height"],
                )
            ]

            assert len(ranking_predictions) <= 100

            # Confirm that the ranking predictions
            # reproduce the operating-point results.

            ranking_counts = match(
                ranking_predictions,
                record["ground_truth"],
                config["operating_threshold"],
            )

            counts = match(
                predictions,
                record["ground_truth"],
                config["operating_threshold"],
            )

            assert np.array_equal(
                counts,
                ranking_counts,
            ), (
                "Operating-point consistency failure: "
                f"{name} / {record['image']}"
            )

            state = states[name]

            state["counts"] += counts
            state["latencies"].append(elapsed)

            result = metrics(
                *counts.sum(axis=0)
            )

            per_image.append({
                "configuration": name,
                "image": record["image"],
                "ground_truth": len(
                    record["ground_truth"]
                ),
                "latency_ms": elapsed,
                **result,
            })

            for pred in ranking_predictions:
                cls = int(pred["class_id"])
                box = list(map(float, pred["box"]))
                score = float(pred["confidence"])

                state["coco_predictions"].append({
                    "image_id": record["image_id"],
                    "category_id": cls + 1,
                    "bbox": xywh(box),
                    "score": score,
                })

                all_predictions.append({
                    "configuration": name,
                    "image": record["image"],
                    "class_id": cls,
                    "class_name": CLASSES[cls],
                    "confidence": score,
                    "x1": box[0],
                    "y1": box[1],
                    "x2": box[2],
                    "y2": box[3],
                    "accepted": (
                        score >=
                        config["operating_threshold"]
                    ),
                })

            if index < 12:
                save_preview(
                    image,
                    predictions,
                    config,
                    preview_dir / (
                        f"{index + 1:03d}_{name}.jpg"
                    ),
                )

            print(
                f"  {name:22s} "
                f"TP={result['TP']} "
                f"FP={result['FP']} "
                f"FN={result['FN']} "
                f"ms={elapsed:.2f}"
            )

    summary = []
    class_rows = []

    for config in CONFIGS:
        name = config["configuration"]
        state = states[name]

        counts = state["counts"]

        overall = metrics(
            *counts.sum(axis=0)
        )

        assert (
            overall["TP"] + overall["FN"]
            == total_gt
        )

        ap = evaluate_ap(
            coco,
            state["coco_predictions"],
        )

        class_f1 = []

        for cls, class_name in enumerate(CLASSES):
            result = metrics(*counts[cls])

            support = (
                result["TP"] + result["FN"]
            )

            if support > 0:
                class_f1.append(result["f1"])

            class_rows.append({
                "configuration": name,
                "class_name": class_name,
                "support": support,
                **result,
                "AP50": ap["per_class_ap50"][cls],
            })

        latencies = np.asarray(
            state["latencies"],
            dtype=float,
        )

        mean_latency = float(latencies.mean())

        summary.append({
            "configuration": name,
            "variant": config["variant"],
            "candidate_threshold": (
                config["candidate_threshold"]
            ),
            "fusion": config["fusion"],
            "operating_threshold": (
                config["operating_threshold"]
            ),
            "images": len(records),
            "ground_truth": total_gt,
            "TP": overall["TP"],
            "FP": overall["FP"],
            "FN": overall["FN"],
            "micro_precision": overall["precision"],
            "micro_recall": overall["recall"],
            "micro_f1": overall["f1"],
            "macro_f1": float(np.mean(class_f1)),
            "mAP50": ap["mAP50"],
            "mAP75": ap["mAP75"],
            "mAP50_95": ap["mAP50_95"],
            "mean_latency_ms": mean_latency,
            "median_latency_ms": float(
                np.median(latencies)
            ),
            "p95_latency_ms": float(
                np.percentile(latencies, 95)
            ),
            "estimated_inference_fps": ratio(
                1000, mean_latency
            ),
            "development_f1": (
                config["development_f1"]
            ),
            "generalization_gap_pp": (
                config["development_f1"]
                - overall["f1"]
            ) * 100 if not args.pilot else None,
        })

    df = pd.DataFrame(summary)

    df.to_csv(
        output / "configuration_summary.csv",
        index=False,
    )

    pd.DataFrame(class_rows).to_csv(
        output / "per_class_metrics.csv",
        index=False,
    )

    pd.DataFrame(per_image).to_csv(
        output / "per_image_metrics.csv",
        index=False,
    )

    pd.DataFrame(all_predictions).to_csv(
        output / "all_predictions.csv",
        index=False,
    )

    (output / "ground_truth_coco.json").write_text(
        json.dumps(coco.dataset, indent=2)
    )

    for name, state in states.items():
        (output / f"{name}_coco.json").write_text(
            json.dumps(
                state["coco_predictions"],
                indent=2,
            )
        )

    # Detection performance comparison.

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(df))
    width = 0.2

    columns = [
        "micro_f1",
        "macro_f1",
        "mAP50",
        "mAP50_95",
    ]

    for i, column in enumerate(columns):
        bars = ax.bar(
            x + (i - 1.5) * width,
            df[column] * 100,
            width,
            label=column,
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            fontsize=8,
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        df["configuration"],
        rotation=15,
        ha="right",
    )

    ax.set_ylabel("Score (%)")
    ax.set_title("External coral detection performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output / "external_performance.png",
        dpi=220,
    )

    plt.close(fig)

    # Development versus external comparison.
    # Only generated for the complete external dataset.

    if not args.pilot:
        fig, ax = plt.subplots(figsize=(11, 6))

        ax.bar(
            x - 0.18,
            df["development_f1"] * 100,
            0.36,
            label="Development",
        )

        ax.bar(
            x + 0.18,
            df["micro_f1"] * 100,
            0.36,
            label="External LINI",
        )

        ax.set_xticks(x)

        ax.set_xticklabels(
            df["configuration"],
            rotation=15,
            ha="right",
        )

        ax.set_ylabel("Micro F1 (%)")
        ax.set_title("External generalization gap")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            output / "generalization_gap.png",
            dpi=220,
        )

        plt.close(fig)

    assert snapshot() == source_before

    pipeline.verify_integrity()

    assert len(per_image) == (
        len(records) * len(CONFIGS)
    )

    receipt = {
        "system": "OCEAN-NET",
        "experiment": "External coral V3 evaluation",
        "pilot": args.pilot,
        "images": len(records),
        "ground_truth_objects": total_gt,
        "configurations": len(CONFIGS),
        "measured_inference_runs": len(per_image),
        "additional_ap_ranking_runs": len(per_image),
        "total_measured_and_ranking_runs": (
            2 * len(per_image)
        ),
        "ap_protocol_corrected": True,
        "ap_uses_pre_operating_threshold_predictions": True,
        "candidate_filtering_retained_for_ap": True,
        "ranking_inference_included_in_latency": False,
        "operating_point_consistency": "PASS",
        "source_integrity": "PASS",
        "checkpoint_integrity": "PASS",
        "threshold_tuning": False,
        "retraining": False,
        "manual_annotation": False,
        "historical_test_loaded": False,
        "external_lini_loaded": True,
        "rov_footage_loaded": False,
        "independent_blind_test": False,
        "final_model_selected": False,
        "image_decoding_included_in_latency": False,
        "visualization_included_in_latency": False,
        "elapsed_seconds": time.perf_counter() - start,
        "summary": summary,
        "completed": True,
    }

    (output / "evaluation_receipt.json").write_text(
        json.dumps(receipt, indent=2)
    )

    print("\n--- EXTERNAL EVALUATION SUMMARY ---")

    for row in summary:
        print(
            f"{row['configuration']:22s} "
            f"P={row['micro_precision']:.4f} "
            f"R={row['micro_recall']:.4f} "
            f"F1={row['micro_f1']:.4f} "
            f"MacroF1={row['macro_f1']:.4f} "
            f"mAP50={row['mAP50']:.4f} "
            f"mAP50-95={row['mAP50_95']:.4f} "
            f"Latency={row['mean_latency_ms']:.2f}ms"
        )

    print("\n" + "=" * 72)
    print("EXTERNAL CORAL EVALUATION COMPLETED")
    print("=" * 72)

    print("Images:", len(records))
    print("Ground truth:", total_gt)
    print("Measured inference runs:", len(per_image))
    print("Additional AP ranking runs:", len(per_image))
    print("Total inference runs:", 2 * len(per_image))
    print("AP evaluation protocol: CORRECTED")
    print("Operating-point consistency: PASS")
    print("Source integrity: PASS")
    print("Checkpoint integrity: PASS")
    print("Threshold tuning: NO")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Independent blind test: NO")
    print("Final model selected: NO")

    print(
        f"Elapsed seconds: "
        f"{receipt['elapsed_seconds']:.2f}"
    )

    print("Results:", output.resolve())


if __name__ == "__main__":
    main()
