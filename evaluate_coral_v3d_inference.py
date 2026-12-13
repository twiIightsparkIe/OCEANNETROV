import argparse
import csv
import json
import time
import statistics
from pathlib import Path

import cv2
import numpy as np

from coral_v3d_enhancement import (
    METHODS,
    enhance,
)

from benchmark_coral_v3_latency import (
    CoralV3Pipeline,
    infer,
    match_predictions,
    calculate_metrics,
    reconstruct_cached,
    resolve_images,
    sha256_file,
    write_csv,
)

ROOT = Path(__file__).resolve().parent

CACHE = (
    ROOT / "runs"
    / "coral_v3_development_cache"
    / "predictions.jsonl"
)

CACHE_RECEIPT = (
    CACHE.parent / "cache_receipt.json"
)

VISUAL_MANIFEST = (
    ROOT / "runs"
    / "coral_v3d_visual_comparison"
    / "sample_manifest.csv"
)

CLASS_NAMES = [
    "branching",
    "encrusting",
    "foliose",
    "massive",
    "mushroom",
    "submassive",
    "tabulate",
]

CONFIGS = [
    (
        "V3A_baseline",
        "V3A",
        0.001,
        "F0",
        0.40,
    ),
    (
        "V3B_T0.250_F1",
        "V3B",
        0.250,
        "F1",
        0.25,
    ),
    (
        "V3B_T0.250_F4",
        "V3B",
        0.250,
        "F4",
        0.55,
    ),
]


def load_records(pilot):
    with open(CACHE) as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    assert len(records) == 54

    assert sum(
        len(r["ground_truth"])
        for r in records
    ) == 779

    if not pilot:
        return records

    with open(VISUAL_MANIFEST, newline="") as f:
        selected = [
            Path(r["image"]).name
            for r in csv.DictReader(f)
        ]

    record_map = {
        Path(r["image"]).name: r
        for r in records
    }

    assert len(selected) == 6
    assert len(set(selected)) == 6

    return [
        record_map[name]
        for name in selected
    ]


def evaluate_per_class(
    predictions,
    ground_truth,
):
    rows = []

    for class_id, class_name in enumerate(
        CLASS_NAMES
    ):
        pred = [
            p for p in predictions
            if p["class_id"] == class_id
        ]

        gt = [
            g for g in ground_truth
            if g["class_id"] == class_id
        ]

        tp, fp, fn = match_predictions(
            pred, gt
        )

        rows.append({
            "class_id": class_id,
            "class_name": class_name,
            "support": len(gt),
            "TP": tp,
            "FP": fp,
            "FN": fn,
        })

    return rows


def draw_predictions(image, predictions):
    preview = image.copy()

    colors = [
        (40, 220, 40),
        (220, 180, 40),
        (40, 160, 240),
        (200, 80, 200),
        (240, 120, 40),
        (80, 220, 220),
        (220, 80, 80),
    ]

    for pred in predictions:
        x1, y1, x2, y2 = [
            int(round(v))
            for v in pred["box"]
        ]

        class_id = int(pred["class_id"])

        color = colors[class_id]

        label = (
            f"{CLASS_NAMES[class_id]} "
            f"{pred['confidence']:.2f}"
        )

        thickness = max(
            2,
            int(max(image.shape[:2]) / 700),
        )

        cv2.rectangle(
            preview,
            (x1, y1),
            (x2, y2),
            color,
            thickness,
        )

        cv2.putText(
            preview,
            label,
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.6, thickness * 0.25),
            color,
            thickness,
            cv2.LINE_AA,
        )

    return preview


def save_preview(path, image):
    h, w = image.shape[:2]

    scale = min(
        1400 / max(h, w),
        1.0,
    )

    if scale < 1:
        image = cv2.resize(
            image,
            (
                max(1, int(w * scale)),
                max(1, int(h * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )

    success = cv2.imwrite(
        str(path),
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )

    assert success, path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    output = ROOT / "runs" / (
        "coral_v3d_inference_pilot"
        if args.pilot
        else "coral_v3d_inference_full"
    )

    if output.exists():
        raise FileExistsError(output)

    cache_hash = sha256_file(CACHE)

    with open(CACHE_RECEIPT) as f:
        receipt = json.load(f)

    assert receipt["completed"]
    assert receipt["cache_sha256"] == cache_hash
    assert not receipt["historical_test_loaded"]
    assert not receipt["external_lini_loaded"]
    assert not receipt["rov_footage_loaded"]

    records = load_records(args.pilot)

    image_map = resolve_images()

    source_hashes = {}

    for record in records:
        name = Path(record["image"]).name

        path = image_map[name]

        expected = record["image_sha256"]

        assert sha256_file(path) == expected

        source_hashes[path] = expected

    total_gt = sum(
        len(r["ground_truth"])
        for r in records
    )

    print("=" * 72)
    print("OCEAN-NET — V3D INFERENCE EVALUATION")
    print("=" * 72)

    print("Pilot:", args.pilot)
    print("Images:", len(records))
    print("Ground truth objects:", total_gt)
    print("Enhancement methods:", len(METHODS))
    print("Model configurations:", len(CONFIGS))

    print(
        "Measured inference runs:",
        len(records) * len(METHODS) * len(CONFIGS),
    )

    print("Source integrity: PASS")
    print("Cache integrity: PASS")
    print("Neural network inference: YES")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")

    pipeline = CoralV3Pipeline()

    output.mkdir(parents=True)

    visual_dir = output / "predictions"
    visual_dir.mkdir()

    # Warmup is excluded from measurements.

    warmup_name = Path(
        records[0]["image"]
    ).name

    warmup_image = cv2.imread(
        str(image_map[warmup_name])
    )

    assert warmup_image is not None

    print("\n--- WARMUP ---")

    for method in METHODS:
        warmup_enhanced = enhance(
            warmup_image, method
        )

        for config in CONFIGS:
            infer(
                pipeline,
                warmup_enhanced,
                config,
            )

        print(method, ": PASS")

        del warmup_enhanced

    del warmup_image

    rows = []
    class_rows = []
    consistency = []

    start_all = time.perf_counter()

    for index, record in enumerate(
        records, start=1
    ):
        name = Path(record["image"]).name

        image = cv2.imread(
            str(image_map[name])
        )

        assert image is not None

        original = image.copy()

        gt = record["ground_truth"]

        print(
            f"\n[{index}/{len(records)}] {name}"
        )

        print("Ground truth:", len(gt))

        # Rotate method order across images
        # to reduce systematic ordering bias.

        offset = (index - 1) % len(METHODS)

        ordered_methods = (
            METHODS[offset:]
            + METHODS[:offset]
        )

        for method in ordered_methods:
            t0 = time.perf_counter()

            enhanced = enhance(
                image, method
            )

            enhancement_ms = (
                time.perf_counter() - t0
            ) * 1000

            assert enhanced.shape == image.shape
            assert enhanced.dtype == image.dtype

            assert np.array_equal(
                image, original
            )

            if method == "E0_original":
                assert np.array_equal(
                    enhanced, original
                )

            config_offset = (
                index - 1 + METHODS.index(method)
            ) % len(CONFIGS)

            ordered_configs = (
                CONFIGS[config_offset:]
                + CONFIGS[:config_offset]
            )

            for config in ordered_configs:
                predictions, timings = infer(
                    pipeline,
                    enhanced,
                    config,
                )

                tp, fp, fn = match_predictions(
                    predictions,
                    gt,
                )

                precision, recall, f1 = (
                    calculate_metrics(
                        tp, fp, fn
                    )
                )

                total_ms = (
                    enhancement_ms
                    + timings["total_ms"]
                )

                row = {
                    "image": name,
                    "method": method,
                    "configuration": config[0],
                    "ground_truth": len(gt),
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "enhancement_ms": enhancement_ms,
                    "combined_latency_ms": total_ms,
                    **timings,
                }

                rows.append(row)

                per_class = evaluate_per_class(
                    predictions, gt
                )

                assert sum(
                    r["TP"] for r in per_class
                ) == tp

                assert sum(
                    r["FP"] for r in per_class
                ) == fp

                assert sum(
                    r["FN"] for r in per_class
                ) == fn

                for class_row in per_class:
                    class_rows.append({
                        "image": name,
                        "method": method,
                        "configuration": config[0],
                        **class_row,
                    })

                cache_match = None

                if method == "E0_original":
                    cached = reconstruct_cached(
                        record,
                        config,
                    )

                    cached_metrics = (
                        match_predictions(
                            cached, gt
                        )
                    )

                    cache_match = (
                        (tp, fp, fn)
                        == cached_metrics
                        and len(predictions)
                        == len(cached)
                    )

                    consistency.append({
                        "image": name,
                        "configuration": config[0],
                        "actual_TP": tp,
                        "actual_FP": fp,
                        "actual_FN": fn,
                        "cached_TP": cached_metrics[0],
                        "cached_FP": cached_metrics[1],
                        "cached_FN": cached_metrics[2],
                        "aggregate_cache_match": cache_match,
                    })

                if args.pilot:
                    preview = draw_predictions(
                        enhanced,
                        predictions,
                    )

                    save_preview(
                        visual_dir / (
                            f"{index:02d}_"
                            f"{method}_"
                            f"{config[0]}.jpg"
                        ),
                        preview,
                    )

                    del preview

                print(
                    f"  {method:17s} "
                    f"{config[0]:20s} "
                    f"TP={tp:3d} "
                    f"FP={fp:3d} "
                    f"FN={fn:3d} "
                    f"F1={f1:.4f} "
                    f"Enh={enhancement_ms:.2f}ms "
                    f"Total={total_ms:.2f}ms "
                    f"CacheMatch={cache_match}"
                )

            del enhanced

        del image
        del original

    summary = []
    class_summary = []

    for config in CONFIGS:
        for method in METHODS:
            selected = [
                r for r in rows
                if r["configuration"] == config[0]
                and r["method"] == method
            ]

            assert len(selected) == len(records)

            tp = sum(r["TP"] for r in selected)
            fp = sum(r["FP"] for r in selected)
            fn = sum(r["FN"] for r in selected)

            assert tp + fn == total_gt

            precision, recall, f1 = (
                calculate_metrics(tp, fp, fn)
            )

            supported_f1 = []
            supported_recall = []

            for class_id, class_name in enumerate(
                CLASS_NAMES
            ):
                selected_class = [
                    r for r in class_rows
                    if r["configuration"] == config[0]
                    and r["method"] == method
                    and r["class_id"] == class_id
                ]

                ctp = sum(
                    r["TP"] for r in selected_class
                )

                cfp = sum(
                    r["FP"] for r in selected_class
                )

                cfn = sum(
                    r["FN"] for r in selected_class
                )

                cp, cr, cf1 = calculate_metrics(
                    ctp, cfp, cfn
                )

                support = ctp + cfn

                if support > 0:
                    supported_f1.append(cf1)
                    supported_recall.append(cr)

                class_summary.append({
                    "configuration": config[0],
                    "method": method,
                    "class_name": class_name,
                    "support": support,
                    "TP": ctp,
                    "FP": cfp,
                    "FN": cfn,
                    "precision": cp,
                    "recall": cr,
                    "f1": cf1,
                })

            times = [
                r["combined_latency_ms"]
                for r in selected
            ]

            mean_ms = statistics.mean(times)

            summary.append({
                "configuration": config[0],
                "method": method,
                "images": len(selected),
                "ground_truth": total_gt,
                "candidate_threshold": config[2],
                "fusion": config[3],
                "operating_threshold": config[4],
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "micro_precision": precision,
                "micro_recall": recall,
                "micro_f1": f1,
                "macro_f1": statistics.mean(
                    supported_f1
                ) if supported_f1 else 0.0,
                "macro_recall": statistics.mean(
                    supported_recall
                ) if supported_recall else 0.0,
                "mean_enhancement_ms": statistics.mean(
                    r["enhancement_ms"]
                    for r in selected
                ),
                "mean_inference_ms": statistics.mean(
                    r["total_ms"]
                    for r in selected
                ),
                "mean_combined_ms": mean_ms,
                "median_combined_ms": statistics.median(
                    times
                ),
                "p95_combined_ms": float(
                    np.percentile(times, 95)
                ),
                "effective_fps": 1000 / mean_ms,
                "mean_classifier_crops": statistics.mean(
                    r["classifier_crops"]
                    for r in selected
                ),
            })

    baselines = {
        r["configuration"]: r
        for r in summary
        if r["method"] == "E0_original"
    }

    for row in summary:
        baseline = baselines[
            row["configuration"]
        ]

        row["micro_f1_change_pp"] = (
            row["micro_f1"]
            - baseline["micro_f1"]
        ) * 100

        row["macro_f1_change_pp"] = (
            row["macro_f1"]
            - baseline["macro_f1"]
        ) * 100

        row["latency_change_percent"] = (
            row["mean_combined_ms"]
            / baseline["mean_combined_ms"]
            - 1
        ) * 100

    expected_runs = (
        len(records)
        * len(METHODS)
        * len(CONFIGS)
    )

    assert len(rows) == expected_runs

    assert len(consistency) == (
        len(records) * len(CONFIGS)
    )

    cache_consistency_pass = all(
        r["aggregate_cache_match"]
        for r in consistency
    )

    assert sha256_file(CACHE) == cache_hash

    for path, expected in source_hashes.items():
        assert sha256_file(path) == expected

    pipeline.verify_integrity()

    write_csv(
        output / "per_image_results.csv",
        rows,
    )

    write_csv(
        output / "per_image_class_results.csv",
        class_rows,
    )

    write_csv(
        output / "configuration_summary.csv",
        summary,
    )

    write_csv(
        output / "per_class_summary.csv",
        class_summary,
    )

    write_csv(
        output / "original_cache_consistency.csv",
        consistency,
    )

    elapsed = time.perf_counter() - start_all

    result_receipt = {
        "experiment": "V3D enhancement inference",
        "pilot": args.pilot,
        "device": str(pipeline.device),
        "images": len(records),
        "ground_truth_objects": total_gt,
        "methods": METHODS,
        "configurations": [
            list(c) for c in CONFIGS
        ],
        "measured_inference_runs": len(rows),
        "elapsed_seconds": elapsed,
        "cache_sha256": cache_hash,
        "source_integrity": True,
        "checkpoint_integrity": True,
        "original_cache_consistency": (
            cache_consistency_pass
        ),
        "matching_iou": 0.50,
        "operating_thresholds_fixed": True,
        "enhancement_resolution": "original",
        "warmup_included_in_latency": False,
        "image_decoding_included": False,
        "visualization_included": False,
        "independent_test": False,
        "mAP_evaluated": False,
        "neural_network_inference": True,
        "retraining": False,
        "manual_annotation": False,
        "historical_test_loaded": False,
        "external_lini_loaded": False,
        "rov_footage_loaded": False,
        "enhancement_method_selected": False,
        "final_model_selected": False,
        "summary": summary,
        "completed": True,
    }

    with open(
        output / "evaluation_receipt.json",
        "w",
    ) as f:
        json.dump(
            result_receipt,
            f,
            indent=2,
        )

    print("\n--- ENHANCEMENT INFERENCE SUMMARY ---")

    for row in summary:
        print(
            f"{row['configuration']:22s} "
            f"{row['method']:17s} "
            f"P={row['micro_precision']:.4f} "
            f"R={row['micro_recall']:.4f} "
            f"F1={row['micro_f1']:.4f} "
            f"MacroF1={row['macro_f1']:.4f} "
            f"DeltaF1="
            f"{row['micro_f1_change_pp']:+.2f}pp "
            f"Latency="
            f"{row['mean_combined_ms']:.2f}ms "
            f"FPS={row['effective_fps']:.2f}"
        )

    print("\n" + "=" * 72)
    print("V3D INFERENCE EVALUATION COMPLETED")
    print("=" * 72)

    print("Images:", len(records))
    print("Ground truth objects:", total_gt)
    print("Measured inference runs:", len(rows))
    print("Expected inference runs:", expected_runs)
    print(f"Elapsed seconds: {elapsed:.2f}")

    print("Source integrity: PASS")
    print("Checkpoint integrity: PASS")
    print("Cache integrity: PASS")

    print(
        "Original cache consistency:",
        "PASS"
        if cache_consistency_pass
        else "REVIEW",
    )

    print("Neural network inference: YES")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")
    print("Enhancement method selected: NO")
    print("Final model selected: NO")
    print("Results:", output)


if __name__ == "__main__":
    main()
