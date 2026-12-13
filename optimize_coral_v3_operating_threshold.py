from pathlib import Path
from collections import Counter
from itertools import product
from datetime import datetime
import csv
import hashlib
import json
import sys
import math
import time

import optimize_coral_v3_fusion as fusion
import optimize_coral_v3_fusion_safe as safe


ROOT = Path(__file__).resolve().parent

PILOT = "--pilot" in sys.argv

CLASSES = [
    "branching",
    "encrusting",
    "foliose",
    "massive",
    "mushroom",
    "submassive",
    "tabulate"
]

CANDIDATE_THRESHOLDS = [
    0.001, 0.010, 0.025,
    0.050, 0.100, 0.150, 0.250
]

METHODS = [
    "F0", "F1", "F2", "F3", "F4"
]

OPERATING_THRESHOLDS = [
    round(i / 20, 2)
    for i in range(1, 20)
]

IOU_THRESHOLD = 0.50

EXPECTED_FIXED_F1 = {
    "V3A": 0.4882,
    "V3B": 0.5215,
    "V3C": 0.5130
}


def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0.0, x2 - x1)
        * max(0.0, y2 - y1)
    )

    area_a = (
        (a[2] - a[0])
        * (a[3] - a[1])
    )

    area_b = (
        (b[2] - b[0])
        * (b[3] - b[1])
    )

    union = (
        area_a + area_b - intersection
    )

    return (
        intersection / union
        if union > 0
        else 0.0
    )


def ratio(a, b):

    return a / b if b else 0.0


def calculate_f1(precision, recall):

    return ratio(
        2 * precision * recall,
        precision + recall
    )


def write_csv(path, rows):

    assert rows, f"No rows for {path}"

    with path.open(
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# GREEDY CLASS-AWARE ONE-TO-ONE MATCHING
# ============================================================

def match_predictions(
    record,
    predictions
):

    ground_truth = record["ground_truth"]

    used = set()

    events = []

    predictions = sorted(
        predictions,
        key=lambda p: float(
            p["confidence"]
        ),
        reverse=True
    )

    for prediction in predictions:

        score = float(
            prediction["confidence"]
        )

        class_id = int(
            prediction["class_id"]
        )

        assert math.isfinite(score)
        assert 0 <= class_id < len(CLASSES)

        issue = safe.geometry_issue(
            prediction["box"],
            record["width"],
            record["height"]
        )

        assert issue is None

        best_index = None
        best_iou = -1.0

        for index, target in enumerate(
            ground_truth
        ):

            if index in used:
                continue

            if int(
                target["class_id"]
            ) != class_id:
                continue

            overlap = iou(
                prediction["box"],
                target["box"]
            )

            if overlap > best_iou:

                best_iou = overlap
                best_index = index

        matched = (
            best_index is not None
            and best_iou >= IOU_THRESHOLD
        )

        if matched:
            used.add(best_index)

        events.append({
            "score": score,
            "class_id": class_id,
            "matched": matched
        })

    return events


# ============================================================
# CONFIGURATION RECONSTRUCTION
# ============================================================

def reconstruct_configuration(
    records,
    variant,
    candidate_threshold,
    method
):

    all_events = []
    total_crops = 0

    for record in records:

        if variant == "V3A":

            predictions = record[
                "baseline_predictions"
            ]

            crops = 0

        else:

            result = fusion.reconstruct(
                record,
                variant,
                candidate_threshold,
                method
            )

            predictions, crops, _, _ = result

        total_crops += int(crops)

        all_events.extend(
            match_predictions(
                record,
                predictions
            )
        )

    return all_events, total_crops


# ============================================================
# OPERATING POINT METRICS
# ============================================================

def evaluate_operating_point(
    events,
    ground_truth_counts,
    threshold
):

    tp = Counter()
    fp = Counter()

    for event in events:

        if event["score"] < threshold:
            continue

        class_id = event["class_id"]

        if event["matched"]:
            tp[class_id] += 1
        else:
            fp[class_id] += 1

    fn = {
        c: ground_truth_counts[c] - tp[c]
        for c in range(len(CLASSES))
    }

    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())

    precision = ratio(
        total_tp,
        total_tp + total_fp
    )

    recall = ratio(
        total_tp,
        total_tp + total_fn
    )

    class_rows = []

    for c, name in enumerate(CLASSES):

        p = ratio(
            tp[c],
            tp[c] + fp[c]
        )

        r = ratio(
            tp[c],
            tp[c] + fn[c]
        )

        class_rows.append({
            "class_id": c,
            "class_name": name,
            "support": ground_truth_counts[c],
            "TP": tp[c],
            "FP": fp[c],
            "FN": fn[c],
            "precision": p,
            "recall": r,
            "f1": calculate_f1(p, r)
        })

    supported = [
        row for row in class_rows
        if row["support"] > 0
    ]

    macro_f1 = ratio(
        sum(r["f1"] for r in supported),
        len(supported)
    )

    return {
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": calculate_f1(
            precision,
            recall
        ),
        "macro_f1": macro_f1,
        "accepted_predictions": (
            total_tp + total_fp
        )
    }, class_rows


def configuration_name(
    variant,
    threshold,
    method
):

    if variant == "V3A":
        return "V3A_baseline"

    return (
        f"{variant}_"
        f"T{threshold:.3f}_{method}"
    )


def ranking_key(row):

    return (
        row["micro_f1"],
        row["macro_f1"],
        -row["total_crops"]
    )


def print_row(row):

    print(
        f"{row['configuration']} | "
        f"Operating={row['operating_threshold']:.2f} | "
        f"P={row['micro_precision']:.4f} | "
        f"R={row['micro_recall']:.4f} | "
        f"F1={row['micro_f1']:.4f} | "
        f"MacroF1={row['macro_f1']:.4f} | "
        f"Crops/image={row['crops_per_image']:.2f}"
    )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    start = time.perf_counter()

    output_dir = ROOT / "runs" / (
        "coral_v3_operating_threshold_pilot"
        if PILOT
        else "coral_v3_operating_threshold"
    )

    if output_dir.exists():

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        backup = output_dir.with_name(
            output_dir.name
            + "_backup_"
            + stamp
        )

        output_dir.rename(backup)

        print("Previous output preserved:", backup)

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    print("=" * 72)
    print("OCEAN-NET — OPERATING THRESHOLD OPTIMIZATION")
    print("=" * 72)

    print("Pilot:", PILOT)
    print("Neural network inference: NO")
    print("Retraining: NO")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")

    fusion.verify_checkpoints()

    records, receipt, cache_path = (
        safe.sanitized_load_cache(PILOT)
    )

    cache_path = Path(cache_path)

    original_hash = sha256(cache_path)

    ground_truth_counts = Counter(
        int(target["class_id"])
        for record in records
        for target in record["ground_truth"]
    )

    expected_gt = 53 if PILOT else 779

    assert (
        sum(ground_truth_counts.values())
        == expected_gt
    )

    configurations = [
        ("V3A", 0.001, "F0")
    ]

    if PILOT:

        configurations.extend(
            product(
                ["V3B", "V3C"],
                [0.001, 0.050, 0.250],
                ["F1", "F2"]
            )
        )

    else:

        configurations.extend(
            product(
                ["V3B", "V3C"],
                CANDIDATE_THRESHOLDS,
                METHODS
            )
        )

    expected_configs = (
        13 if PILOT else 71
    )

    assert (
        len(configurations)
        == expected_configs
    )

    print("Images:", len(records))
    print("Ground truth:", expected_gt)
    print("Configurations:", len(configurations))

    print(
        "Operating thresholds:",
        len(OPERATING_THRESHOLDS)
    )

    print(
        "Total combinations:",
        len(configurations)
        * len(OPERATING_THRESHOLDS)
    )

    all_rows = []
    per_class_rows = []
    best_rows = []
    reproduced = set()

    for index, config in enumerate(
        configurations,
        start=1
    ):

        variant, candidate_threshold, method = (
            config
        )

        name = configuration_name(
            variant,
            candidate_threshold,
            method
        )

        events, total_crops = (
            reconstruct_configuration(
                records,
                variant,
                candidate_threshold,
                method
            )
        )

        current_rows = []

        for operating in OPERATING_THRESHOLDS:

            metrics, class_rows = (
                evaluate_operating_point(
                    events,
                    ground_truth_counts,
                    operating
                )
            )

            metadata = {
                "configuration": name,
                "variant": variant,
                "candidate_threshold": (
                    candidate_threshold
                ),
                "fusion_method": method,
                "operating_threshold": operating,
                "total_crops": total_crops,
                "crops_per_image": (
                    total_crops / len(records)
                )
            }

            row = {
                **metadata,
                **metrics
            }

            all_rows.append(row)
            current_rows.append(row)

            for class_row in class_rows:

                per_class_rows.append({
                    **metadata,
                    **class_row
                })

            # Reproduce the previous experiment
            # at the original operating point.
            if operating == 0.25:

                reference = (
                    variant == "V3A"
                    or (
                        candidate_threshold == 0.001
                        and method == "F1"
                    )
                )

                if reference:

                    expected = receipt[
                        "fixed_threshold_metrics"
                    ][variant]

                    for metric in [
                        "TP", "FP", "FN"
                    ]:

                        assert (
                            metrics[metric]
                            == expected[metric]
                        ), (
                            f"{name}: {metric} mismatch "
                            f"{metrics[metric]} vs "
                            f"{expected[metric]}"
                        )

                    if not PILOT:

                        assert abs(
                            metrics["micro_f1"]
                            - EXPECTED_FIXED_F1[variant]
                        ) < 0.0001

                    reproduced.add(variant)

                    print(
                        f"{variant} fixed-threshold "
                        "reproduction: PASS"
                    )

        best = max(
            current_rows,
            key=ranking_key
        )

        best_rows.append(best)

        print(
            f"[{index:02d}/"
            f"{len(configurations):02d}]",
            end=" "
        )

        print_row(best)

    assert reproduced == {
        "V3A", "V3B", "V3C"
    }

    assert len(all_rows) == (
        expected_configs
        * len(OPERATING_THRESHOLDS)
    )

    ranked = sorted(
        best_rows,
        key=ranking_key,
        reverse=True
    )

    baseline = next(
        row for row in best_rows
        if row["variant"] == "V3A"
    )

    print("\n--- OPTIMIZED YOLO BASELINE ---")

    print_row(baseline)

    print("\n--- TOP 10 OPTIMIZED CONFIGURATIONS ---")

    for row in ranked[:10]:
        print_row(row)

    # Efficiency budgets are provisional.
    # Actual latency is measured separately.

    budget_rows = []

    for budget in [15, 25, 50, 100]:

        eligible = [
            row for row in best_rows
            if (
                row["variant"] != "V3A"
                and row["crops_per_image"] <= budget
            )
        ]

        if not eligible:
            continue

        winner = max(
            eligible,
            key=ranking_key
        )

        budget_rows.append({
            "crop_budget_per_image": budget,
            **winner
        })

    print("\n--- EFFICIENCY BUDGET WINNERS ---")

    for row in budget_rows:

        print(
            "Crop budget:",
            row["crop_budget_per_image"]
        )

        print_row(row)

    print("\n--- MULTIPLICATION VS GEOMETRIC MEAN ---")

    # F1 and F2 have equivalent acceptance
    # when thresholds are transformed by sqrt,
    # apart from numerical/tie effects.
    # The current sweep uses a discrete grid.

    for variant in ["V3B", "V3C"]:

        for method in ["F1", "F2"]:

            eligible = [
                row for row in best_rows
                if (
                    row["variant"] == variant
                    and row["fusion_method"] == method
                    and row["candidate_threshold"] == 0.001
                )
            ]

            for row in eligible:
                print_row(row)

    write_csv(
        output_dir / "all_operating_points.csv",
        all_rows
    )

    write_csv(
        output_dir / "per_class_operating_points.csv",
        per_class_rows
    )

    write_csv(
        output_dir / "best_per_configuration.csv",
        ranked
    )

    write_csv(
        output_dir / "efficiency_budget_winners.csv",
        budget_rows
    )

    assert sha256(cache_path) == original_hash

    fusion.verify_checkpoints()

    elapsed = time.perf_counter() - start

    summary = {
        "pilot": PILOT,
        "images": len(records),
        "ground_truth": expected_gt,
        "configurations": len(configurations),
        "operating_thresholds": (
            OPERATING_THRESHOLDS
        ),
        "combinations": len(all_rows),
        "iou_threshold": IOU_THRESHOLD,
        "matching": (
            "Greedy class-aware one-to-one"
        ),
        "selection_policy": (
            "Maximum micro F1, then macro F1, "
            "then lower crop workload"
        ),
        "optimized_baseline": baseline,
        "best_configuration": ranked[0],
        "top_10": ranked[:10],
        "efficiency_budget_winners": budget_rows,
        "geometry_audit": safe.AUDIT,
        "cache_sha256": original_hash,
        "cache_integrity": True,
        "checkpoint_integrity": True,
        "fixed_threshold_reproduction": True,
        "neural_network_inference": False,
        "retraining": False,
        "manual_annotation": False,
        "historical_test_loaded": False,
        "external_lini_loaded": False,
        "rov_footage_loaded": False,
        "actual_latency_benchmarked": False,
        "independent_test": False,
        "final_model_selected": False,
        "elapsed_seconds": elapsed,
        "completed": True
    }

    (
        output_dir / "optimization_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        )
    )

    print("\n" + "=" * 72)
    print("OPERATING THRESHOLD OPTIMIZATION COMPLETED")
    print("=" * 72)

    print("Configurations:", len(configurations))
    print("Combinations evaluated:", len(all_rows))
    print("Elapsed seconds:", round(elapsed, 2))

    print("Baseline reproduction: PASS")
    print("Cache integrity: PASS")
    print("Checkpoint integrity: PASS")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Neural network inference: NO")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")
    print("Actual latency benchmarked: NO")
    print("Final model selected: NO")

    print("Results saved to:", output_dir)


if __name__ == "__main__":
    main()
