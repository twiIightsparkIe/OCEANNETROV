from pathlib import Path
from collections import Counter
from datetime import datetime
import copy
import hashlib
import json
import math
import sys

import optimize_coral_v3_fusion as optimizer


# ============================================================
# OCEAN-NET
# GEOMETRICALLY VALIDATED FUSION OPTIMIZATION
# ============================================================

ROOT = Path(__file__).resolve().parent

PILOT = "--pilot" in sys.argv

MODE = "pilot" if PILOT else "full"

EXPECTED = {
    "pilot": {
        "images": 3,
        "ground_truth": 53,
        "raw_candidates": 851,
        "valid_crops": 832
    },
    "full": {
        "images": 54,
        "ground_truth": 779,
        "raw_candidates": 14141,
        "valid_crops": 13985
    }
}

ORIGINAL_LOAD_CACHE = optimizer.load_cache
ORIGINAL_RECONSTRUCT = optimizer.reconstruct

AUDIT = {
    "mode": MODE,
    "geometry_policy": (
        "Reject non-finite, zero-area, "
        "negative-area or out-of-image predictions"
    ),
    "ground_truth_modified": False,
    "original_cache_modified": False,
    "checkpoint_modified": False,
    "retraining": False,
    "neural_network_inference": False,
    "manual_annotation": False,
    "excluded_entries": [],
    "postprocessing_exclusions": {}
}

POSTPROCESS_COUNTS = Counter()


# ============================================================
# GEOMETRIC VALIDITY
# ============================================================

def geometry_issue(box, width, height):

    if len(box) != 4:
        return "invalid_coordinate_count"

    x1, y1, x2, y2 = map(float, box)

    if not all(
        math.isfinite(v)
        for v in [x1, y1, x2, y2]
    ):
        return "non_finite_coordinates"

    if x2 <= x1:
        return (
            "zero_width"
            if x2 == x1
            else "negative_width"
        )

    if y2 <= y1:
        return (
            "zero_height"
            if y2 == y1
            else "negative_height"
        )

    if (
        x1 < -1e-6
        or y1 < -1e-6
        or x2 > width + 1e-6
        or y2 > height + 1e-6
    ):
        return "outside_image"

    return None


def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


# ============================================================
# CACHE SANITIZATION
# ============================================================

def sanitized_load_cache(pilot):

    records, receipt, cache_path = (
        ORIGINAL_LOAD_CACHE(pilot)
    )

    original_hash = file_hash(cache_path)

    expected = EXPECTED[
        "pilot" if pilot else "full"
    ]

    assert len(records) == expected["images"]

    assert sum(
        len(r["ground_truth"])
        for r in records
    ) == expected["ground_truth"]

    assert sum(
        len(r["candidates"])
        for r in records
    ) == expected["raw_candidates"]

    # Modify only in-memory copies.
    clean_records = copy.deepcopy(records)

    counts = Counter()

    for record in clean_records:

        width = record["width"]
        height = record["height"]

        # Never silently exclude ground truth.
        for target in record["ground_truth"]:

            issue = geometry_issue(
                target["box"],
                width,
                height
            )

            assert issue is None, (
                f"Invalid ground truth: "
                f"{record['image']} | {issue}"
            )

            counts["valid_ground_truth"] += 1

        for group in [
            "baseline_predictions",
            "candidates"
        ]:

            retained = []

            for index, obj in enumerate(
                record[group]
            ):

                counts[f"{group}_before"] += 1

                issue = geometry_issue(
                    obj["box"],
                    width,
                    height
                )

                if issue is None:

                    retained.append(obj)
                    continue

                score = obj.get(
                    "confidence",
                    obj.get("yolo_confidence")
                )

                counts[f"{group}_excluded"] += 1

                AUDIT["excluded_entries"].append({
                    "image": record["image"],
                    "group": group,
                    "original_index": index,
                    "box": obj["box"],
                    "reason": issue,
                    "confidence": score,
                    "valid_crop": obj.get(
                        "valid_crop"
                    )
                })

                # Audited invalid entries must be
                # below the fixed operating point.
                assert score is not None
                assert score < optimizer.CONFIDENCE

                if group == "candidates":

                    assert not obj["valid_crop"], (
                        "Invalid geometry unexpectedly "
                        "has a classifier crop"
                    )

            record[group] = retained

            counts[f"{group}_after"] += len(
                retained
            )

    total_valid_crops = sum(
        int(candidate["valid_crop"])
        for record in clean_records
        for candidate in record["candidates"]
    )

    assert (
        total_valid_crops
        == expected["valid_crops"]
    )

    assert (
        total_valid_crops
        == receipt["valid_crops"]
    )

    if not pilot:

        assert (
            counts["baseline_predictions_excluded"]
            == 1
        )

        assert (
            counts["candidates_excluded"]
            == 24
        )

        assert (
            counts["candidates_after"]
            == 14117
        )

        assert (
            counts["baseline_predictions_after"]
            == 5357
        )

    assert file_hash(cache_path) == original_hash

    AUDIT["counts"] = dict(counts)
    AUDIT["cache_path"] = str(cache_path)
    AUDIT["cache_sha256"] = original_hash
    AUDIT["valid_classifier_crops"] = (
        total_valid_crops
    )

    print("\n--- GEOMETRIC SANITIZATION ---")

    print(
        "Ground truth retained:",
        counts["valid_ground_truth"]
    )

    print(
        "Baseline predictions before:",
        counts["baseline_predictions_before"]
    )

    print(
        "Baseline predictions after:",
        counts["baseline_predictions_after"]
    )

    print(
        "Invalid baseline entries excluded:",
        counts["baseline_predictions_excluded"]
    )

    print(
        "Raw candidates before:",
        counts["candidates_before"]
    )

    print(
        "Raw candidates after:",
        counts["candidates_after"]
    )

    print(
        "Invalid raw candidates excluded:",
        counts["candidates_excluded"]
    )

    print(
        "Valid classifier crops:",
        total_valid_crops
    )

    print("Original cache integrity: PASS")
    print("Ground truth integrity: PASS")
    print("Geometric sanitization: PASS")

    # Preserve the original receipt for
    # fixed-threshold baseline reproduction.
    return clean_records, receipt, cache_path


# ============================================================
# FINAL PREDICTION GEOMETRY GUARD
# ============================================================

def sanitized_reconstruct(
    record,
    variant,
    threshold,
    method
):

    predictions, crops, retained, fallbacks = (
        ORIGINAL_RECONSTRUCT(
            record,
            variant,
            threshold,
            method
        )
    )

    valid_predictions = []

    for prediction in predictions:

        issue = geometry_issue(
            prediction["box"],
            record["width"],
            record["height"]
        )

        if issue is not None:

            key = (
                f"{variant}_"
                f"{threshold:.3f}_{method}"
            )

            POSTPROCESS_COUNTS[key] += 1

            raise RuntimeError(
                "Unexpected invalid prediction "
                "after geometric sanitization: "
                f"{record['image']} | "
                f"{key} | {issue}"
            )

        valid_predictions.append(prediction)

    return (
        valid_predictions,
        crops,
        retained,
        fallbacks
    )


# ============================================================
# MAIN
# ============================================================

def main():

    output_dir = ROOT / "runs" / (
        "coral_v3_fusion_optimization_pilot"
        if PILOT
        else "coral_v3_fusion_optimization"
    )

    audit_dir = (
        ROOT / "runs"
        / "coral_v3_geometry_sanitization"
    )

    audit_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    audit_path = audit_dir / (
        f"sanitization_{MODE}_{timestamp}.json"
    )

    # Preserve previous successful or failed runs.
    if output_dir.exists():

        backup = output_dir.with_name(
            output_dir.name
            + "_backup_"
            + timestamp
        )

        output_dir.rename(backup)

        print("Previous output preserved:")
        print(backup)

    optimizer.load_cache = sanitized_load_cache
    optimizer.reconstruct = sanitized_reconstruct

    print("=" * 72)
    print("OCEAN-NET — SAFE FUSION OPTIMIZATION")
    print("=" * 72)

    print("Mode:", MODE)
    print("Original optimization script modified: NO")
    print("Original prediction cache modified: NO")

    completed = False

    try:

        optimizer.main()

        summary_path = (
            output_dir
            / "optimization_summary.json"
        )

        assert summary_path.exists()

        summary = json.loads(
            summary_path.read_text()
        )

        assert summary["completed"]

        assert summary["configurations"] == (
            13 if PILOT else 71
        )

        assert not POSTPROCESS_COUNTS

        cache_path = Path(AUDIT["cache_path"])

        assert (
            file_hash(cache_path)
            == AUDIT["cache_sha256"]
        )

        optimizer.verify_checkpoints()

        completed = True

    finally:

        AUDIT["completed"] = completed

        AUDIT["postprocessing_exclusions"] = (
            dict(POSTPROCESS_COUNTS)
        )

        audit_path.write_text(
            json.dumps(
                AUDIT,
                indent=4,
                allow_nan=False
            )
        )

        print("\nGeometry audit saved to:")
        print(audit_path)

    if completed:

        print("\n" + "=" * 72)
        print("SAFE FUSION OPTIMIZATION COMPLETED")
        print("=" * 72)

        print("Ground truth integrity: PASS")
        print("Prediction geometry: PASS")
        print("Original cache integrity: PASS")
        print("Checkpoint integrity: PASS")
        print("Baseline reproduction: PASS")
        print("Retraining: NO")
        print("Neural network inference: NO")
        print("Manual annotation: NO")
        print("Historical test loaded: NO")
        print("External LINI loaded: NO")
        print("ROV footage loaded: NO")

        print("Results:", output_dir)


if __name__ == "__main__":
    main()
