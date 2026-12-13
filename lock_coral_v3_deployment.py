from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import platform
import sys
import importlib.metadata

import pandas as pd

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
OUTPUT = RUNS / "coral_v3_locked"
STAGING = RUNS / "coral_v3_locked_staging"

CLASSES = [
    "branching",
    "encrusting",
    "foliose",
    "massive",
    "mushroom",
    "submassive",
    "tabulate",
]

CHECKPOINTS = {
    "YOLO11s": {
        "source": RUNS / "coral_model_v2-3/weights/best.pt",
        "destination": "weights/yolo11s_best.pt",
        "sha256": (
            "962fe01942cf01d657627cf37f48591a93"
            "c9e04b58393344848d1c68becbc330"
        ),
    },
    "EfficientNet_V3B": {
        "source": RUNS / "coral_v3_classifiers/V3B/best.pt",
        "destination": "weights/efficientnet_v3b_best.pt",
        "sha256": (
            "4ebbd8bd1b1c6d6846873fdb5e8aa3248"
            "15e91540c41f63478bef26bddbc9cad"
        ),
    },
}

EVIDENCE = {
    "classifier_training": (
        RUNS / "coral_v3_classifiers",
        [
            "completion_receipt.json",
            "experiment_comparison.csv",
            "V3B/training_config.json",
            "V3B/experiment_summary.json",
            "V3B/history.csv",
            "V3B/per_class_metrics.csv",
            "V3B/confusion_matrix.csv",
            "V3C/experiment_summary.json",
        ],
    ),
    "development_cache": (
        RUNS / "coral_v3_development_cache",
        [
            "cache_receipt.json",
            "candidate_threshold_summary.csv",
        ],
    ),
    "fusion_optimization": (
        RUNS / "coral_v3_fusion_optimization",
        [
            "all_configurations.csv",
            "per_class_metrics.csv",
            "optimization_summary.json",
            "pareto_frontier.csv",
        ],
    ),
    "operating_threshold": (
        RUNS / "coral_v3_operating_threshold",
        [
            "all_operating_points.csv",
            "best_per_configuration.csv",
            "per_class_operating_points.csv",
            "optimization_summary.json",
        ],
    ),
    "latency_benchmark": (
        RUNS / "coral_v3_latency_benchmark",
        [
            "configuration_summary.csv",
            "benchmark_receipt.json",
            "cache_consistency.csv",
        ],
    ),
    "enhancement": (
        RUNS / "coral_v3d_inference_full",
        [
            "configuration_summary.csv",
            "per_class_summary.csv",
            "evaluation_receipt.json",
            "original_cache_consistency.csv",
        ],
    ),
    "external_evaluation": (
        RUNS / "external_coral_v3_evaluation",
        [
            "configuration_summary.csv",
            "per_class_metrics.csv",
            "per_image_metrics.csv",
            "evaluation_protocol.json",
            "evaluation_receipt.json",
            "external_performance.png",
            "generalization_gap.png",
        ],
    ),
    "ablation": (
        RUNS / "coral_v3_ablation",
        [
            "master_ablation_table.csv",
            "ablation_receipt.json",
            "paired_bootstrap_uncertainty.csv",
            "A2_threshold_sensitivity.csv",
            "A3_A4_architecture_comparison.csv",
            "A4_crop_classifier_comparison.csv",
            "A5_candidate_filtering.csv",
            "A6_confidence_fusion.csv",
            "A7_enhancement_comparison.csv",
            "A8_actual_latency.csv",
            "A8_latency_pareto_frontier.csv",
        ],
    ),
}

SOURCE_FILES = [
    "coral_v3_pipeline.py",
    "benchmark_coral_v3_latency.py",
    "coral_v3d_enhancement.py",
    "evaluate_external_coral_v3.py",
]


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


def copy_verified(source, destination):
    assert source.is_file(), f"Missing: {source}"

    before = sha256(source)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(source, destination)

    after = sha256(destination)

    assert before == after, (
        f"Copy integrity failure: {source}"
    )

    assert sha256(source) == before

    return {
        "source": str(source.relative_to(ROOT)),
        "locked_path": str(
            destination.relative_to(STAGING)
        ),
        "sha256": after,
        "bytes": destination.stat().st_size,
    }


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def verify_existing_lock():
    manifest_path = OUTPUT / "lock_manifest.json"

    assert manifest_path.is_file(), (
        "Existing output has no lock manifest."
    )

    manifest = read_json(manifest_path)

    for item in manifest["files"]:
        path = OUTPUT / item["locked_path"]

        assert path.is_file(), path
        assert sha256(path) == item["sha256"], path

    print("Existing deployment integrity: PASS")
    print("Verified files:", len(manifest["files"]))
    print("Deployment:", OUTPUT)


def main():
    print("=" * 75)
    print("OCEAN-NET — FINAL CORAL DEPLOYMENT LOCK")
    print("=" * 75)

    if OUTPUT.exists():
        verify_existing_lock()
        print("Existing deployment preserved.")
        return

    assert not STAGING.exists(), (
        f"Staging directory already exists: {STAGING}"
    )

    # ==========================================
    # 1. PREFLIGHT CHECKS
    # ==========================================

    print("\n--- CHECKPOINT VERIFICATION ---")

    for name, item in CHECKPOINTS.items():
        assert item["source"].is_file()

        actual = sha256(item["source"])

        assert actual == item["sha256"], (
            f"Checkpoint mismatch: {name}"
        )

        print(name, "PASS")

    print("\n--- EVIDENCE PREFLIGHT ---")

    for group, (directory, files) in EVIDENCE.items():
        for filename in files:
            assert (directory / filename).is_file(), (
                f"Missing evidence: {directory / filename}"
            )

        print(group, "PASS")

    for filename in SOURCE_FILES:
        assert (ROOT / filename).is_file(), filename

    external_dir = (
        RUNS / "external_coral_v3_evaluation"
    )

    receipt = read_json(
        external_dir / "evaluation_receipt.json"
    )

    protocol = read_json(
        external_dir / "evaluation_protocol.json"
    )

    assert receipt["completed"] is True
    assert receipt["pilot"] is False
    assert receipt["images"] == 226
    assert receipt["ground_truth_objects"] == 251
    assert receipt["checkpoint_integrity"] == "PASS"
    assert receipt["source_integrity"] == "PASS"
    assert receipt["operating_point_consistency"] == "PASS"
    assert receipt["ap_protocol_corrected"] is True
    assert receipt["threshold_tuning"] is False
    assert receipt["retraining"] is False
    assert receipt["independent_blind_test"] is False

    assert protocol["ap_ranking_operating_threshold"] == 0.0
    assert protocol["candidate_filtering_retained_for_ap"] is True
    assert protocol["ranking_inference_included_in_latency"] is False

    print("External evaluation protocol: PASS")

    # ==========================================
    # 2. FINAL PERFORMANCE VERIFICATION
    # ==========================================

    summary = pd.read_csv(
        external_dir / "configuration_summary.csv"
    )

    per_class = pd.read_csv(
        external_dir / "per_class_metrics.csv"
    )

    selected = summary[
        summary["configuration"] == "V3B_T0.250_F4"
    ]

    baseline = summary[
        summary["configuration"] == "V3A_original"
    ]

    assert len(selected) == 1
    assert len(baseline) == 1

    selected = selected.iloc[0]
    baseline = baseline.iloc[0]

    assert selected["variant"] == "V3B"
    assert selected["fusion"] == "F4"
    assert abs(selected["candidate_threshold"] - 0.25) < 1e-9
    assert abs(selected["operating_threshold"] - 0.55) < 1e-9

    assert int(selected["TP"]) == 106
    assert int(selected["FP"]) == 147
    assert int(selected["FN"]) == 145

    selected_classes = per_class[
        per_class["configuration"] == "V3B_T0.250_F4"
    ].copy()

    assert len(selected_classes) == 7
    assert set(selected_classes["class_name"]) == set(CLASSES)
    assert selected_classes["support"].sum() == 251

    for metric in ["TP", "FP", "FN"]:
        assert selected_classes[metric].sum() == selected[metric]

    print("\n--- SELECTED CONFIGURATION ---")
    print("Variant: V3B")
    print("Fusion: F4")
    print("Candidate threshold: 0.25")
    print("Operating threshold: 0.55")
    print("Enhancement: E0_original")

    print("\n--- PERFORMANCE ---")

    metrics = [
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "macro_f1",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_latency_ms",
        "p95_latency_ms",
        "estimated_inference_fps",
        "development_f1",
        "generalization_gap_pp",
    ]

    for metric in metrics:
        print(
            f"{metric:28s}",
            f"{float(selected[metric]):.6f}"
        )

    # ==========================================
    # 3. LOCKED CONFIGURATION
    # ==========================================

    config = {
        "system": "OCEAN-NET",
        "module": "coral_detection",
        "version": "V3B_F4_LOCKED_V1",
        "variant": "V3B",
        "detector": {
            "architecture": "YOLO11s",
            "checkpoint": "weights/yolo11s_best.pt",
            "image_size": 640,
            "minimum_confidence": 0.001,
            "nms_iou": 0.70,
            "maximum_candidates": 300,
            "class_agnostic_nms": False,
        },
        "classifier": {
            "architecture": "EfficientNet-B0",
            "checkpoint": (
                "weights/efficientnet_v3b_best.pt"
            ),
            "training_loss": "standard_cross_entropy",
            "image_size": 224,
            "batch_size": 16,
            "crop_padding_fraction": 0.10,
            "minimum_crop_pixels": 16,
            "color_order": "RGB",
            "normalization_mean": [
                0.485, 0.456, 0.406
            ],
            "normalization_std": [
                0.229, 0.224, 0.225
            ],
        },
        "candidate_threshold": 0.25,
        "fusion": {
            "method": "F4",
            "formula": "0.5*yolo+0.5*classifier",
            "yolo_weight": 0.5,
            "classifier_weight": 0.5,
            "invalid_crop_fallback": "original_yolo",
        },
        "operating_threshold": 0.55,
        "final_nms_iou": 0.70,
        "final_max_detections": 100,
        "enhancement": "E0_original",
        "classes": CLASSES,
        "original_to_harmonized_mapping": {
            "0": 0,
            "1": 6,
            "2": 1,
            "3": 2,
            "4": 3,
            "5": 0,
            "6": 5,
            "7": 4,
        },
        "optional_fast_mode": {
            "variant": "V3A",
            "fusion": "F0",
            "candidate_threshold": 0.001,
            "operating_threshold": 0.25,
            "enhancement": "E0_original",
        },
        "independent_blind_test": False,
        "field_accuracy_verified": False,
        "deployment_configuration_locked": True,
        "runtime_integration_verified": False,
    }

    performance = {
        "external_images": 226,
        "external_ground_truth_objects": 251,
        "matching_iou": 0.50,
        "selected_configuration": {
            key: float(selected[key])
            for key in metrics
        },
        "original_baseline": {
            key: float(baseline[key])
            for key in metrics
        },
        "selected_counts": {
            key: int(selected[key])
            for key in ["TP", "FP", "FN"]
        },
        "relative_improvements_percent": {
            key: (
                float(selected[key])
                / float(baseline[key]) - 1
            ) * 100
            for key in [
                "micro_f1",
                "mAP50",
                "mAP50_95",
            ]
        },
    }

    # ==========================================
    # 4. CREATE VERIFIED SNAPSHOT
    # ==========================================

    STAGING.mkdir()
    manifest_files = []

    print("\n--- COPYING LOCKED CHECKPOINTS ---")

    for name, item in CHECKPOINTS.items():
        record = copy_verified(
            item["source"],
            STAGING / item["destination"],
        )

        manifest_files.append(record)

        assert record["sha256"] == item["sha256"]

        print(name, "PASS")

    print("\n--- ARCHIVING RESEARCH EVIDENCE ---")

    for group, (directory, files) in EVIDENCE.items():
        for filename in files:
            record = copy_verified(
                directory / filename,
                STAGING / "evidence" / group / filename,
            )

            manifest_files.append(record)

        print(group, "PASS")

    print("\n--- ARCHIVING SOURCE CODE ---")

    for filename in SOURCE_FILES:
        record = copy_verified(
            ROOT / filename,
            STAGING / "source" / filename,
        )

        manifest_files.append(record)

        print(filename, "PASS")

    # ==========================================
    # 5. ENVIRONMENT AND DOCUMENTATION
    # ==========================================

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "packages": {
            name: package_version(name)
            for name in [
                "torch",
                "torchvision",
                "ultralytics",
                "numpy",
                "pandas",
                "opencv-python",
                "Pillow",
                "pycocotools",
            ]
        },
        "external_benchmark_device": "mps",
    }

    write_json(
        STAGING / "model_config.json",
        config,
    )

    write_json(
        STAGING / "performance_summary.json",
        performance,
    )

    write_json(
        STAGING / "environment.json",
        environment,
    )

    selected_classes.to_csv(
        STAGING / "final_per_class_metrics.csv",
        index=False,
    )

    model_card = f"""# OCEAN-NET Coral Detection

## Model identity

Version: V3B_F4_LOCKED_V1

YOLO11s candidate localization followed by
EfficientNet-B0 coral morphology classification.

Seven harmonized coral morphology classes.

## Deployment configuration

Candidate threshold: 0.25
Confidence fusion: arithmetic mean (F4)
Operating threshold: 0.55
Final class-aware NMS IoU: 0.70
Maximum final detections: 100
Image enhancement: E0_original

## Selection rationale

The configuration was selected using development
experiments, ablation results, latency measurements,
and external diagnostic evaluation.

Its advantage over F1 fusion is small and is not
established as statistically significant.

## External diagnostic results

Dataset: LINI coral morphology benchmark
Images: 226
Annotated objects: 251

Precision: {selected['micro_precision']:.6f}
Recall: {selected['micro_recall']:.6f}
Micro F1: {selected['micro_f1']:.6f}
Macro F1: {selected['macro_f1']:.6f}
mAP50: {selected['mAP50']:.6f}
mAP50-95: {selected['mAP50_95']:.6f}

Mean inference latency:
{selected['mean_latency_ms']:.6f} ms

Estimated inference throughput:
{selected['estimated_inference_fps']:.6f} FPS

## Evaluation protocol

Fixed operating-point matching uses IoU 0.50.

AP uses post-NMS ranked predictions before the
final operating confidence cutoff. Candidate
filtering remains part of the evaluated pipeline.

Ranking inference is excluded from deployment
latency measurements.

## Research limitations

- LINI was previously inspected and contributed
  to model selection.
- External evaluation is not an independent
  blind test.
- Generalization across all marine environments
  has not been established.
- ROV field accuracy remains unverified.
- Inference FPS excludes video decoding,
  visualization, and integrated habitat processing.
- Coral detections do not directly quantify
  coral area, biodiversity, or carbon stock.
- Morphology classes are not species identities.
- Model confidence scores are not calibrated
  probabilities of correctness.

## Lock scope

This snapshot preserves the selected weights,
configuration, source code, and research evidence.

Archived source files retain their original
project dependencies and paths. They are not
a standalone executable deployment package.

The integrated runtime must be configured to
load these locked weights and verified separately.

No model retraining or dataset modification
was performed during locking.
"""

    (STAGING / "MODEL_CARD.md").write_text(
        model_card,
        encoding="utf-8",
    )

    # ==========================================
    # 6. COMPLETE INTEGRITY MANIFEST
    # ==========================================

    generated_files = [
        "model_config.json",
        "performance_summary.json",
        "environment.json",
        "final_per_class_metrics.csv",
        "MODEL_CARD.md",
    ]

    for filename in generated_files:
        path = STAGING / filename

        manifest_files.append({
            "source": "generated_during_lock",
            "locked_path": filename,
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        })

    manifest = {
        "system": "OCEAN-NET",
        "module": "coral_detection",
        "version": "V3B_F4_LOCKED_V1",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "selected_configuration": "V3B_T0.250_F4",
        "deployment_configuration_locked": True,
        "runtime_integration_verified": False,
        "independent_blind_test": False,
        "field_accuracy_verified": False,
        "retraining": False,
        "dataset_modified": False,
        "original_checkpoints_modified": False,
        "files": manifest_files,
    }

    write_json(
        STAGING / "lock_manifest.json",
        manifest,
    )

    # ==========================================
    # 7. FINAL VERIFICATION
    # ==========================================

    print("\n--- FINAL INTEGRITY VERIFICATION ---")

    for item in manifest_files:
        path = STAGING / item["locked_path"]

        assert path.is_file(), path
        assert sha256(path) == item["sha256"], path

        if item["source"] != "generated_during_lock":
            original = ROOT / item["source"]
            assert sha256(original) == item["sha256"]

    for item in CHECKPOINTS.values():
        assert sha256(item["source"]) == item["sha256"]

    assert not OUTPUT.exists()

    STAGING.rename(OUTPUT)

    verify_existing_lock()

    total_bytes = sum(
        p.stat().st_size
        for p in OUTPUT.rglob("*")
        if p.is_file()
    )

    print("\n" + "=" * 75)
    print("CORAL DEPLOYMENT LOCK COMPLETED")
    print("=" * 75)
    print("Selected model: V3B_F4_LOCKED_V1")
    print("Checkpoint integrity: PASS")
    print("Evidence integrity: PASS")
    print("Source code archived: YES")
    print("Verified files:", len(manifest_files))
    print("Snapshot size MB:", round(
        total_bytes / 1024**2, 2
    ))
    print("Original checkpoints modified: NO")
    print("Dataset modified: NO")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Independent blind test: NO")
    print("Runtime integration verified: NO")
    print("Deployment configuration locked: YES")
    print("Output:", OUTPUT)
    print("=" * 75)


if __name__ == "__main__":
    main()
