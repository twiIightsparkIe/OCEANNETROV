from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import cv2
import numpy as np
import pandas as pd

from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()

DATASET = (
    ROOT / "dataset/external_seagrass_l4s_v1"
)

PREPARATION = (
    ROOT / "runs/"
    "external_seagrass_preparation_20261212_212539"
)

LOCK = ROOT / "runs/seagrass_v4_locked"

CHECKPOINT = LOCK / "best.pt"

EXPECTED_HASH = (
    "43c9f0e17ab003b7f841b5b4ee2f61012"
    "f1835b2982a07912fff3f32a97f8e62"
)

OUTPUT = (
    ROOT / "runs/external_seagrass_protocol_v1"
)

EXPECTED_IMAGES = 1204

EVALUATION_SIZE = 640


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def ratio(a, b):
    return float(a / b) if b else None


def calculate_baseline(df, prediction):

    gt = df["evaluation_coverage_percent"].to_numpy(
        dtype=float
    )

    pred = np.full(
        len(gt),
        prediction,
        dtype=float
    )

    error = pred - gt

    positive = int(
        df["evaluation_foreground_pixels"].sum()
    )

    total = (
        len(df) *
        EVALUATION_SIZE *
        EVALUATION_SIZE
    )

    negative = total - positive

    if prediction == 0:

        tp = 0
        fp = 0
        fn = positive
        tn = negative

    else:

        tp = positive
        fp = negative
        fn = 0
        tn = 0

    positive_images = gt > 0
    empty_images = gt == 0

    return {
        "baseline": (
            "empty_mask"
            if prediction == 0
            else "full_mask"
        ),
        "images": len(gt),
        "mean_gt_coverage": float(gt.mean()),
        "mean_predicted_coverage": float(
            pred.mean()
        ),
        "coverage_mae_pp": float(
            np.abs(error).mean()
        ),
        "coverage_rmse_pp": float(
            np.sqrt(np.mean(error ** 2))
        ),
        "coverage_bias_pp": float(
            error.mean()
        ),
        "positive_image_mae_pp": float(
            np.abs(
                error[positive_images]
            ).mean()
        ),
        "empty_image_mae_pp": float(
            np.abs(
                error[empty_images]
            ).mean()
        ),
        "TP_pixels": tp,
        "FP_pixels": fp,
        "FN_pixels": fn,
        "TN_pixels": tn,
        "global_iou": ratio(
            tp, tp + fp + fn
        ),
        "global_dice": ratio(
            2 * tp, 2 * tp + fp + fn
        ),
        "pixel_precision": ratio(
            tp, tp + fp
        ),
        "pixel_recall": ratio(
            tp, tp + fn
        ),
        "pixel_specificity": ratio(
            tn, tn + fp
        ),
        "empty_image_false_positive_count": (
            0 if prediction == 0
            else int(empty_images.sum())
        )
    }


def main():

    print("=" * 75)
    print("OCEAN-NET — EXTERNAL SEAGRASS PROTOCOL LOCK")
    print("=" * 75)

    assert not OUTPUT.exists(), (
        f"Output already exists: {OUTPUT}"
    )

    # ======================================
    # 1. VERIFY SOURCE ARTIFACTS
    # ======================================

    print("\n--- SOURCE VERIFICATION ---")

    assert sha256(CHECKPOINT) == EXPECTED_HASH

    receipt = read_json(
        PREPARATION / "preparation_receipt.json"
    )

    provenance = read_json(
        DATASET / "dataset_provenance.json"
    )

    metadata = read_json(
        PREPARATION / "SOURCE_METADATA.json"
    )

    model_config = read_json(
        LOCK / "model_config.json"
    )

    assert receipt == provenance

    assert receipt["completed"] is True

    assert receipt["images"] == EXPECTED_IMAGES
    assert receipt["masks"] == EXPECTED_IMAGES

    assert receipt["checkpoint_integrity"] == "PASS"

    assert (
        receipt["development_source_integrity"]
        == "PASS"
    )

    assert (
        receipt["external_source_integrity"]
        == "PASS"
    )

    assert (
        receipt["cross_dataset_exact_pixel_images"]
        == 0
    )

    assert (
        receipt["cross_dataset_near_duplicate_images"]
        == 0
    )

    assert receipt["retraining"] is False
    assert receipt["manual_annotation"] is False
    assert receipt["threshold_tuning"] is False

    assert metadata["id2label"] == {
        "0": "background",
        "1": "seagrass"
    }

    assert (
        metadata["splits"]["test"]
        == EXPECTED_IMAGES
    )

    print("Checkpoint: PASS")
    print("Preparation receipt: PASS")
    print("Class mapping: PASS")
    print("Cross-dataset duplicate screening: PASS")

    print("\nLocked model configuration:")
    print(json.dumps(model_config, indent=2))

    # ======================================
    # 2. VERIFY MANIFEST AND MASKS
    # ======================================

    manifest_path = (
        DATASET / "dataset_manifest.csv"
    )

    manifest_hash = sha256(manifest_path)

    df = pd.read_csv(manifest_path)

    assert len(df) == EXPECTED_IMAGES

    assert df["sample_id"].is_unique
    assert df["image"].is_unique
    assert df["mask"].is_unique

    assert set(df["source_index"]) == set(
        range(EXPECTED_IMAGES)
    )

    assert len(
        list((DATASET / "images").glob("*.png"))
    ) == EXPECTED_IMAGES

    assert len(
        list((DATASET / "masks").glob("*.png"))
    ) == EXPECTED_IMAGES

    print("\n--- FULL IMAGE AND MASK VERIFICATION ---")

    evaluation_records = []

    for index, row in enumerate(
        df.itertuples(index=False),
        start=1
    ):

        image_path = (
            DATASET / "images" / row.image
        )

        mask_path = (
            DATASET / "masks" / row.mask
        )

        assert sha256(image_path) == row.image_sha256
        assert sha256(mask_path) == row.mask_sha256

        with Image.open(image_path) as image:

            assert image.size == (1024, 576)
            assert image.mode == "RGB"

        with Image.open(mask_path) as mask_image:

            mask = np.asarray(mask_image)

        assert mask.shape == (576, 1024)

        assert set(
            np.unique(mask).tolist()
        ).issubset({0, 1})

        native_foreground = int(
            np.count_nonzero(mask == 1)
        )

        assert native_foreground == int(
            row.seagrass_pixels
        )

        native_coverage = (
            100.0 * native_foreground /
            mask.size
        )

        assert abs(
            native_coverage -
            row.coverage_percent
        ) < 1e-8

        resized = cv2.resize(
            mask.astype(np.uint8),
            (
                EVALUATION_SIZE,
                EVALUATION_SIZE
            ),
            interpolation=cv2.INTER_NEAREST
        )

        evaluation_foreground = int(
            np.count_nonzero(resized == 1)
        )

        evaluation_coverage = (
            100.0 * evaluation_foreground /
            resized.size
        )

        evaluation_records.append({
            "sample_id": row.sample_id,
            "source_index": row.source_index,
            "image": row.image,
            "mask": row.mask,
            "image_sha256": row.image_sha256,
            "mask_sha256": row.mask_sha256,
            "native_coverage_percent": (
                native_coverage
            ),
            "evaluation_coverage_percent": (
                evaluation_coverage
            ),
            "evaluation_foreground_pixels": (
                evaluation_foreground
            ),
            "resize_coverage_difference_pp": (
                evaluation_coverage -
                native_coverage
            ),
            "coverage_category": (
                row.coverage_category
            )
        })

        if index % 100 == 0 or index == 1:

            print(
                f"[{index}/{EXPECTED_IMAGES}] "
                "Integrity PASS",
                flush=True
            )

    evaluation_df = pd.DataFrame(
        evaluation_records
    )

    print("All image-mask pairs: PASS")

    # ======================================
    # 3. INTERNAL NEAR-DUPLICATE AUDIT
    # ======================================

    print("\n--- INTERNAL NEAR-DUPLICATE AUDIT ---")

    matches = pd.read_csv(
        PREPARATION /
        "internal_duplicate_matches.csv"
    )

    print(matches.to_string(index=False))

    assert len(matches) == 1

    duplicate_pair = matches.iloc[0]

    first_id = str(duplicate_pair["image_a"])
    second_id = str(duplicate_pair["image_b"])

    assert first_id != second_id

    assert first_id in set(df["sample_id"])
    assert second_id in set(df["sample_id"])

    print("First image:", first_id)
    print("Second image:", second_id)

    print(
        "Hamming distance:",
        duplicate_pair["hamming_distance"]
    )

    print(
        "Primary benchmark: retain all 1204 images"
    )

    print(
        "Sensitivity analysis: exclude later "
        "source-index member of flagged pair"
    )

    pair_rows = evaluation_df[
        evaluation_df["sample_id"].isin(
            [first_id, second_id]
        )
    ].sort_values("source_index")

    sensitivity_exclusion = str(
        pair_rows.iloc[-1]["sample_id"]
    )

    evaluation_df[
        "include_primary"
    ] = True

    evaluation_df[
        "include_duplicate_sensitivity"
    ] = (
        evaluation_df["sample_id"]
        != sensitivity_exclusion
    )

    assert (
        evaluation_df[
            "include_duplicate_sensitivity"
        ].sum() == 1203
    )

    # ======================================
    # 4. BASELINE METRICS
    # ======================================

    print("\n--- NON-AI BASELINES ---")

    baseline_records = [
        calculate_baseline(
            evaluation_df, 0
        ),
        calculate_baseline(
            evaluation_df, 100
        )
    ]

    baseline_df = pd.DataFrame(
        baseline_records
    )

    print(
        baseline_df.to_string(index=False)
    )

    resize_error = evaluation_df[
        "resize_coverage_difference_pp"
    ].to_numpy()

    print("\n--- MASK RESIZING AUDIT ---")

    print(
        "Native mean coverage:",
        evaluation_df[
            "native_coverage_percent"
        ].mean()
    )

    print(
        "640x640 mean coverage:",
        evaluation_df[
            "evaluation_coverage_percent"
        ].mean()
    )

    print(
        "Resize coverage MAE pp:",
        np.abs(resize_error).mean()
    )

    print(
        "Maximum resize error pp:",
        np.abs(resize_error).max()
    )

    # ======================================
    # 5. PREDECLARE EVALUATION PROTOCOL
    # ======================================

    protocol = {
        "project": "OCEAN-NET",
        "experiment": (
            "locked_v4b_external_l4s_evaluation"
        ),
        "dataset": {
            "repository": (
                "TorbenGl/AQUABENCH"
            ),
            "configuration": "l4s",
            "split": "test",
            "revision": receipt["revision"],
            "primary_images": 1204,
            "sensitivity_images": 1203,
            "manifest_sha256": manifest_hash,
            "background_value": 0,
            "foreground_value": 1,
            "session_independence_verified": False,
            "species_compatibility_verified": False
        },
        "model": {
            "variant": "V4B",
            "architecture": "U-Net",
            "encoder": "ResNet34",
            "checkpoint_sha256": EXPECTED_HASH,
            "input_resolution": [512, 512],
            "evaluation_resolution": [640, 640],
            "probability_threshold": 0.70,
            "threshold_operator": ">",
            "retraining": False,
            "threshold_tuning": False
        },
        "preprocessing": {
            "image_color_order": "RGB",
            "image_resize_sequence": [
                [640, 640],
                [512, 512]
            ],
            "image_interpolation": "bilinear",
            "normalization_mean": [
                0.485, 0.456, 0.406
            ],
            "normalization_std": [
                0.229, 0.224, 0.225
            ],
            "mask_interpolation": "nearest",
            "output_activation": "sigmoid",
            "probability_resize": "bilinear",
            "roi": "full_frame",
            "minimum_pixel_filter": None,
            "enhancement": "none"
        },
        "metrics": {
            "primary": "coverage_mae_pp",
            "secondary": [
                "coverage_rmse_pp",
                "coverage_bias_pp",
                "global_iou",
                "global_dice",
                "pixel_precision",
                "pixel_recall",
                "pixel_specificity",
                "positive_image_mean_iou",
                "positive_image_mae_pp",
                "empty_image_mae_pp",
                "empty_image_false_positive_rate",
                "coverage_category_mae",
                "mean_latency_ms",
                "median_latency_ms",
                "p95_latency_ms"
            ],
            "coverage_denominator": (
                "all_640x640_frame_pixels"
            ),
            "background_pixels_in_confusion_counts": (
                True
            ),
            "ignore_label": 255,
            "ignore_label_present": False,
            "undefined_ratio_policy": "null",
            "empty_image_false_positive_definition": (
                "at_least_one_predicted_foreground_pixel"
            ),
            "baseline_models": [
                "empty_mask",
                "full_mask"
            ]
        },
        "duplicate_policy": {
            "primary_exclusions": [],
            "sensitivity_exclusions": [
                sensitivity_exclusion
            ],
            "near_duplicate_confirmed": False,
            "dhash_threshold": 5
        },
        "pilot": {
            "images": 12,
            "selection": (
                "first_12_source_indices"
            ),
            "purpose": "runtime_verification_only",
            "threshold_tuning": False
        },
        "latency": {
            "device_synchronization": True,
            "warmup_excluded": True,
            "image_decoding_excluded": True,
            "visualization_excluded": True,
            "forward_and_end_to_end_reported_separately": (
                True
            )
        },
        "limitations": [
            "Full-frame evaluation differs from "
            "development survey-ROI evaluation.",
            "L4S species compatibility with "
            "the training target is unverified.",
            "Recording-session independence "
            "has not been established.",
            "Duplicate screening cannot prove "
            "complete source independence.",
            "Square resizing alters the original "
            "image aspect ratio.",
            "Image coverage is not calibrated "
            "physical habitat area.",
            "Results are not official AQUABENCH "
            "leaderboard metrics."
        ],
        "approved_for_external_diagnostic_evaluation": (
            True
        ),
        "independent_blind_test_confirmed": False,
        "inference_performed": False,
        "protocol_locked": True,
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat()
    }

    # ======================================
    # 6. SAVE PROTOCOL AND EVIDENCE
    # ======================================

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    evaluation_df.to_csv(
        OUTPUT / "evaluation_manifest.csv",
        index=False
    )

    baseline_df.to_csv(
        OUTPUT / "baseline_metrics.csv",
        index=False
    )

    write_json(
        OUTPUT / "evaluation_protocol.json",
        protocol
    )

    write_json(
        OUTPUT / "baseline_metrics.json",
        baseline_records
    )

    # Near-duplicate visual comparison.
    # No annotation or relabeling.

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8)
    )

    for position, row in enumerate(
        pair_rows.itertuples(index=False)
    ):

        with Image.open(
            DATASET / "images" / row.image
        ) as image:

            rgb = np.asarray(
                image.convert("RGB")
            )

        with Image.open(
            DATASET / "masks" / row.mask
        ) as mask_image:

            mask = np.asarray(mask_image)

        axes[position, 0].imshow(rgb)

        axes[position, 0].set_title(
            row.sample_id
        )

        axes[position, 1].imshow(
            mask,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[position, 1].set_title(
            f"Coverage: "
            f"{row.native_coverage_percent:.2f}%"
        )

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        "Internal Near-Duplicate Candidate"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT /
        "near_duplicate_comparison.png",
        dpi=150
    )

    plt.close(fig)

    # ======================================
    # 7. FINAL INTEGRITY VERIFICATION
    # ======================================

    assert sha256(CHECKPOINT) == EXPECTED_HASH

    assert sha256(manifest_path) == manifest_hash

    final_receipt = {
        "project": "OCEAN-NET",
        "images_verified": len(evaluation_df),
        "primary_images": 1204,
        "sensitivity_images": 1203,
        "checkpoint_integrity": "PASS",
        "dataset_manifest_integrity": "PASS",
        "image_mask_integrity": "PASS",
        "cross_dataset_duplicate_screening": "PASS",
        "internal_near_duplicate_candidates": 1,
        "primary_images_excluded": 0,
        "sensitivity_exclusion": (
            sensitivity_exclusion
        ),
        "native_mean_coverage": float(
            evaluation_df[
                "native_coverage_percent"
            ].mean()
        ),
        "evaluation_mean_coverage": float(
            evaluation_df[
                "evaluation_coverage_percent"
            ].mean()
        ),
        "resize_coverage_mae_pp": float(
            np.abs(resize_error).mean()
        ),
        "resize_maximum_error_pp": float(
            np.abs(resize_error).max()
        ),
        "baseline_metrics": baseline_records,
        "evaluation_manifest_sha256": sha256(
            OUTPUT / "evaluation_manifest.csv"
        ),
        "evaluation_protocol_sha256": sha256(
            OUTPUT / "evaluation_protocol.json"
        ),
        "approved_for_external_diagnostic_evaluation": (
            True
        ),
        "independent_blind_test_confirmed": False,
        "session_independence_verified": False,
        "species_compatibility_verified": False,
        "protocol_locked": True,
        "inference_performed": False,
        "retraining": False,
        "manual_annotation": False,
        "threshold_tuning": False,
        "completed": True
    }

    write_json(
        OUTPUT / "approval_receipt.json",
        final_receipt
    )

    print("\n" + "=" * 75)
    print("EXTERNAL SEAGRASS PROTOCOL LOCK COMPLETED")
    print("=" * 75)

    print("Images verified: 1204/1204")
    print("Primary benchmark images: 1204")
    print("Sensitivity benchmark images: 1203")

    print(
        "Sensitivity exclusion:",
        sensitivity_exclusion
    )

    print("Checkpoint integrity: PASS")
    print("Dataset integrity: PASS")
    print("Baseline calculations: COMPLETED")
    print("Evaluation protocol locked: YES")
    print("External diagnostic evaluation approved: YES")
    print("Independent blind test confirmed: NO")
    print("Session independence verified: NO")
    print("Species compatibility verified: NO")
    print("Inference performed: NO")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Threshold tuning: NO")
    print("Output:", OUTPUT)
    print("=" * 75)


if __name__ == "__main__":
    main()
