from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "dataset/external_seagrass_l4s_v1"
PROTOCOL = ROOT / "runs/external_seagrass_protocol_v1"
LOCK = ROOT / "runs/seagrass_v4_locked"

CHECKPOINT = LOCK / "best.pt"

EXPECTED_HASH = (
    "43c9f0e17ab003b7f841b5b4ee2f61012"
    "f1835b2982a07912fff3f32a97f8e62"
)

INPUT_SIZE = 512
EVAL_SIZE = 640
THRESHOLD = 0.70
TOTAL_PIXELS = EVAL_SIZE ** 2

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
).reshape(1, 1, 3)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
).reshape(1, 1, 3)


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


def select_device():

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def synchronize(device):

    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize()


# ==========================================
# 1. PROTOCOL INTEGRITY
# ==========================================

def verify_protocol():

    assert sha256(CHECKPOINT) == EXPECTED_HASH

    receipt = read_json(
        PROTOCOL / "approval_receipt.json"
    )

    protocol = read_json(
        PROTOCOL / "evaluation_protocol.json"
    )

    config = read_json(
        LOCK / "model_config.json"
    )

    assert receipt["completed"] is True
    assert receipt["protocol_locked"] is True

    assert receipt[
        "approved_for_external_diagnostic_evaluation"
    ] is True

    assert sha256(
        PROTOCOL / "evaluation_manifest.csv"
    ) == receipt["evaluation_manifest_sha256"]

    assert sha256(
        PROTOCOL / "evaluation_protocol.json"
    ) == receipt["evaluation_protocol_sha256"]

    assert sha256(
        DATASET / "dataset_manifest.csv"
    ) == protocol["dataset"]["manifest_sha256"]

    assert config["architecture"] == "Unet"
    assert config["encoder"] == "resnet34"
    assert config["input_size"] == INPUT_SIZE
    assert config["evaluation_size"] == EVAL_SIZE
    assert config["threshold"] == THRESHOLD
    assert config["threshold_operator"] == ">"

    assert protocol["model"][
        "probability_threshold"
    ] == THRESHOLD

    assert protocol["preprocessing"][
        "roi"
    ] == "full_frame"

    assert protocol["model"][
        "threshold_tuning"
    ] is False

    return receipt, protocol


# ==========================================
# 2. LOCKED MODEL LOADING
# ==========================================

def load_model(device):

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None
    )

    state = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state,
        strict=True
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    assert parameters == 24436369

    model.to(device)
    model.eval()

    print("Model: U-Net + ResNet34")
    print("Parameters:", parameters)
    print("Checkpoint loading: PASS")
    print("Device:", device)

    return model


# ==========================================
# 3. LOCKED PREPROCESSING
# ==========================================

def preprocess(image, device):

    assert image.dtype == np.uint8
    assert image.ndim == 3
    assert image.shape[2] == 3

    resized = cv2.resize(
        image,
        (EVAL_SIZE, EVAL_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        resized,
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    rgb = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    normalized = (
        rgb.astype(np.float32) / 255.0
        - MEAN
    ) / STD

    tensor = torch.from_numpy(
        np.ascontiguousarray(
            normalized.transpose(2, 0, 1)
        )
    ).unsqueeze(0)

    return tensor.to(device)


# ==========================================
# 4. INFERENCE
# ==========================================

@torch.inference_mode()
def predict(model, image, device):

    synchronize(device)
    started = time.perf_counter()

    tensor = preprocess(image, device)

    synchronize(device)
    prepared = time.perf_counter()

    logits = model(tensor)

    synchronize(device)
    forwarded = time.perf_counter()

    assert tuple(logits.shape) == (
        1, 1, INPUT_SIZE, INPUT_SIZE
    )

    probabilities = torch.sigmoid(logits)

    probabilities = F.interpolate(
        probabilities,
        size=(EVAL_SIZE, EVAL_SIZE),
        mode="bilinear",
        align_corners=False
    )

    probabilities = (
        probabilities[0, 0]
        .cpu()
        .numpy()
    )

    assert np.isfinite(
        probabilities
    ).all()

    assert probabilities.min() >= 0
    assert probabilities.max() <= 1

    # Strictly greater than 0.70.
    # No morphology or minimum-pixel filter.

    mask = probabilities > THRESHOLD

    synchronize(device)
    finished = time.perf_counter()

    timings = {
        "preprocessing_ms": (
            prepared - started
        ) * 1000,
        "forward_ms": (
            forwarded - prepared
        ) * 1000,
        "postprocessing_ms": (
            finished - forwarded
        ) * 1000,
        "inference_pipeline_ms": (
            finished - started
        ) * 1000
    }

    return mask, probabilities, timings


# ==========================================
# 5. PIXEL AND COVERAGE METRICS
# ==========================================

def calculate_image_metrics(gt, pred):

    gt = gt.astype(bool)
    pred = pred.astype(bool)

    assert gt.shape == (
        EVAL_SIZE, EVAL_SIZE
    )

    assert pred.shape == gt.shape

    tp = int(np.count_nonzero(gt & pred))
    fp = int(np.count_nonzero(~gt & pred))
    fn = int(np.count_nonzero(gt & ~pred))
    tn = int(np.count_nonzero(~gt & ~pred))

    assert tp + fp + fn + tn == TOTAL_PIXELS

    gt_pixels = tp + fn
    pred_pixels = tp + fp

    gt_coverage = (
        100.0 * gt_pixels / TOTAL_PIXELS
    )

    pred_coverage = (
        100.0 * pred_pixels / TOTAL_PIXELS
    )

    error = pred_coverage - gt_coverage

    return {
        "gt_pixels": gt_pixels,
        "predicted_pixels": pred_pixels,
        "gt_coverage_percent": gt_coverage,
        "predicted_coverage_percent": pred_coverage,
        "coverage_error_pp": error,
        "absolute_error_pp": abs(error),
        "squared_error_pp": error ** 2,
        "TP_pixels": tp,
        "FP_pixels": fp,
        "FN_pixels": fn,
        "TN_pixels": tn,
        "iou": ratio(tp, tp + fp + fn),
        "dice": ratio(
            2 * tp,
            2 * tp + fp + fn
        ),
        "pixel_precision": ratio(tp, tp + fp),
        "pixel_recall": ratio(tp, tp + fn),
        "gt_present": gt_pixels > 0,
        "predicted_present": pred_pixels > 0,
        "empty_image_false_positive": (
            gt_pixels == 0
            and pred_pixels > 0
        )
    }


def mean_or_none(values):

    values = pd.Series(values).dropna()

    if len(values) == 0:
        return None

    return float(values.mean())


def summarize(df, name):

    tp = int(df["TP_pixels"].sum())
    fp = int(df["FP_pixels"].sum())
    fn = int(df["FN_pixels"].sum())
    tn = int(df["TN_pixels"].sum())

    assert (
        tp + fp + fn + tn
        == len(df) * TOTAL_PIXELS
    )

    positive = df[df["gt_pixels"] > 0]
    empty = df[df["gt_pixels"] == 0]

    false_positive_images = int(
        empty["empty_image_false_positive"].sum()
    )

    detected_positive_images = int(
        positive["predicted_present"].sum()
    )

    errors = df["coverage_error_pp"].to_numpy()

    result = {
        "configuration": name,
        "images": len(df),
        "positive_images": len(positive),
        "empty_images": len(empty),
        "mean_gt_coverage": float(
            df["gt_coverage_percent"].mean()
        ),
        "mean_predicted_coverage": float(
            df["predicted_coverage_percent"].mean()
        ),
        "coverage_mae_pp": float(
            np.abs(errors).mean()
        ),
        "coverage_rmse_pp": float(
            np.sqrt(np.mean(errors ** 2))
        ),
        "coverage_bias_pp": float(
            errors.mean()
        ),
        "maximum_absolute_error_pp": float(
            np.abs(errors).max()
        ),
        "median_absolute_error_pp": float(
            np.median(np.abs(errors))
        ),
        "positive_image_mae_pp": mean_or_none(
            positive["absolute_error_pp"]
        ),
        "empty_image_mae_pp": mean_or_none(
            empty["absolute_error_pp"]
        ),
        "positive_image_mean_iou": mean_or_none(
            positive["iou"]
        ),
        "positive_image_mean_dice": mean_or_none(
            positive["dice"]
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
        "pixel_accuracy": ratio(
            tp + tn, tp + tn + fp + fn
        ),
        "empty_image_false_positive_count": (
            false_positive_images
        ),
        "empty_image_false_positive_rate": ratio(
            false_positive_images,
            len(empty)
        ),
        "positive_image_detection_rate": ratio(
            detected_positive_images,
            len(positive)
        )
    }

    if "forward_ms" in df.columns:

        for field in [
            "preprocessing_ms",
            "forward_ms",
            "postprocessing_ms",
            "inference_pipeline_ms"
        ]:

            values = df[field].to_numpy()

            result[f"mean_{field}"] = float(
                values.mean()
            )

            result[f"median_{field}"] = float(
                np.median(values)
            )

            result[f"p95_{field}"] = float(
                np.percentile(values, 95)
            )

        result["estimated_forward_fps"] = (
            1000 / result["mean_forward_ms"]
        )

        result["estimated_pipeline_fps"] = (
            1000 /
            result["mean_inference_pipeline_ms"]
        )

    return result


# ==========================================
# 6. NON-AI BASELINES
# ==========================================

def build_baseline(df, full=False):

    records = []

    for row in df.itertuples(index=False):

        gt_pixels = int(row.gt_pixels)

        if full:

            tp = gt_pixels
            fp = TOTAL_PIXELS - gt_pixels
            fn = 0
            tn = 0

        else:

            tp = 0
            fp = 0
            fn = gt_pixels
            tn = TOTAL_PIXELS - gt_pixels

        gt_coverage = (
            100 * gt_pixels / TOTAL_PIXELS
        )

        predicted_coverage = (
            100.0 if full else 0.0
        )

        error = (
            predicted_coverage - gt_coverage
        )

        records.append({
            "sample_id": row.sample_id,
            "gt_pixels": gt_pixels,
            "predicted_pixels": tp + fp,
            "gt_coverage_percent": gt_coverage,
            "predicted_coverage_percent": (
                predicted_coverage
            ),
            "coverage_error_pp": error,
            "absolute_error_pp": abs(error),
            "TP_pixels": tp,
            "FP_pixels": fp,
            "FN_pixels": fn,
            "TN_pixels": tn,
            "iou": ratio(
                tp, tp + fp + fn
            ),
            "dice": ratio(
                2 * tp, 2 * tp + fp + fn
            ),
            "gt_present": gt_pixels > 0,
            "predicted_present": full,
            "empty_image_false_positive": (
                full and gt_pixels == 0
            )
        })

    return pd.DataFrame(records)


# ==========================================
# 7. VISUALIZATION
# ==========================================

def save_preview(
    image, gt, pred, probabilities,
    metrics, destination
):

    rgb = cv2.cvtColor(
        cv2.resize(
            image,
            (EVAL_SIZE, EVAL_SIZE)
        ),
        cv2.COLOR_BGR2RGB
    )

    overlay = rgb.copy()

    overlay[pred] = (
        0.55 * rgb[pred]
        + 0.45 * np.array([0, 255, 0])
    ).astype(np.uint8)

    error_map = np.zeros(
        (EVAL_SIZE, EVAL_SIZE, 3),
        dtype=np.uint8
    )

    error_map[gt & pred] = [0, 200, 0]
    error_map[~gt & pred] = [255, 50, 50]
    error_map[gt & ~pred] = [50, 100, 255]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(13, 9)
    )

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Original")

    axes[0, 1].imshow(
        gt, cmap="gray",
        vmin=0, vmax=1
    )

    axes[0, 1].set_title(
        "Ground truth: "
        f"{metrics['gt_coverage_percent']:.2f}%"
    )

    axes[0, 2].imshow(
        pred, cmap="gray",
        vmin=0, vmax=1
    )

    axes[0, 2].set_title(
        "Prediction: "
        f"{metrics['predicted_coverage_percent']:.2f}%"
    )

    axes[1, 0].imshow(
        probabilities,
        cmap="viridis",
        vmin=0, vmax=1
    )

    axes[1, 0].set_title(
        "Foreground sigmoid scores"
    )

    axes[1, 1].imshow(overlay)
    axes[1, 1].set_title(
        "Predicted seagrass overlay"
    )

    axes[1, 2].imshow(error_map)
    axes[1, 2].set_title(
        "Green: TP | Red: FP | Blue: FN"
    )

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        f"{metrics['sample_id']} | "
        f"Absolute error: "
        f"{metrics['absolute_error_pp']:.2f} pp"
    )

    fig.tight_layout()

    fig.savefig(
        destination,
        dpi=130
    )

    plt.close(fig)


def save_charts(df, summary, output):

    # Coverage scatter plot

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.scatter(
        df["gt_coverage_percent"],
        df["predicted_coverage_percent"],
        alpha=0.35,
        s=15
    )

    ax.plot(
        [0, 100],
        [0, 100],
        linestyle="--",
        label="Perfect prediction"
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    ax.set_xlabel("Ground-truth coverage (%)")
    ax.set_ylabel("Predicted coverage (%)")
    ax.set_title("External coverage agreement")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output / "coverage_scatter.png",
        dpi=180
    )

    plt.close(fig)

    # Signed coverage errors

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.hist(
        df["coverage_error_pp"],
        bins=30,
        edgecolor="black"
    )

    ax.axvline(
        0,
        linestyle="--"
    )

    ax.set_xlabel(
        "Predicted minus reference coverage (pp)"
    )

    ax.set_ylabel("Images")
    ax.set_title("Coverage error distribution")

    fig.tight_layout()

    fig.savefig(
        output / "coverage_error_histogram.png",
        dpi=180
    )

    plt.close(fig)

    # Baseline comparison

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    names = [
        "Empty mask",
        "Full mask",
        "V4B"
    ]

    values = [
        summary["empty_mask"]["coverage_mae_pp"],
        summary["full_mask"]["coverage_mae_pp"],
        summary["V4B"]["coverage_mae_pp"]
    ]

    bars = ax.bar(names, values)

    ax.bar_label(
        bars,
        fmt="%.2f"
    )

    ax.set_ylabel("Coverage MAE (pp)")
    ax.set_title(
        "External coverage baseline comparison"
    )

    ax.set_ylim(
        0,
        max(values) * 1.15 + 0.01
    )

    fig.tight_layout()

    fig.savefig(
        output / "baseline_comparison.png",
        dpi=180
    )

    plt.close(fig)

    # Latency distribution

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.hist(
        df["inference_pipeline_ms"],
        bins=30,
        edgecolor="black"
    )

    ax.set_xlabel("Inference pipeline latency (ms)")
    ax.set_ylabel("Images")
    ax.set_title("Inference latency distribution")

    fig.tight_layout()

    fig.savefig(
        output / "latency_distribution.png",
        dpi=180
    )

    plt.close(fig)


# ==========================================
# 8. MAIN EVALUATION
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true"
    )

    args = parser.parse_args()

    started = time.perf_counter()

    print("=" * 75)
    print("OCEAN-NET — EXTERNAL SEAGRASS EVALUATION")
    print("=" * 75)

    print("Pilot:", args.pilot)

    receipt, protocol = verify_protocol()

    print("Locked protocol integrity: PASS")

    source_paths = [
        CHECKPOINT,
        LOCK / "model_config.json",
        PROTOCOL / "approval_receipt.json",
        PROTOCOL / "evaluation_protocol.json",
        PROTOCOL / "evaluation_manifest.csv",
        DATASET / "dataset_manifest.csv",
        DATASET / "dataset_provenance.json"
    ]

    source_hashes = {
        path: sha256(path)
        for path in source_paths
    }

    manifest = pd.read_csv(
        PROTOCOL / "evaluation_manifest.csv"
    ).sort_values("source_index")

    assert len(manifest) == 1204

    if args.pilot:
        manifest = manifest.head(12).copy()

    expected_images = (
        12 if args.pilot else 1204
    )

    assert len(manifest) == expected_images

    output_name = (
        "external_seagrass_evaluation_pilot"
        if args.pilot
        else "external_seagrass_evaluation_full"
    )

    output = ROOT / "runs" / output_name

    if output.exists():

        output = output.with_name(
            output.name + "_" +
            datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )
        )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    previews = output / "previews"
    previews.mkdir()

    mask_output = output / "predicted_masks"
    mask_output.mkdir()

    device = select_device()

    print("\n--- MODEL LOADING ---")

    model = load_model(device)

    # Fixed warmup using first selected image.
    # Excluded from measured inference latency.

    first = manifest.iloc[0]

    warmup_image = cv2.imread(
        str(DATASET / "images" / first["image"])
    )

    assert warmup_image is not None

    print("\n--- WARMUP ---")

    for _ in range(3):
        predict(
            model,
            warmup_image,
            device
        )

    print("Warmup completed: 3 runs")

    # Preview selection is based on ground truth,
    # not model performance.

    sorted_coverage = manifest.sort_values(
        "evaluation_coverage_percent"
    )

    preview_indices = np.linspace(
        0,
        len(sorted_coverage) - 1,
        min(12, len(sorted_coverage)),
        dtype=int
    )

    preview_ids = set(
        sorted_coverage.iloc[
            preview_indices
        ]["sample_id"]
    )

    results = []

    print("\n--- MEASURED INFERENCE ---")

    for index, row in enumerate(
        manifest.itertuples(index=False),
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

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
        )

        gt_native = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        assert image is not None
        assert gt_native is not None

        assert image.shape == (576, 1024, 3)
        assert gt_native.shape == (576, 1024)

        assert set(
            np.unique(gt_native).tolist()
        ).issubset({0, 1})

        gt = cv2.resize(
            gt_native,
            (EVAL_SIZE, EVAL_SIZE),
            interpolation=cv2.INTER_NEAREST
        ) == 1

        assert int(gt.sum()) == int(
            row.evaluation_foreground_pixels
        )

        pred, probabilities, timings = predict(
            model,
            image,
            device
        )

        metrics = calculate_image_metrics(
            gt, pred
        )

        assert abs(
            metrics["gt_coverage_percent"]
            - row.evaluation_coverage_percent
        ) < 1e-8

        metrics.update({
            "sample_id": row.sample_id,
            "source_index": int(row.source_index),
            "coverage_category": (
                row.coverage_category
            ),
            "include_duplicate_sensitivity": bool(
                row.include_duplicate_sensitivity
            ),
            **timings
        })

        results.append(metrics)

        # Store masks as lossless binary PNG.
        # Values 0 and 255 are for display/storage.

        saved = cv2.imwrite(
            str(
                mask_output /
                f"{row.sample_id}.png"
            ),
            pred.astype(np.uint8) * 255
        )

        assert saved

        if row.sample_id in preview_ids:

            save_preview(
                image,
                gt,
                pred,
                probabilities,
                metrics,
                previews /
                f"{row.sample_id}.png"
            )

        if (
            args.pilot
            or index % 25 == 0
            or index == 1
            or index == expected_images
        ):

            print(
                f"[{index}/{expected_images}] "
                f"{row.sample_id} | "
                f"GT={metrics['gt_coverage_percent']:.2f}% | "
                f"Pred={metrics['predicted_coverage_percent']:.2f}% | "
                f"Error={metrics['absolute_error_pp']:.2f} pp | "
                f"Latency={timings['inference_pipeline_ms']:.2f} ms",
                flush=True
            )

    df = pd.DataFrame(results)

    assert len(df) == expected_images
    assert df["sample_id"].is_unique

    df.to_csv(
        output / "per_image_metrics.csv",
        index=False
    )

    # ======================================
    # 9. PRIMARY AND BASELINE RESULTS
    # ======================================

    empty_df = build_baseline(
        df, full=False
    )

    full_df = build_baseline(
        df, full=True
    )

    summaries = {
        "V4B": summarize(df, "V4B"),
        "empty_mask": summarize(
            empty_df, "empty_mask"
        ),
        "full_mask": summarize(
            full_df, "full_mask"
        )
    }

    model_mae = summaries[
        "V4B"
    ]["coverage_mae_pp"]

    empty_mae = summaries[
        "empty_mask"
    ]["coverage_mae_pp"]

    improvement = (
        100 * (empty_mae - model_mae)
        / empty_mae
        if empty_mae > 0
        else None
    )

    summaries["V4B"][
        "mae_reduction_vs_empty_percent"
    ] = improvement

    if not args.pilot:

        approved = pd.read_csv(
            PROTOCOL / "baseline_metrics.csv"
        )

        for name in [
            "empty_mask",
            "full_mask"
        ]:

            old = approved[
                approved["baseline"] == name
            ].iloc[0]

            for field in [
                "coverage_mae_pp",
                "coverage_rmse_pp",
                "coverage_bias_pp",
                "global_iou",
                "global_dice"
            ]:

                assert abs(
                    float(old[field])
                    - summaries[name][field]
                ) < 1e-8

            for field in [
                "TP_pixels",
                "FP_pixels",
                "FN_pixels",
                "TN_pixels"
            ]:

                assert int(old[field]) == (
                    summaries[name][field]
                )

        print("Baseline consistency: PASS")

    pd.DataFrame(
        summaries.values()
    ).to_csv(
        output / "configuration_summary.csv",
        index=False
    )

    write_json(
        output / "evaluation_summary.json",
        summaries
    )

    # ======================================
    # 10. COVERAGE STRATIFICATION
    # ======================================

    category_results = []

    for category, group in df.groupby(
        "coverage_category"
    ):

        result = summarize(
            group,
            str(category)
        )

        category_results.append(result)

    pd.DataFrame(
        category_results
    ).to_csv(
        output / "coverage_category_metrics.csv",
        index=False
    )

    df.sort_values(
        "absolute_error_pp",
        ascending=False
    ).head(20).to_csv(
        output / "largest_coverage_errors.csv",
        index=False
    )

    # ======================================
    # 11. DUPLICATE SENSITIVITY ANALYSIS
    # ======================================

    sensitivity = None

    if not args.pilot:

        reduced = df[
            df["include_duplicate_sensitivity"]
        ].copy()

        assert len(reduced) == 1203

        excluded = set(
            df["sample_id"]
        ) - set(
            reduced["sample_id"]
        )

        assert excluded == {"L4S_01194"}

        sensitivity = {
            "primary": summaries["V4B"],
            "sensitivity": summarize(
                reduced,
                "V4B_duplicate_sensitivity"
            ),
            "sensitivity_empty_baseline": summarize(
                build_baseline(reduced, full=False),
                "empty_mask_sensitivity"
            ),
            "sensitivity_full_baseline": summarize(
                build_baseline(reduced, full=True),
                "full_mask_sensitivity"
            ),
            "excluded_sample": "L4S_01194"
        }

        sensitivity["mae_change_pp"] = (
            sensitivity["sensitivity"][
                "coverage_mae_pp"
            ] - model_mae
        )

        sensitivity["global_iou_change"] = (
            sensitivity["sensitivity"]["global_iou"]
            - summaries["V4B"]["global_iou"]
        )

        write_json(
            output / "duplicate_sensitivity.json",
            sensitivity
        )

    save_charts(
        df,
        summaries,
        output
    )

    # ======================================
    # 12. FINAL INTEGRITY
    # ======================================

    for path, expected in source_hashes.items():

        assert sha256(path) == expected, path

    for row in manifest.itertuples(index=False):

        assert sha256(
            DATASET / "images" / row.image
        ) == row.image_sha256

        assert sha256(
            DATASET / "masks" / row.mask
        ) == row.mask_sha256

    assert len(
        list(mask_output.glob("*.png"))
    ) == expected_images

    assert sha256(CHECKPOINT) == EXPECTED_HASH

    final_receipt = {
        "project": "OCEAN-NET",
        "experiment": (
            "V4B_external_L4S_diagnostic"
        ),
        "pilot": args.pilot,
        "device": str(device),
        "images": expected_images,
        "measured_inference_runs": len(df),
        "warmup_runs": 3,
        "threshold": THRESHOLD,
        "threshold_operator": ">",
        "input_size": INPUT_SIZE,
        "evaluation_size": EVAL_SIZE,
        "roi": "full_frame",
        "checkpoint_integrity": "PASS",
        "protocol_integrity": "PASS",
        "dataset_integrity": "PASS",
        "baseline_consistency": (
            "PASS"
            if not args.pilot
            else "pilot_subset_only"
        ),
        "checkpoint_modified": False,
        "dataset_modified": False,
        "retraining": False,
        "threshold_tuning": False,
        "manual_annotation": False,
        "postprocessing_tuning": False,
        "independent_blind_test": False,
        "session_independence_verified": False,
        "species_compatibility_verified": False,
        "development_roi_equivalent": False,
        "image_decoding_included_in_latency": False,
        "visualization_included_in_latency": False,
        "mask_saving_included_in_latency": False,
        "duplicate_sensitivity_completed": (
            sensitivity is not None
        ),
        "summary": summaries,
        "elapsed_seconds": (
            time.perf_counter() - started
        ),
        "completed": True
    }

    write_json(
        output / "evaluation_receipt.json",
        final_receipt
    )

    # ======================================
    # 13. TERMINAL RESULTS
    # ======================================

    print("\n--- CONFIGURATION COMPARISON ---")

    columns = [
        "configuration",
        "coverage_mae_pp",
        "coverage_rmse_pp",
        "coverage_bias_pp",
        "global_iou",
        "global_dice",
        "pixel_precision",
        "pixel_recall"
    ]

    print(
        pd.DataFrame(
            summaries.values()
        )[columns].to_string(index=False)
    )

    print("\n--- V4B DETAILED RESULTS ---")

    for key, value in summaries["V4B"].items():

        if isinstance(value, float):
            print(f"{key:42s} {value:.6f}")

        else:
            print(f"{key:42s} {value}")

    print("\n--- COVERAGE CATEGORY RESULTS ---")

    print(
        pd.DataFrame(category_results)[[
            "configuration",
            "images",
            "coverage_mae_pp",
            "coverage_bias_pp",
            "global_iou",
            "global_dice"
        ]].to_string(index=False)
    )

    if sensitivity is not None:

        print("\n--- DUPLICATE SENSITIVITY ---")

        print(
            "Primary MAE:",
            model_mae
        )

        print(
            "Sensitivity MAE:",
            sensitivity["sensitivity"][
                "coverage_mae_pp"
            ]
        )

        print(
            "MAE change pp:",
            sensitivity["mae_change_pp"]
        )

        print(
            "Global IoU change:",
            sensitivity["global_iou_change"]
        )

    print("\n" + "=" * 75)
    print("EXTERNAL SEAGRASS EVALUATION COMPLETED")
    print("=" * 75)

    print("Pilot:", args.pilot)
    print("Images:", len(df))
    print("Measured inference runs:", len(df))
    print("Checkpoint integrity: PASS")
    print("Protocol integrity: PASS")
    print("Dataset integrity: PASS")
    print("Retraining: NO")
    print("Threshold tuning: NO")
    print("Manual annotation: NO")
    print("Independent blind test: NO")

    print(
        "Duplicate sensitivity:",
        "COMPLETED"
        if sensitivity is not None
        else "NOT APPLICABLE TO PILOT"
    )

    print(
        "Elapsed seconds:",
        round(
            time.perf_counter() - started,
            2
        )
    )

    print("Output:", output)
    print("=" * 75)


if __name__ == "__main__":
    main()
