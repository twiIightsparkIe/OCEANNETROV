
from pathlib import Path
import hashlib
import json
import time

import cv2
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "dataset/seagrass_experiments_v4"

RUNS = ROOT / "runs"

OUTPUT = RUNS / "seagrass_v4_threshold_optimization"

INPUT_SIZE = 512
EVALUATION_SIZE = 640

THRESHOLDS = [
    round(float(t), 2)
    for t in np.arange(0.10, 0.901, 0.05)
]

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

MODELS = {
    "V2_R": RUNS / "seagrass_v4_v2_r",
    "V4A": RUNS / "seagrass_v4_v4a",
    "V4B": RUNS / "seagrass_v4_v4b"
}

EXPECTED_INITIAL_HASH = (
    "1b97e845a372be7c68bededc741a93a9bf"
    "0e66443b7403de3f6467dd563c1b52"
)

EXPECTED_WEIGHTS = {
    "V2_R": (
        "ba67a77a7fb8d3388fddc70f703e62007"
        "76cc3f8397c16443348a3214c3ca6fa"
    ),
    "V4A": (
        "e5a59f8ab4e2f0361bcd1435c73236096"
        "9c10f261846f3cf4f508ddb295b9edc"
    ),
    "V4B": (
        "43c9f0e17ab003b7f841b5b4ee2f61012"
        "f1835b2982a07912fff3f32a97f8e62"
    )
}

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")

elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")

else:
    DEVICE = torch.device("cpu")


# ==================================================
# UTILITIES
# ==================================================

def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def pixel_hash(array):

    return hashlib.sha256(
        np.ascontiguousarray(
            array.astype(bool)
        ).tobytes()
    ).hexdigest()


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def synchronize():

    if DEVICE.type == "mps":
        torch.mps.synchronize()

    elif DEVICE.type == "cuda":
        torch.cuda.synchronize()


def safe_divide(a, b):

    return a / b if b else np.nan


def save_image(path, image):

    require(
        cv2.imwrite(str(path), image),
        f"Cannot save image: {path}"
    )


# ==================================================
# VERIFY MODEL INTEGRITY
# ==================================================

def verify_models():

    print("\n===== MODEL INTEGRITY =====")

    for name, directory in MODELS.items():

        weights = directory / "best.pt"

        require(
            weights.is_file(),
            f"Missing weights: {weights}"
        )

        require(
            sha256(weights) == EXPECTED_WEIGHTS[name],
            f"Checkpoint checksum mismatch: {name}"
        )

        summary = pd.read_csv(
            directory / "experiment_summary.csv"
        ).iloc[0]

        require(
            summary["initial_weights_hash"]
            == EXPECTED_INITIAL_HASH,
            f"Initial model mismatch: {name}"
        )

        require(
            summary["best_weights_sha256"]
            == EXPECTED_WEIGHTS[name],
            f"Summary checksum mismatch: {name}"
        )

        with open(
            directory / "training_config.json"
        ) as file:

            config = json.load(file)

        require(
            config["input_size"] == INPUT_SIZE,
            f"Input size mismatch: {name}"
        )

        require(
            config["historical_test_loaded"] is False,
            f"Historical test protocol violation: {name}"
        )

        require(
            config["supplementary_validation_loaded"]
            is False,
            f"Supplementary protocol violation: {name}"
        )

        print(
            f"{name} | Weights: PASS | "
            f"Initial identity: PASS"
        )


# ==================================================
# LOAD AND VERIFY COMMON VALIDATION
# ==================================================

def read_binary_mask(path):

    mask = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )

    require(
        mask is not None,
        f"Unreadable mask: {path}"
    )

    require(
        mask.ndim == 2,
        f"Non-single-channel mask: {path}"
    )

    require(
        set(np.unique(mask)).issubset({0, 255}),
        f"Non-binary mask: {path}"
    )

    return mask > 0


def load_validation():

    print("\n===== VALIDATION VERIFICATION =====")

    manifest = pd.read_csv(
        DATASET / "experiment_manifest.csv"
    )

    reference = None
    samples = []

    identity_columns = [
        "image",
        "frame_id",
        "session",
        "image_sha256",
        "mask_pixel_hash",
        "roi_pixel_hash"
    ]

    for experiment in MODELS:

        rows = manifest[
            (manifest["experiment"] == experiment)
            & (manifest["split"] == "valid")
        ].sort_values("image").reset_index(drop=True)

        require(
            len(rows) == 8,
            f"Expected 8 validation images: {experiment}"
        )

        require(
            rows["image"].nunique() == 8,
            f"Duplicate validation image: {experiment}"
        )

        require(
            rows["session"].nunique() == 7,
            f"Unexpected validation session count: {experiment}"
        )

        train = manifest[
            (manifest["experiment"] == experiment)
            & (manifest["split"] == "train")
        ]

        for column in [
            "session",
            "frame_id",
            "image_sha256"
        ]:

            overlap = (
                set(train[column])
                & set(rows[column])
            )

            require(
                not overlap,
                f"Train-validation overlap: "
                f"{experiment}, {column}"
            )

        current = rows[identity_columns]

        if reference is None:
            reference = current.copy()

        else:

            require(
                current.equals(reference),
                f"Validation identity mismatch: {experiment}"
            )

        directory = (
            DATASET / experiment / "valid"
        )

        for _, row in rows.iterrows():

            name = row["image"]
            stem = Path(name).stem

            image_path = (
                directory / "images" / name
            )

            mask_path = (
                directory / "seagrass_masks"
                / f"{stem}.png"
            )

            roi_path = (
                directory / "roi_masks"
                / f"{stem}.png"
            )

            require(
                sha256(image_path)
                == row["image_sha256"],
                f"Image hash mismatch: {name}"
            )

            gt = read_binary_mask(mask_path)
            roi = read_binary_mask(roi_path)

            require(
                pixel_hash(gt)
                == row["mask_pixel_hash"],
                f"Mask hash mismatch: {name}"
            )

            require(
                pixel_hash(roi)
                == row["roi_pixel_hash"],
                f"ROI hash mismatch: {name}"
            )

            image = cv2.imread(
                str(image_path)
            )

            require(
                image is not None,
                f"Unreadable image: {name}"
            )

            require(
                image.shape[:2] == gt.shape == roi.shape,
                f"Dimension mismatch: {name}"
            )

            require(
                roi.any(),
                f"Empty ROI: {name}"
            )

            require(
                not (gt & ~roi).any(),
                f"Seagrass outside ROI: {name}"
            )

            if experiment != "V2_R":
                continue

            image_640 = cv2.resize(
                image,
                (EVALUATION_SIZE, EVALUATION_SIZE),
                interpolation=cv2.INTER_LINEAR
            )

            gt_640 = cv2.resize(
                gt.astype(np.uint8),
                (EVALUATION_SIZE, EVALUATION_SIZE),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)

            roi_640 = cv2.resize(
                roi.astype(np.uint8),
                (EVALUATION_SIZE, EVALUATION_SIZE),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)

            require(
                roi_640.any(),
                f"Empty resized ROI: {name}"
            )

            gt_640 &= roi_640

            samples.append({
                "image": name,
                "session": row["session"],
                "frame_id": row["frame_id"],
                "bgr": image_640,
                "gt": gt_640,
                "roi": roi_640
            })

        print(
            f"{experiment} | Images: 8 | "
            f"Sessions: 7 | Integrity: PASS"
        )

    print("Common validation identity: PASS")
    print("Session overlap: NONE DETECTED")
    print("Historical test: NOT LOADED")
    print("Supplementary validation: NOT LOADED")

    return samples


# ==================================================
# PREPROCESSING
# ==================================================

def preprocess(image):

    image = cv2.resize(
        image,
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = image.astype(np.float32) / 255.0

    image = (image - MEAN) / STD

    image = np.ascontiguousarray(
        image.transpose(2, 0, 1)
    )

    return (
        torch.from_numpy(image)
        .unsqueeze(0)
        .to(DEVICE)
    )


# ==================================================
# MODEL LOADING
# ==================================================

def load_model(directory):

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1
    )

    state = torch.load(
        directory / "best.pt",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state,
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    return model


# ==================================================
# PROBABILITY MAP INFERENCE
# ==================================================

@torch.inference_mode()
def predict_probability(model, image):

    tensor = preprocess(image)

    synchronize()
    start = time.perf_counter()

    logits = model(tensor)

    synchronize()

    latency_ms = (
        time.perf_counter() - start
    ) * 1000.0

    probability = (
        torch.sigmoid(logits)
        .squeeze()
        .cpu()
        .numpy()
    )

    probability = cv2.resize(
        probability,
        (EVALUATION_SIZE, EVALUATION_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    require(
        np.isfinite(probability).all(),
        "Non-finite probability map"
    )

    return probability, latency_ms


# ==================================================
# PER-IMAGE METRICS
# ==================================================

def evaluate_mask(
    model_name,
    sample,
    probability,
    threshold
):

    gt = sample["gt"]
    roi = sample["roi"]

    pred = (
        probability > threshold
    ) & roi

    tp = int((pred & gt).sum())

    fp = int(
        (pred & ~gt & roi).sum()
    )

    fn = int(
        (~pred & gt & roi).sum()
    )

    roi_pixels = int(roi.sum())
    gt_pixels = int(gt.sum())
    pred_pixels = int(pred.sum())

    gt_coverage = (
        100.0 * gt_pixels / roi_pixels
    )

    pred_coverage = (
        100.0 * pred_pixels / roi_pixels
    )

    error = pred_coverage - gt_coverage

    return {
        "model": model_name,
        "threshold": threshold,
        "image": sample["image"],
        "frame_id": sample["frame_id"],
        "session": sample["session"],
        "roi_pixels": roi_pixels,
        "gt_pixels": gt_pixels,
        "pred_pixels": pred_pixels,
        "gt_coverage_percent": gt_coverage,
        "pred_coverage_percent": pred_coverage,
        "error_pp": error,
        "absolute_error_pp": abs(error),
        "iou": safe_divide(
            tp, tp + fp + fn
        ),
        "dice": safe_divide(
            2 * tp, 2 * tp + fp + fn
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "positive_image": int(gt_pixels > 0),
        "empty_false_positive": int(
            gt_pixels == 0 and pred_pixels > 0
        )
    }


# ==================================================
# AGGREGATE METRICS
# ==================================================

def summarize(group):

    tp = int(group["tp"].sum())
    fp = int(group["fp"].sum())
    fn = int(group["fn"].sum())

    mae = float(
        group["absolute_error_pp"].mean()
    )

    baseline = float(
        group["gt_coverage_percent"].mean()
    )

    positive = group[
        group["positive_image"] == 1
    ]

    session_mae = (
        group.groupby("session")[
            "absolute_error_pp"
        ].mean().mean()
    )

    return {
        "images": len(group),
        "sessions": group["session"].nunique(),
        "mae_pp": mae,
        "session_macro_mae_pp": session_mae,
        "rmse_pp": float(
            np.sqrt(
                np.mean(group["error_pp"] ** 2)
            )
        ),
        "bias_pp": float(
            group["error_pp"].mean()
        ),
        "max_absolute_error_pp": float(
            group["absolute_error_pp"].max()
        ),
        "mean_gt_coverage": baseline,
        "mean_pred_coverage": float(
            group["pred_coverage_percent"].mean()
        ),
        "mean_iou": group["iou"].mean(),
        "mean_dice": group["dice"].mean(),
        "positive_mean_iou": positive["iou"].mean(),
        "positive_mean_dice": positive["dice"].mean(),
        "global_iou": safe_divide(
            tp, tp + fp + fn
        ),
        "global_dice": safe_divide(
            2 * tp, 2 * tp + fp + fn
        ),
        "precision": safe_divide(
            tp, tp + fp
        ),
        "recall": safe_divide(
            tp, tp + fn
        ),
        "positive_images": int(
            group["positive_image"].sum()
        ),
        "empty_images": int(
            (group["positive_image"] == 0).sum()
        ),
        "empty_false_positives": int(
            group["empty_false_positive"].sum()
        ),
        "empty_baseline_mae_pp": baseline,
        "baseline_mae_reduction_percent": (
            100.0 * (1.0 - mae / baseline)
            if baseline > 0
            else np.nan
        )
    }


# ==================================================
# VISUALIZATION
# ==================================================

def overlay_mask(image, mask, roi, color):

    output = image.copy()

    output[mask] = (
        0.45 * image[mask]
        + 0.55 * np.array(color)
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        roi.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        output,
        contours,
        -1,
        (0, 255, 0),
        2
    )

    return output


def add_header(image, title, subtitle):

    header = np.full(
        (65, image.shape[1], 3),
        25,
        dtype=np.uint8
    )

    cv2.putText(
        header,
        title,
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        header,
        subtitle,
        (12, 49),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1
    )

    return np.vstack([header, image])


def create_visual_comparisons(
    samples,
    probabilities,
    candidates
):

    directory = OUTPUT / "visual_comparison"
    directory.mkdir()

    selected = {
        row["model"]: float(row["threshold"])
        for _, row in candidates.iterrows()
    }

    for index, sample in enumerate(samples):

        image = sample["bgr"]
        gt = sample["gt"]
        roi = sample["roi"]

        gt_coverage = (
            100.0 * gt.sum() / roi.sum()
        )

        original_panel = add_header(
            image,
            "Original image",
            f"Validation image {index:02d}"
        )

        gt_panel = add_header(
            overlay_mask(
                image, gt, roi, (255, 0, 255)
            ),
            "Reference annotation",
            f"Coverage: {gt_coverage:.2f}%"
        )

        panels = [
            original_panel,
            gt_panel
        ]

        for name in MODELS:

            threshold = selected[name]

            probability = probabilities[
                (name, sample["image"])
            ]

            pred = (
                probability > threshold
            ) & roi

            metrics = evaluate_mask(
                name,
                sample,
                probability,
                threshold
            )

            panel = add_header(
                overlay_mask(
                    image, pred, roi, (255, 200, 0)
                ),
                f"{name} | Threshold {threshold:.2f}",
                (
                    f"Pred: "
                    f"{metrics['pred_coverage_percent']:.2f}%"
                    f" | Error: {metrics['error_pp']:+.2f} pp"
                )
            )

            panels.append(panel)

        blank = np.zeros_like(panels[0])

        top = np.hstack(panels[:3])

        bottom = np.hstack(
            panels[3:] + [blank]
        )

        comparison = np.vstack(
            [top, bottom]
        )

        save_image(
            directory / f"comparison_{index:02d}.jpg",
            comparison
        )


# ==================================================
# MAIN
# ==================================================

def main():

    print(
        "===== OCEAN-NET V4 "
        "THRESHOLD OPTIMIZATION ====="
    )

    print("Device:", DEVICE)
    print("Input size:", INPUT_SIZE)
    print("Evaluation size:", EVALUATION_SIZE)
    print("Thresholds:", THRESHOLDS)

    require(
        not OUTPUT.exists(),
        f"Output already exists: {OUTPUT}"
    )

    verify_models()

    samples = load_validation()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    probability_directory = (
        OUTPUT / "probability_maps"
    )

    probability_directory.mkdir()

    records = []
    complexity_records = []
    probabilities = {}

    start = time.perf_counter()

    # ----------------------------------------------
    # INFERENCE AND THRESHOLD SWEEP
    # ----------------------------------------------

    for name, directory in MODELS.items():

        print(f"\n===== EVALUATING {name} =====")

        model = load_model(directory)

        parameters = sum(
            p.numel()
            for p in model.parameters()
        )

        # Warm up the inference device.

        for _ in range(5):

            predict_probability(
                model,
                samples[0]["bgr"]
            )

        model_output = (
            probability_directory / name
        )

        model_output.mkdir()

        latencies = []

        for index, sample in enumerate(samples):

            probability, latency = (
                predict_probability(
                    model,
                    sample["bgr"]
                )
            )

            probabilities[
                (name, sample["image"])
            ] = probability

            latencies.append(latency)

            np.save(
                model_output
                / f"{Path(sample['image']).stem}.npy",
                probability
            )

            for threshold in THRESHOLDS:

                records.append(
                    evaluate_mask(
                        name,
                        sample,
                        probability,
                        threshold
                    )
                )

            print(
                f"Image {index:02d} | "
                f"Latency: {latency:.2f} ms | "
                f"17 thresholds: PASS"
            )

        mean_latency = float(
            np.mean(latencies)
        )

        complexity_records.append({
            "model": name,
            "parameters": parameters,
            "checkpoint_size_mib": (
                (directory / "best.pt")
                .stat().st_size / 1024 ** 2
            ),
            "mean_forward_latency_ms": mean_latency,
            "median_forward_latency_ms": float(
                np.median(latencies)
            ),
            "estimated_forward_fps": (
                1000.0 / mean_latency
            ),
            "device": str(DEVICE)
        })

        del model

        if DEVICE.type == "mps":
            torch.mps.empty_cache()

        elif DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # ----------------------------------------------
    # VERIFY EVALUATION COUNTS
    # ----------------------------------------------

    per_image = pd.DataFrame(records)

    require(
        len(per_image) == 408,
        "Expected 408 image-threshold evaluations"
    )

    require(
        not per_image.duplicated(
            ["model", "threshold", "image"]
        ).any(),
        "Duplicate evaluation records"
    )

    per_image.to_csv(
        OUTPUT / "per_image_results.csv",
        index=False
    )

    summaries = []

    for (name, threshold), group in (
        per_image.groupby(["model", "threshold"])
    ):

        require(
            len(group) == 8,
            "Incomplete validation evaluation"
        )

        summaries.append({
            "model": name,
            "threshold": threshold,
            **summarize(group)
        })

    summary = pd.DataFrame(summaries)

    require(
        len(summary) == 51,
        "Expected 51 model-threshold combinations"
    )

    summary.to_csv(
        OUTPUT / "threshold_summary.csv",
        index=False
    )

    # ----------------------------------------------
    # SELECT BEST THRESHOLDS
    # ----------------------------------------------

    coverage_candidates = (
        summary.sort_values(
            [
                "mae_pp",
                "global_iou",
                "threshold"
            ],
            ascending=[True, False, True]
        )
        .groupby("model", sort=False)
        .head(1)
        .reset_index(drop=True)
    )

    segmentation_candidates = (
        summary.sort_values(
            [
                "global_iou",
                "mae_pp",
                "threshold"
            ],
            ascending=[False, True, True]
        )
        .groupby("model", sort=False)
        .head(1)
        .reset_index(drop=True)
    )

    fixed_threshold = summary[
        np.isclose(summary["threshold"], 0.5)
    ].copy()

    fixed_threshold.to_csv(
        OUTPUT / "fixed_threshold_comparison.csv",
        index=False
    )

    coverage_candidates.to_csv(
        OUTPUT / "best_coverage_thresholds.csv",
        index=False
    )

    segmentation_candidates.to_csv(
        OUTPUT / "best_segmentation_thresholds.csv",
        index=False
    )

    # ----------------------------------------------
    # FINAL COVERAGE RANKING
    # ----------------------------------------------

    ranking = coverage_candidates.sort_values(
        ["mae_pp", "global_iou", "threshold"],
        ascending=[True, False, True]
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "rank",
        np.arange(1, len(ranking) + 1)
    )

    ranking.to_csv(
        OUTPUT / "coverage_ranking.csv",
        index=False
    )

    complexity = pd.DataFrame(
        complexity_records
    )

    complexity.to_csv(
        OUTPUT / "model_complexity.csv",
        index=False
    )

    # ----------------------------------------------
    # OPTIMIZATION IMPROVEMENT
    # ----------------------------------------------

    improvement = fixed_threshold[
        [
            "model",
            "mae_pp",
            "bias_pp",
            "global_iou"
        ]
    ].merge(
        coverage_candidates[
            [
                "model",
                "threshold",
                "mae_pp",
                "bias_pp",
                "global_iou"
            ]
        ],
        on="model",
        suffixes=("_fixed", "_optimized")
    )

    improvement["mae_reduction_pp"] = (
        improvement["mae_pp_fixed"]
        - improvement["mae_pp_optimized"]
    )

    improvement["mae_reduction_percent"] = (
        100.0
        * improvement["mae_reduction_pp"]
        / improvement["mae_pp_fixed"]
    )

    improvement.to_csv(
        OUTPUT / "threshold_improvement.csv",
        index=False
    )

    # ----------------------------------------------
    # SAVE VISUAL COMPARISONS
    # ----------------------------------------------

    create_visual_comparisons(
        samples,
        probabilities,
        coverage_candidates
    )

    # ----------------------------------------------
    # PRINT RESULTS
    # ----------------------------------------------

    columns = [
        "model",
        "threshold",
        "mae_pp",
        "rmse_pp",
        "bias_pp",
        "mean_iou",
        "global_iou",
        "global_dice",
        "precision",
        "recall",
        "empty_false_positives"
    ]

    print("\n===== FIXED THRESHOLD 0.50 =====")

    print(
        fixed_threshold[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n===== BEST COVERAGE THRESHOLDS =====")

    print(
        coverage_candidates[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n===== BEST SEGMENTATION THRESHOLDS =====")

    print(
        segmentation_candidates[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n===== THRESHOLD IMPROVEMENT =====")

    print(
        improvement.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n===== FINAL COVERAGE RANKING =====")

    print(
        ranking[
            ["rank"] + columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n===== MODEL COMPLEXITY =====")

    print(
        complexity.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    winner = ranking.iloc[0]

    elapsed = (
        time.perf_counter() - start
    )

    config = {
        "project": "OCEAN-NET",
        "stage": "V4_threshold_optimization",
        "device": str(DEVICE),
        "input_size": INPUT_SIZE,
        "evaluation_size": EVALUATION_SIZE,
        "thresholds": THRESHOLDS,
        "threshold_operator": ">",
        "image_preprocessing": (
            "original_to_640_then_to_512"
        ),
        "probability_resize": (
            "bilinear_before_threshold"
        ),
        "mask_resize": "nearest_neighbor",
        "roi_method": "manual_reference_roi",
        "checkpoint_selection": (
            "minimum_training_validation_loss"
        ),
        "coverage_selection": (
            "minimum_MAE_then_maximum_global_IoU"
            "_then_lower_threshold"
        ),
        "segmentation_selection": (
            "maximum_global_IoU_then_minimum_MAE"
            "_then_lower_threshold"
        ),
        "model_checksums": EXPECTED_WEIGHTS,
        "initial_weights_hash": EXPECTED_INITIAL_HASH,
        "validation_images": 8,
        "validation_sessions": 7,
        "model_threshold_combinations": 51,
        "image_threshold_evaluations": 408,
        "historical_test_loaded": False,
        "supplementary_validation_loaded": False,
        "independent_test_available": False,
        "final_model_locked": False,
        "provisional_candidate": str(winner["model"]),
        "provisional_threshold": float(
            winner["threshold"]
        ),
        "provisional_mae_pp": float(
            winner["mae_pp"]
        ),
        "elapsed_seconds": elapsed
    }

    with open(
        OUTPUT / "evaluation_config.json",
        "w"
    ) as file:

        json.dump(
            config,
            file,
            indent=4
        )

    print("\n===== PROVISIONAL BEST CANDIDATE =====")

    print("Model:", winner["model"])
    print("Threshold:", winner["threshold"])
    print("MAE (pp):", winner["mae_pp"])
    print("RMSE (pp):", winner["rmse_pp"])
    print("Bias (pp):", winner["bias_pp"])
    print("Global IoU:", winner["global_iou"])
    print("Global Dice:", winner["global_dice"])

    print("\n===== FINAL STATUS =====")

    print("Model integrity: PASS")
    print("Initial model identity: PASS")
    print("Common validation identity: PASS")
    print("Models evaluated: 3")
    print("Thresholds per model: 17")
    print("Image-threshold evaluations: 408")
    print("Model-threshold combinations: 51")
    print("Historical test: NOT LOADED")
    print("Supplementary validation: NOT LOADED")
    print("Original checkpoints: PRESERVED")
    print("Independent test: NOT AVAILABLE")
    print("Final model: NOT LOCKED")

    print(
        f"Evaluation duration: {elapsed:.2f} seconds"
    )

    print("\nOutput:", OUTPUT)

    print("\nV4 THRESHOLD OPTIMIZATION COMPLETED")


if __name__ == "__main__":

    main()
