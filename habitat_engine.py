from pathlib import Path
from datetime import datetime
import argparse
import json
import time
import math

import cv2
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp

import coral_v3_pipeline as coral
from benchmark_coral_v3_latency import infer

ROOT = Path(__file__).resolve().parent
CORAL = ROOT / "runs/coral_v3_locked"
SEAGRASS = ROOT / "runs/seagrass_v4_locked"

CLASSES = coral.CLASS_NAMES
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)

SEAGRASS_HASH = (
    "43c9f0e17ab003b7f841b5b4ee2f61012"
    "f1835b2982a07912fff3f32a97f8e62"
)

CONFIGS = {
    "accurate": ("V3B_F4", "V3B", .25, "F4", .55),
    "fast": ("V3A_F0", "V3A", .001, "F0", .25)
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def save_image(path, image):
    require(cv2.imwrite(str(path), image), f"Save failed: {path}")


class LockedCoral(coral.CoralV3Pipeline):

    def __init__(self, device, mode):
        self.device = device

        self.paths = {
            "YOLO": CORAL / "weights/yolo11s_best.pt",
            "V3B": CORAL / "weights/efficientnet_v3b_best.pt"
        }

        self.initial_hashes = {
            name: coral.verify_checkpoint(
                path, coral.EXPECTED_HASHES[name]
            )
            for name, path in self.paths.items()
        }

        self.detector = coral.YOLO(str(self.paths["YOLO"]))

        names = self.detector.names
        require(
            [names[i] for i in range(len(names))]
            == coral.EXPECTED_YOLO_NAMES,
            "Coral class mapping mismatch"
        )

        self.classifiers = {}

        if mode == "accurate":
            self.classifiers["V3B"] = coral.load_classifier(
                self.paths["V3B"], device
            )


class HabitatEngine:

    def __init__(self, mode="accurate"):
        require(mode in CONFIGS, "Invalid mode")

        self.mode = mode
        self.device = coral.select_device()

        cc = json.loads((CORAL / "model_config.json").read_text())
        sc = json.loads((SEAGRASS / "model_config.json").read_text())

        require(
            cc["variant"] == "V3B"
            and cc["candidate_threshold"] == .25
            and cc["fusion"]["method"] == "F4"
            and cc["operating_threshold"] == .55
            and cc["enhancement"] == "E0_original"
            and cc["classes"] == CLASSES,
            "Coral configuration mismatch"
        )

        require(
            coral.DETECTION_CONFIDENCE == .001
            and coral.NMS_IOU == .7
            and coral.MAX_YOLO_DETECTIONS == 300
            and coral.MAX_FINAL_DETECTIONS == 100
            and coral.IMAGE_SIZE == 224
            and coral.YOLO_IMAGE_SIZE == 640
            and coral.CROP_PADDING == .10
            and coral.MIN_CROP_SIZE == 16
            and coral.CLASSIFIER_BATCH_SIZE == 16,
            "Coral runtime constants mismatch"
        )

        require(
            sc["threshold"] == .7
            and sc["threshold_operator"] == ">"
            and sc["input_size"] == 512
            and sc["evaluation_size"] == 640
            and sc["weights_sha256"] == SEAGRASS_HASH,
            "Seagrass configuration mismatch"
        )

        print("Device:", self.device)
        print("Coral mode:", mode)

        self.coral = LockedCoral(self.device, mode)

        self.seagrass_path = SEAGRASS / "best.pt"

        coral.verify_checkpoint(
            self.seagrass_path, SEAGRASS_HASH
        )

        self.seagrass = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1
        )

        self.seagrass.load_state_dict(
            torch.load(
                self.seagrass_path,
                map_location="cpu",
                weights_only=True
            ),
            strict=True
        )

        self.seagrass.to(self.device).eval()

        require(
            sum(p.numel() for p in self.seagrass.parameters())
            == 24436369,
            "Seagrass parameter mismatch"
        )

        print("Locked models loaded: PASS")
        print("V3C loaded: NO")

    @torch.inference_mode()
    def predict_seagrass(self, image):
        image = cv2.resize(
            image, (640, 640), interpolation=cv2.INTER_LINEAR
        )

        image = cv2.resize(
            image, (512, 512), interpolation=cv2.INTER_LINEAR
        )

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD

        x = torch.from_numpy(
            np.ascontiguousarray(x.transpose(2, 0, 1))
        ).unsqueeze(0).to(self.device)

        probability = torch.sigmoid(
            self.seagrass(x)
        ).squeeze().cpu().numpy()

        probability = cv2.resize(
            probability,
            (640, 640),
            interpolation=cv2.INTER_LINEAR
        )

        require(
            np.isfinite(probability).all(),
            "Invalid seagrass probability"
        )

        return probability > .70

    @staticmethod
    def quality(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        return {
            "mean_brightness": float(gray.mean()),
            "contrast_std": float(gray.std()),
            "laplacian_variance": float(
                cv2.Laplacian(gray, cv2.CV_64F).var()
            ),
            "dark_pixel_percent": float((gray < 15).mean() * 100),
            "bright_pixel_percent": float((gray > 240).mean() * 100),
            "quality_validated": False
        }

    @torch.inference_mode()
    def analyze(self, image, roi=None):
        require(
            image is not None
            and image.ndim == 3
            and image.shape[2] == 3
            and image.dtype == np.uint8,
            "Invalid BGR image"
        )

        coral.synchronize(self.device)
        started = time.perf_counter()

        predictions, timings = infer(
            self.coral, image, CONFIGS[self.mode]
        )

        h, w = image.shape[:2]

        predictions = [
            p for p in predictions
            if all(math.isfinite(v) for v in p["box"])
            and 0 <= p["class_id"] < len(CLASSES)
            and 0 <= p["confidence"] <= 1
            and -0.001 <= p["box"][0] < p["box"][2] <= w + .001
            and -0.001 <= p["box"][1] < p["box"][3] <= h + .001
        ]

        coral.synchronize(self.device)
        seg_start = time.perf_counter()

        mask = self.predict_seagrass(image)

        coral.synchronize(self.device)
        seg_ms = (time.perf_counter() - seg_start) * 1000

        if roi is None:
            roi_mask = np.ones((640, 640), dtype=bool)
            roi_policy = "full_frame_proxy"
        else:
            require(
                roi.ndim == 2 and roi.shape == (h, w),
                "ROI must match source image dimensions"
            )

            roi_mask = cv2.resize(
                (roi > 0).astype(np.uint8),
                (640, 640),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)

            roi_policy = "user_supplied_roi"

        roi_pixels = int(roi_mask.sum())
        require(roi_pixels > 0, "Empty ROI")

        foreground = mask & roi_mask
        foreground_pixels = int(foreground.sum())

        counts = {name: 0 for name in CLASSES}

        for pred in predictions:
            counts[pred["class_name"]] += 1

        total = len(predictions)

        composition = {
            name: count / total * 100 if total else None
            for name, count in counts.items()
        }

        diversity = (
            -sum(
                (n / total) * math.log(n / total)
                for n in counts.values() if n
            )
            if total else None
        )

        quality = self.quality(image)

        result = {
            "coral_mode": self.mode,
            "coral_detection_count": total,
            "coral_class_counts": counts,
            "coral_composition_percent": composition,
            "detected_morphology_richness": sum(
                n > 0 for n in counts.values()
            ),
            "morphology_shannon_index": diversity,
            "seagrass_coverage_percent":
                foreground_pixels / roi_pixels * 100,
            "seagrass_pixels": foreground_pixels,
            "roi_pixels": roi_pixels,
            "roi_policy": roi_policy,
            "roi_fraction_percent": roi_pixels / 409600 * 100,
            "image_quality": quality,
            "coral_latency_ms": timings["total_ms"],
            "seagrass_latency_ms": seg_ms,
            "combined_analysis_ms":
                (time.perf_counter() - started) * 1000,
            "physical_area_m2": None,
            "carbon_stock_kg": None,
            "physical_calibration_verified": False,
            "field_accuracy_verified": False,
            "carbon_ready": False,
            "seagrass_presence_verified": False,
            "interpretation": "experimental_image_level_estimates"
        }

        return result, predictions, foreground

    def verify_integrity(self):
        self.coral.verify_integrity()

        coral.verify_checkpoint(
            self.seagrass_path, SEAGRASS_HASH
        )


def visualize(image, result, predictions, mask):
    h, w = image.shape[:2]

    overlay = cv2.resize(
        mask.astype(np.uint8),
        (w, h),
        interpolation=cv2.INTER_NEAREST
    ).astype(bool)

    canvas = image.copy()

    canvas[overlay] = (
        canvas[overlay].astype(np.float32) * .55
        + np.array([40, 220, 40]) * .45
    ).astype(np.uint8)

    canvas = coral.draw_predictions(
        canvas, predictions, "OCEAN-NET"
    )

    panel = np.zeros((100, w, 3), dtype=np.uint8)

    lines = [
        f"Coral detections: {result['coral_detection_count']}",
        f"Predicted seagrass: {result['seagrass_coverage_percent']:.2f}%",
        "Experimental | Physical area not calibrated"
    ]

    for i, line in enumerate(lines):
        cv2.putText(
            panel, line, (10, 25 + i * 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            min(.65, w / 650),
            (240, 240, 240), 1, cv2.LINE_AA
        )

    return np.vstack([canvas, panel])


def aggregate(rows):
    require(len(rows) > 0, "No observations")

    coverage = np.array([
        r["seagrass_coverage_percent"] for r in rows
    ])

    counts = {
        name: sum(r["coral_class_counts"][name] for r in rows)
        for name in CLASSES
    }

    latency = np.array([
        r["combined_analysis_ms"] for r in rows
    ])

    return {
        "observations": len(rows),
        "mean_frame_coverage_percent": float(coverage.mean()),
        "median_frame_coverage_percent": float(np.median(coverage)),
        "coverage_std_pp": float(coverage.std()),
        "minimum_coverage_percent": float(coverage.min()),
        "maximum_coverage_percent": float(coverage.max()),
        "coral_detection_observations": counts,
        "total_detection_observations": sum(counts.values()),
        "mean_detections_per_frame": sum(counts.values()) / len(rows),
        "mean_analysis_ms": float(latency.mean()),
        "p95_analysis_ms": float(np.percentile(latency, 95)),
        "estimated_analysis_fps": float(1000 / latency.mean()),
        "unique_coral_colonies_verified": False,
        "survey_area_m2": None,
        "carbon_ready": False,
        "aggregation_policy": "equal_weight_image_observations"
    }


def pilot(mode):
    output = ROOT / "runs" / (
        "habitat_integration_" + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    output.mkdir(parents=True)

    paths = [
        coral.select_development_image(),
        ROOT / "dataset/external_seagrass_l4s_v1/images/L4S_00001.png",
        ROOT / "dataset/external_seagrass_l4s_v1/images/L4S_00050.png"
    ]

    engine = HabitatEngine(mode)

    print("\n--- WARMUP ---")

    engine.analyze(np.zeros((640, 640, 3), dtype=np.uint8))

    rows = []
    flat_rows = []

    for i, path in enumerate(paths, 1):
        require(path.exists(), f"Missing image: {path}")

        original_hash = coral.sha256_file(path)
        image = cv2.imread(str(path))

        result, predictions, mask = engine.analyze(image)

        result["image"] = path.name
        result["source_sha256"] = original_hash

        save_image(
            output / f"preview_{i:02d}.jpg",
            visualize(image, result, predictions, mask)
        )

        save_image(
            output / f"mask_{i:02d}.png",
            mask.astype(np.uint8) * 255
        )

        save_json(
            output / f"observation_{i:02d}.json",
            {"metrics": result, "detections": predictions}
        )

        require(
            coral.sha256_file(path) == original_hash,
            "Source image modified"
        )

        rows.append(result)

        flat_rows.append({
            "image": path.name,
            "coral_count": result["coral_detection_count"],
            "seagrass_coverage_percent":
                result["seagrass_coverage_percent"],
            "roi_policy": result["roi_policy"],
            "analysis_ms": result["combined_analysis_ms"],
            "carbon_ready": False,
            **result["coral_class_counts"]
        })

        print(
            f"[{i}/{len(paths)}] {path.name} | "
            f"Coral={result['coral_detection_count']} | "
            f"Seagrass={result['seagrass_coverage_percent']:.2f}% | "
            f"Latency={result['combined_analysis_ms']:.2f} ms"
        )

    print("\n--- ROI TEST ---")

    h, w = image.shape[:2]
    roi = np.zeros((h, w), dtype=np.uint8)
    roi[:, :w // 2] = 255

    roi_result, _, _ = engine.analyze(image, roi)

    require(
        roi_result["roi_pixels"] == 204800,
        "ROI calculation failed"
    )

    print("Optional ROI calculation: PASS")

    engine.verify_integrity()

    pd.DataFrame(flat_rows).to_csv(
        output / "habitat_observations.csv", index=False
    )

    summary = aggregate(rows)
    save_json(output / "habitat_summary.json", summary)

    save_json(output / "integration_receipt.json", {
        "completed": True,
        "mode": mode,
        "images": len(rows),
        "checkpoint_integrity": "PASS",
        "source_integrity": "PASS",
        "roi_test": "PASS",
        "retraining": False,
        "threshold_tuning": False,
        "manual_annotation": False,
        "rov_footage_loaded": False,
        "accuracy_evaluated": False,
        "automatic_survey_roi_validated": False,
        "physical_calibration_verified": False
    })

    print("\n--- INTEGRATION SUMMARY ---")
    print(json.dumps(summary, indent=2))

    print("\n" + "=" * 65)
    print("OCEAN-NET HABITAT INTEGRATION COMPLETED")
    print("Checkpoint integrity: PASS")
    print("ROI calculation: PASS")
    print("Coral and seagrass integration: PASS")
    print("Physical calibration: NOT AVAILABLE")
    print("Carbon calculation: NOT YET ENABLED")
    print("Output:", output)
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument(
        "--mode", choices=CONFIGS, default="accurate"
    )
    args = parser.parse_args()

    if not args.pilot:
        parser.error("Use --pilot")

    pilot(args.mode)
