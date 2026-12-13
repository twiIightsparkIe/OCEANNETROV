import csv
import json
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from coral_v3d_enhancement import (
    METHODS,
    enhance,
    image_statistics,
)

ROOT = Path(__file__).resolve().parent

CACHE = (
    ROOT
    / "runs"
    / "coral_v3_development_cache"
    / "predictions.jsonl"
)

IMAGE_DIR = (
    ROOT
    / "dataset"
    / "coral"
    / "valid"
    / "images"
)

OUTPUT = (
    ROOT
    / "runs"
    / "coral_v3d_visual_comparison"
)

SAMPLE_COUNT = 6

DISPLAY_NAMES = {
    "E0_original": "E0 — Original",
    "E1_gray_world": "E1 — Gray World",
    "E2_clahe": "E2 — CLAHE",
    "E3_combined": "E3 — Combined",
}


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_csv(path, rows):
    if not rows:
        return

    with open(
        path, "w", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def load_records():
    assert CACHE.exists(), (
        f"Cache not found: {CACHE}"
    )

    with open(CACHE) as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    assert len(records) == 54

    return sorted(
        records,
        key=lambda row: row["image"],
    )


def select_samples(records):
    indices = np.linspace(
        0,
        len(records) - 1,
        SAMPLE_COUNT,
        dtype=int,
    )

    return [
        records[index]
        for index in indices
    ]


def resize_preview(image, max_size=1000):
    height, width = image.shape[:2]

    scale = min(
        max_size / max(height, width),
        1.0,
    )

    return cv2.resize(
        image,
        (
            max(1, int(width * scale)),
            max(1, int(height * scale)),
        ),
        interpolation=cv2.INTER_AREA,
    )


def create_comparison(
    image_name,
    enhanced_images,
    statistics,
    output_path,
):
    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 10),
    )

    for ax, method in zip(
        axes.flat, METHODS
    ):
        preview = resize_preview(
            enhanced_images[method]
        )

        rgb = cv2.cvtColor(
            preview,
            cv2.COLOR_BGR2RGB,
        )

        stats = statistics[method]

        ax.imshow(rgb)

        ax.set_title(
            DISPLAY_NAMES[method]
            + "\n"
            + (
                f"Contrast: "
                f"{stats['global_contrast']:.2f}"
                f" | Imbalance: "
                f"{stats['channel_mean_imbalance']:.2f}"
            ),
            fontsize=11,
        )

        ax.axis("off")

    fig.suptitle(
        "OCEAN-NET — V3D Enhancement Comparison\n"
        + image_name.split(".rf.")[0],
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


def create_metric_plots(rows, output):
    metrics = [
        (
            "channel_mean_imbalance",
            "Channel Mean Imbalance",
        ),
        (
            "global_contrast",
            "Global Contrast",
        ),
        (
            "mean_brightness",
            "Mean Brightness",
        ),
        (
            "processing_ms",
            "Enhancement Latency (ms)",
        ),
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8),
    )

    labels = [
        "Original",
        "Gray World",
        "CLAHE",
        "Combined",
    ]

    for ax, (metric, title) in zip(
        axes.flat, metrics
    ):
        means = []
        deviations = []

        for method in METHODS:
            values = [
                row[metric]
                for row in rows
                if row["method"] == method
            ]

            means.append(
                float(np.mean(values))
            )

            deviations.append(
                float(np.std(values))
            )

        ax.bar(
            labels,
            means,
            yerr=deviations,
            capsize=4,
        )

        ax.set_title(title)
        ax.tick_params(
            axis="x",
            rotation=15,
        )

        ax.grid(
            axis="y",
            alpha=0.2,
        )

    fig.suptitle(
        "OCEAN-NET — Enhancement Statistics"
    )

    fig.tight_layout()

    fig.savefig(
        output / "enhancement_metrics.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    print("=" * 72)
    print(
        "OCEAN-NET — V3D VISUAL COMPARISON"
    )
    print("=" * 72)

    records = load_records()
    samples = select_samples(records)

    cache_hash_before = sha256_file(CACHE)

    print("Development images:", len(records))
    print("Selected images:", len(samples))
    print("Enhancement methods:", len(METHODS))
    print("Neural network inference: NO")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    OUTPUT.mkdir(parents=True)

    comparisons_dir = (
        OUTPUT / "comparisons"
    )

    comparisons_dir.mkdir()

    rows = []
    manifest = []

    start = time.perf_counter()

    for index, record in enumerate(
        samples, start=1
    ):
        image_name = record["image"]

        path = IMAGE_DIR / image_name

        assert path.exists(), path

        expected_hash = record[
            "image_sha256"
        ]

        assert (
            sha256_file(path)
            == expected_hash
        ), f"Source integrity failure: {path}"

        image = cv2.imread(str(path))

        assert image is not None

        original = image.copy()

        print(
            f"\n[{index}/{len(samples)}] "
            f"{image_name}"
        )

        print("Image shape:", image.shape)

        enhanced_images = {}
        statistics = {}

        for method in METHODS:
            t0 = time.perf_counter()

            result = enhance(
                image, method
            )

            elapsed_ms = (
                time.perf_counter() - t0
            ) * 1000

            assert result.shape == image.shape
            assert result.dtype == image.dtype

            assert np.array_equal(
                image, original
            ), "Source image was modified"

            stats = image_statistics(result)

            stats["processing_ms"] = (
                elapsed_ms
            )

            enhanced_images[method] = result
            statistics[method] = stats

            rows.append({
                "image": image_name,
                "method": method,
                "width": image.shape[1],
                "height": image.shape[0],
                **stats,
            })

            print(
                f"  {method:20s} "
                f"contrast="
                f"{stats['global_contrast']:.2f} "
                f"imbalance="
                f"{stats['channel_mean_imbalance']:.2f} "
                f"ms={elapsed_ms:.2f}"
            )

        comparison_path = (
            comparisons_dir
            / f"comparison_{index:02d}.png"
        )

        create_comparison(
            image_name,
            enhanced_images,
            statistics,
            comparison_path,
        )

        assert (
            sha256_file(path)
            == expected_hash
        )

        manifest.append({
            "image": image_name,
            "image_sha256": expected_hash,
            "comparison": str(
                comparison_path.relative_to(
                    OUTPUT
                )
            ),
            "source_integrity": True,
        })

        del enhanced_images
        del statistics
        del image
        del original
        del result

    summary = []

    for method in METHODS:
        method_rows = [
            row
            for row in rows
            if row["method"] == method
        ]

        entry = {
            "method": method,
            "images": len(method_rows),
        }

        for metric in [
            "mean_blue",
            "mean_green",
            "mean_red",
            "mean_brightness",
            "global_contrast",
            "channel_mean_imbalance",
            "dark_pixel_percent",
            "bright_pixel_percent",
            "processing_ms",
        ]:
            values = [
                row[metric]
                for row in method_rows
            ]

            entry[f"mean_{metric}"] = float(
                np.mean(values)
            )

            entry[f"std_{metric}"] = float(
                np.std(values)
            )

        summary.append(entry)

    baseline = summary[0]

    for entry in summary:
        original_imbalance = baseline[
            "mean_channel_mean_imbalance"
        ]

        current_imbalance = entry[
            "mean_channel_mean_imbalance"
        ]

        entry["imbalance_reduction_percent"] = (
            100
            * (
                original_imbalance
                - current_imbalance
            )
            / max(original_imbalance, 1e-9)
        )

        original_contrast = baseline[
            "mean_global_contrast"
        ]

        current_contrast = entry[
            "mean_global_contrast"
        ]

        entry["contrast_change_percent"] = (
            100
            * (
                current_contrast
                - original_contrast
            )
            / max(original_contrast, 1e-9)
        )

    save_csv(
        OUTPUT / "per_image_statistics.csv",
        rows,
    )

    save_csv(
        OUTPUT / "enhancement_summary.csv",
        summary,
    )

    save_csv(
        OUTPUT / "sample_manifest.csv",
        manifest,
    )

    create_metric_plots(rows, OUTPUT)

    assert (
        sha256_file(CACHE)
        == cache_hash_before
    )

    for record in samples:
        path = IMAGE_DIR / record["image"]

        assert (
            sha256_file(path)
            == record["image_sha256"]
        )

    elapsed = time.perf_counter() - start

    receipt = {
        "experiment": (
            "V3D visual comparison"
        ),
        "development_images": len(records),
        "selected_images": len(samples),
        "methods": METHODS,
        "total_comparisons": len(rows),
        "sampling_strategy": (
            "Evenly spaced sorted "
            "development image names"
        ),
        "cache_sha256": cache_hash_before,
        "cache_integrity": True,
        "source_integrity": True,
        "neural_network_inference": False,
        "retraining": False,
        "manual_annotation": False,
        "historical_test_loaded": False,
        "external_lini_loaded": False,
        "rov_footage_loaded": False,
        "enhancement_method_selected": False,
        "detection_accuracy_evaluated": False,
        "elapsed_seconds": elapsed,
        "completed": True,
    }

    with open(
        OUTPUT / "visual_comparison_receipt.json",
        "w",
    ) as file:
        json.dump(
            receipt,
            file,
            indent=2,
        )

    print("\n--- ENHANCEMENT SUMMARY ---")

    for entry in summary:
        print(
            f"{entry['method']:20s} "
            f"Contrast="
            f"{entry['mean_global_contrast']:.2f} "
            f"Imbalance="
            f"{entry['mean_channel_mean_imbalance']:.2f} "
            f"Reduction="
            f"{entry['imbalance_reduction_percent']:.2f}% "
            f"ContrastChange="
            f"{entry['contrast_change_percent']:.2f}% "
            f"Latency="
            f"{entry['mean_processing_ms']:.2f}ms"
        )

    print("\n" + "=" * 72)
    print("V3D VISUAL COMPARISON COMPLETED")
    print("=" * 72)

    print("Images:", len(samples))
    print("Methods:", len(METHODS))
    print("Image-method pairs:", len(rows))
    print(f"Elapsed seconds: {elapsed:.2f}")
    print("Source integrity: PASS")
    print("Cache integrity: PASS")
    print("Dataset modified: NO")
    print("Neural network inference: NO")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("ROV footage loaded: NO")
    print("Enhancement method selected: NO")
    print("Results:", OUTPUT)


if __name__ == "__main__":
    main()
