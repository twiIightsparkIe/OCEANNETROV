from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict
import hashlib
import json
import shutil
import time

import cv2
import numpy as np
import pandas as pd

from PIL import Image
from datasets import load_dataset
from huggingface_hub import hf_hub_download

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()

REPO = "TorbenGl/AQUABENCH"
CONFIG = "l4s"
SPLIT = "test"

REVISION = (
    "f02e8c96b56d56b1bf053247880b3430a1cf582c"
)

EXPECTED_IMAGES = 1204

CHECKPOINT = (
    ROOT / "runs/seagrass_v4_locked/best.pt"
)

EXPECTED_HASH = (
    "43c9f0e17ab003b7f841b5b4ee2f61012"
    "f1835b2982a07912fff3f32a97f8e62"
)

OUTPUT = (
    ROOT / "dataset/external_seagrass_l4s_v1"
)

STAGING = OUTPUT.with_name(
    OUTPUT.name + "_staging"
)

REPORT = (
    ROOT / "runs" /
    (
        "external_seagrass_preparation_" +
        datetime.now().strftime("%Y%m%d_%H%M%S")
    )
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff"
}

DHASH_THRESHOLD = 5


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def pixel_hash(array):
    array = np.ascontiguousarray(array)

    h = hashlib.sha256()
    h.update(str(array.shape).encode())
    h.update(str(array.dtype).encode())
    h.update(array.tobytes())

    return h.hexdigest()


def dhash(rgb):
    gray = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2GRAY
    )

    small = cv2.resize(
        gray,
        (9, 8),
        interpolation=cv2.INTER_AREA
    )

    bits = (
        small[:, 1:] > small[:, :-1]
    ).flatten()

    value = 0

    for bit in bits:
        value = (
            (value << 1) | int(bit)
        )

    return value


def distance(a, b):
    return (a ^ b).bit_count()


def save_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def coverage_category(coverage):
    if coverage == 0:
        return "empty"
    if coverage <= 10:
        return "very_low"
    if coverage <= 25:
        return "low"
    if coverage <= 50:
        return "medium"
    if coverage <= 75:
        return "high"
    return "very_high"


def collect_reference_images():

    print("\n--- DEVELOPMENT SOURCE AUDIT ---")

    dataset_root = ROOT / "dataset"

    reference_dirs = sorted(
        p for p in dataset_root.iterdir()
        if p.is_dir()
        and p.name.startswith("seagrass")
    )

    assert reference_dirs

    unique = {}
    source_hashes = {}

    for directory in reference_dirs:

        count = 0

        for path in sorted(
            directory.rglob("*")
        ):

            if not path.is_file():
                continue

            if path.suffix.lower() not in (
                IMAGE_EXTENSIONS
            ):
                continue

            if path.parent.name != "images":
                continue

            count += 1

            file_hash = sha256(path)

            source_hashes[path] = file_hash

            if file_hash in unique:
                continue

            bgr = cv2.imread(
                str(path),
                cv2.IMREAD_COLOR
            )

            assert bgr is not None, path

            rgb = cv2.cvtColor(
                bgr,
                cv2.COLOR_BGR2RGB
            )

            unique[file_hash] = {
                "path": str(
                    path.relative_to(ROOT)
                ),
                "file_sha256": file_hash,
                "pixel_sha256": pixel_hash(rgb),
                "dhash": dhash(rgb)
            }

        print(
            directory.name,
            "images:", count
        )

    records = list(unique.values())

    assert records

    print(
        "Total reference files:",
        len(source_hashes)
    )

    print(
        "Unique reference file hashes:",
        len(records)
    )

    return records, source_hashes


def main():

    started = time.perf_counter()

    print("=" * 75)
    print("OCEAN-NET — EXTERNAL SEAGRASS PREPARATION")
    print("=" * 75)

    assert sha256(CHECKPOINT) == EXPECTED_HASH

    assert not OUTPUT.exists(), (
        f"Output already exists: {OUTPUT}"
    )

    assert not STAGING.exists(), (
        f"Staging already exists: {STAGING}"
    )

    free_gib = (
        shutil.disk_usage(ROOT).free /
        1024**3
    )

    print(
        "Available storage GiB:",
        round(free_gib, 2)
    )

    assert free_gib >= 5, (
        "At least 5 GiB free space required."
    )

    REPORT.mkdir(
        parents=True,
        exist_ok=False
    )

    (STAGING / "images").mkdir(
        parents=True
    )

    (STAGING / "masks").mkdir()

    print("Checkpoint integrity: PASS")

    # ======================================
    # 1. SOURCE METADATA
    # ======================================

    print("\n--- DATASET PROVENANCE ---")

    print("Repository:", REPO)
    print("Configuration:", CONFIG)
    print("Split:", SPLIT)
    print("Revision:", REVISION)

    readme_path = hf_hub_download(
        repo_id=REPO,
        filename="README.md",
        repo_type="dataset",
        revision=REVISION
    )

    shutil.copy2(
        readme_path,
        REPORT / "SOURCE_README.md"
    )

    metadata_path = hf_hub_download(
        repo_id=REPO,
        filename="_metadata/l4s.json",
        repo_type="dataset",
        revision=REVISION
    )

    shutil.copy2(
        metadata_path,
        REPORT / "SOURCE_METADATA.json"
    )

    metadata = json.loads(
        Path(metadata_path).read_text()
    )

    print(json.dumps(metadata, indent=2))

    # ======================================
    # 2. DEVELOPMENT REFERENCE INDEX
    # ======================================

    references, source_hashes = (
        collect_reference_images()
    )

    pixel_index = defaultdict(list)

    for ref in references:
        pixel_index[
            ref["pixel_sha256"]
        ].append(ref["path"])

    # ======================================
    # 3. STREAM EXTERNAL TEST DATA
    # ======================================

    print("\n--- STREAMING EXTERNAL DATA ---")

    dataset = load_dataset(
        REPO,
        CONFIG,
        split=SPLIT,
        streaming=True,
        revision=REVISION
    )

    records = []
    cross_matches = []
    internal_matches = []
    previous = []

    for index, sample in enumerate(
        dataset, start=1
    ):

        sample_id = f"L4S_{index:05d}"

        image = sample["image"].convert(
            "RGB"
        )

        mask = np.asarray(
            sample["mask"]
        )

        rgb = np.asarray(image)

        assert rgb.shape == (
            576, 1024, 3
        ), rgb.shape

        assert mask.shape == (
            576, 1024
        ), mask.shape

        values = set(
            np.unique(mask).tolist()
        )

        assert values.issubset(
            {0, 1}
        ), values

        ph = pixel_hash(rgb)
        dh = dhash(rgb)

        # Cross-dataset exact pixel matches

        exact_matches = pixel_index.get(
            ph, []
        )

        for match in exact_matches:

            cross_matches.append({
                "external_id": sample_id,
                "reference_image": match,
                "match_type": "exact_pixels",
                "hamming_distance": None
            })

        # Cross-dataset perceptual matches

        near_matches = []

        for ref in references:

            dist = distance(
                dh,
                ref["dhash"]
            )

            if dist <= DHASH_THRESHOLD:

                near_matches.append(
                    ref["path"]
                )

                cross_matches.append({
                    "external_id": sample_id,
                    "reference_image": (
                        ref["path"]
                    ),
                    "match_type": "dhash_candidate",
                    "hamming_distance": dist
                })

        # Internal duplicate audit

        internal_exact = []
        internal_near = []

        for old in previous:

            dist = distance(
                dh,
                old["dhash"]
            )

            exact = (
                ph == old["pixel_sha256"]
            )

            if exact:
                internal_exact.append(
                    old["sample_id"]
                )

            if dist <= DHASH_THRESHOLD:
                internal_near.append(
                    old["sample_id"]
                )

            if exact or (
                dist <= DHASH_THRESHOLD
            ):

                internal_matches.append({
                    "image_a": old["sample_id"],
                    "image_b": sample_id,
                    "exact_pixels": exact,
                    "hamming_distance": dist
                })

        previous.append({
            "sample_id": sample_id,
            "pixel_sha256": ph,
            "dhash": dh
        })

        # Preserve every source sample.
        # Flag suspicious matches rather than
        # silently removing any images.

        image_path = (
            STAGING / "images" /
            f"{sample_id}.png"
        )

        mask_path = (
            STAGING / "masks" /
            f"{sample_id}.png"
        )

        image.save(image_path)

        Image.fromarray(
            mask.astype(np.uint8)
        ).save(mask_path)

        foreground = int(
            np.count_nonzero(mask == 1)
        )

        total_pixels = int(mask.size)

        coverage = (
            100.0 * foreground /
            total_pixels
        )

        records.append({
            "sample_id": sample_id,
            "source_index": index - 1,
            "source_split": SPLIT,
            "image": image_path.name,
            "mask": mask_path.name,
            "width": image.width,
            "height": image.height,
            "total_pixels": total_pixels,
            "seagrass_pixels": foreground,
            "coverage_percent": coverage,
            "coverage_category": (
                coverage_category(coverage)
            ),
            "image_sha256": sha256(
                image_path
            ),
            "mask_sha256": sha256(
                mask_path
            ),
            "image_pixel_sha256": ph,
            "dhash": f"{dh:016x}",
            "cross_exact_matches": len(
                exact_matches
            ),
            "cross_near_matches": len(
                near_matches
            ),
            "internal_exact_matches": len(
                internal_exact
            ),
            "internal_near_matches": len(
                internal_near
            ),
            "session_id": "unknown",
            "session_verified": False,
            "species_verified": False
        })

        if index % 25 == 0 or index == 1:

            print(
                f"[{index}/{EXPECTED_IMAGES}]",
                f"coverage={coverage:.2f}%",
                f"cross_exact={len(exact_matches)}",
                f"cross_near={len(near_matches)}",
                f"internal_near={len(internal_near)}",
                flush=True
            )

    assert len(records) == EXPECTED_IMAGES, (
        f"Expected {EXPECTED_IMAGES}, "
        f"received {len(records)}"
    )

    # ======================================
    # 4. SAVE AUDIT RESULTS
    # ======================================

    print("\n--- DUPLICATE AUDIT ---")

    df = pd.DataFrame(records)

    cross_df = pd.DataFrame(
        cross_matches,
        columns=[
            "external_id",
            "reference_image",
            "match_type",
            "hamming_distance"
        ]
    )

    internal_df = pd.DataFrame(
        internal_matches,
        columns=[
            "image_a",
            "image_b",
            "exact_pixels",
            "hamming_distance"
        ]
    )

    df.to_csv(
        STAGING / "dataset_manifest.csv",
        index=False
    )

    cross_df.to_csv(
        REPORT / "cross_dataset_matches.csv",
        index=False
    )

    internal_df.to_csv(
        REPORT / "internal_duplicate_matches.csv",
        index=False
    )

    pd.DataFrame([
        {
            **ref,
            "dhash": f"{ref['dhash']:016x}"
        }
        for ref in references
    ]).to_csv(
        REPORT / "reference_image_index.csv",
        index=False
    )

    cross_exact_count = int(
        (df["cross_exact_matches"] > 0).sum()
    )

    cross_near_count = int(
        (df["cross_near_matches"] > 0).sum()
    )

    internal_exact_count = int(
        (df["internal_exact_matches"] > 0).sum()
    )

    internal_near_count = int(
        (df["internal_near_matches"] > 0).sum()
    )

    print(
        "Cross-dataset exact pixel matches:",
        cross_exact_count
    )

    print(
        "Cross-dataset near-duplicate candidates:",
        cross_near_count
    )

    print(
        "Internal repeated exact images:",
        internal_exact_count
    )

    print(
        "Internal near-duplicate candidates:",
        internal_near_count
    )

    # ======================================
    # 5. COVERAGE DISTRIBUTION
    # ======================================

    coverage = df["coverage_percent"]

    distribution = (
        df["coverage_category"]
        .value_counts()
        .to_dict()
    )

    print("\n--- GROUND TRUTH COVERAGE ---")

    print(
        "Mean coverage:",
        f"{coverage.mean():.4f}%"
    )

    print(
        "Median coverage:",
        f"{coverage.median():.4f}%"
    )

    print(
        "Minimum coverage:",
        f"{coverage.min():.4f}%"
    )

    print(
        "Maximum coverage:",
        f"{coverage.max():.4f}%"
    )

    print(
        "Empty masks:",
        int((coverage == 0).sum())
    )

    print(
        "Full foreground masks:",
        int((coverage == 100).sum())
    )

    print("\nCoverage categories:")

    for category, count in distribution.items():
        print(category, count)

    pd.DataFrame([
        {
            "category": category,
            "images": int(count)
        }
        for category, count in distribution.items()
    ]).to_csv(
        REPORT / "coverage_distribution.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    plt.hist(
        coverage,
        bins=np.linspace(0, 100, 21),
        edgecolor="black"
    )

    plt.xlabel("Ground-truth coverage (%)")
    plt.ylabel("Number of images")
    plt.title(
        "L4S External Seagrass Coverage Distribution"
    )

    plt.tight_layout()

    plt.savefig(
        REPORT / "coverage_histogram.png",
        dpi=200
    )

    plt.close()

    # ======================================
    # 6. VISUAL QUALITY CHECK
    # ======================================

    preview_dir = REPORT / "previews"
    preview_dir.mkdir()

    sorted_df = df.sort_values(
        "coverage_percent"
    )

    indices = np.linspace(
        0,
        len(sorted_df) - 1,
        12,
        dtype=int
    )

    for preview_index, position in enumerate(
        indices, start=1
    ):

        row = sorted_df.iloc[position]

        rgb = np.asarray(
            Image.open(
                STAGING / "images" /
                row["image"]
            ).convert("RGB")
        )

        mask = np.asarray(
            Image.open(
                STAGING / "masks" /
                row["mask"]
            )
        ) == 1

        overlay = rgb.copy()

        overlay[mask] = (
            0.55 * rgb[mask] +
            0.45 * np.array([0, 255, 0])
        ).astype(np.uint8)

        fig, axes = plt.subplots(
            1, 3,
            figsize=(12, 4)
        )

        axes[0].imshow(rgb)
        axes[0].set_title("Original")

        axes[1].imshow(
            mask,
            cmap="gray",
            vmin=0,
            vmax=1
        )
        axes[1].set_title("Reference mask")

        axes[2].imshow(overlay)
        axes[2].set_title("Reference overlay")

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"{row['sample_id']} | "
            f"Coverage: "
            f"{row['coverage_percent']:.2f}%"
        )

        fig.tight_layout()

        fig.savefig(
            preview_dir /
            f"preview_{preview_index:02d}.png",
            dpi=130
        )

        plt.close(fig)

    # ======================================
    # 7. FINAL INTEGRITY CHECK
    # ======================================

    print("\n--- FINAL INTEGRITY CHECK ---")

    for path, expected in source_hashes.items():
        assert sha256(path) == expected, path

    assert sha256(CHECKPOINT) == EXPECTED_HASH

    for row in records:

        image_path = (
            STAGING / "images" /
            row["image"]
        )

        mask_path = (
            STAGING / "masks" /
            row["mask"]
        )

        assert sha256(image_path) == (
            row["image_sha256"]
        )

        assert sha256(mask_path) == (
            row["mask_sha256"]
        )

    receipt = {
        "project": "OCEAN-NET",
        "repository": REPO,
        "configuration": CONFIG,
        "split": SPLIT,
        "revision": REVISION,
        "images": len(df),
        "masks": len(df),
        "class_mapping": {
            "0": "background",
            "1": "seagrass"
        },
        "mask_encoding": [0, 1],
        "reference_files": len(
            source_hashes
        ),
        "unique_reference_files": len(
            references
        ),
        "cross_dataset_exact_pixel_images": (
            cross_exact_count
        ),
        "cross_dataset_near_duplicate_images": (
            cross_near_count
        ),
        "internal_repeated_exact_images": (
            internal_exact_count
        ),
        "internal_near_duplicate_images": (
            internal_near_count
        ),
        "dhash_threshold": DHASH_THRESHOLD,
        "mean_coverage_percent": float(
            coverage.mean()
        ),
        "median_coverage_percent": float(
            coverage.median()
        ),
        "empty_images": int(
            (coverage == 0).sum()
        ),
        "full_foreground_images": int(
            (coverage == 100).sum()
        ),
        "coverage_distribution": {
            str(k): int(v)
            for k, v in distribution.items()
        },
        "roi_policy": "full_frame",
        "session_independence_verified": False,
        "species_compatibility_verified": False,
        "class_encoding_documented": True,
        "external_benchmark_approved": False,
        "checkpoint_integrity": "PASS",
        "development_source_integrity": "PASS",
        "external_source_integrity": "PASS",
        "images_excluded": 0,
        "manual_annotation": False,
        "retraining": False,
        "threshold_tuning": False,
        "inference_performed": False,
        "elapsed_seconds": (
            time.perf_counter() - started
        ),
        "completed": True
    }

    save_json(
        REPORT / "preparation_receipt.json",
        receipt
    )

    save_json(
        STAGING / "dataset_provenance.json",
        receipt
    )

    STAGING.rename(OUTPUT)

    print("\n" + "=" * 75)
    print("EXTERNAL SEAGRASS PREPARATION COMPLETED")
    print("=" * 75)

    print("Images:", len(df))
    print("Masks:", len(df))
    print("Class encoding: DOCUMENTED")
    print("Checkpoint integrity: PASS")
    print("Development source integrity: PASS")
    print("External source integrity: PASS")
    print("Cross exact matches:", cross_exact_count)
    print("Cross near matches:", cross_near_count)
    print("Internal exact matches:", internal_exact_count)
    print("Internal near matches:", internal_near_count)
    print("Images excluded: 0")
    print("Session independence verified: NO")
    print("Species compatibility verified: NO")
    print("External benchmark approved: NO")
    print("Inference performed: NO")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Dataset:", OUTPUT)
    print("Report:", REPORT)

    print(
        "Elapsed seconds:",
        round(
            time.perf_counter() - started,
            2
        )
    )

    print("=" * 75)


if __name__ == "__main__":
    main()
