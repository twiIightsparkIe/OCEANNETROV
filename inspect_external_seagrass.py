from pathlib import Path
from datetime import datetime
from collections import Counter
import hashlib
import json

import numpy as np
from datasets import load_dataset, load_dataset_builder
from huggingface_hub import HfApi

ROOT = Path.cwd()

REPO = "TorbenGl/AQUABENCH"
CONFIG = "l4s"
SPLIT = "test"

OUTPUT = (
    ROOT / "runs" /
    ("external_seagrass_preflight_" +
     datetime.now().strftime("%Y%m%d_%H%M%S"))
)

OUTPUT.mkdir(parents=True, exist_ok=False)

CHECKPOINT = (
    ROOT / "runs/seagrass_v4_locked/best.pt"
)

EXPECTED_HASH = (
    "43c9f0e17ab003b7f841b5b4ee2f61012"
    "f1835b2982a07912fff3f32a97f8e62"
)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def main():

    print("=" * 75)
    print("OCEAN-NET — EXTERNAL SEAGRASS PREFLIGHT")
    print("=" * 75)

    assert sha256(CHECKPOINT) == EXPECTED_HASH

    print("Locked checkpoint integrity: PASS")

    # ======================================
    # 1. REMOTE DATASET METADATA
    # ======================================

    print("\n--- REMOTE DATASET ---")

    api = HfApi()

    info = api.dataset_info(REPO)
    revision = info.sha

    print("Repository:", REPO)
    print("Configuration:", CONFIG)
    print("Split:", SPLIT)
    print("Revision:", revision)

    builder = load_dataset_builder(
        REPO,
        CONFIG,
        revision=revision
    )

    print("\n--- DATASET FEATURES ---")
    print(builder.info.features)

    print("\n--- SPLIT INFORMATION ---")
    print(builder.info.splits)

    # ======================================
    # 2. STREAM DATASET
    # ======================================

    print("\n--- STREAMING ACCESS ---")

    dataset = load_dataset(
        REPO,
        CONFIG,
        split=SPLIT,
        streaming=True,
        revision=revision
    )

    print("Streaming access: PASS")
    print("Features:", dataset.features)

    # ======================================
    # 3. INSPECT FIRST SAMPLE
    # ======================================

    sample = next(iter(dataset))

    print("\n--- SAMPLE SCHEMA ---")

    image_fields = []
    metadata = {}

    for key, value in sample.items():

        print(
            key,
            "->",
            type(value).__name__
        )

        if hasattr(value, "size") and hasattr(
            value, "mode"
        ):

            image_fields.append(key)

            print("  Size:", value.size)
            print("  Mode:", value.mode)

        elif isinstance(
            value,
            (str, int, float, bool)
        ):

            metadata[key] = value
            print("  Value:", value)

    print("\nImage-like fields:", image_fields)

    # ======================================
    # 4. IDENTIFY IMAGE AND MASK
    # ======================================

    image_key = next(
        (
            key for key in image_fields
            if key.lower() in {
                "image", "rgb", "img"
            }
        ),
        None
    )

    mask_key = next(
        (
            key for key in image_fields
            if any(
                word in key.lower()
                for word in [
                    "mask",
                    "label",
                    "annotation",
                    "segmentation"
                ]
            )
        ),
        None
    )

    print("Image field:", image_key)
    print("Mask field:", mask_key)

    if image_key is None or mask_key is None:
        raise RuntimeError(
            "Dataset schema requires inspection."
        )

    # ======================================
    # 5. MASK ENCODING AUDIT
    # ======================================

    print("\n--- MASK ENCODING AUDIT ---")

    mask_values = Counter()
    records = []

    for index, sample in enumerate(
        dataset.take(12), start=1
    ):

        image = sample[image_key]
        mask = sample[mask_key]

        array = np.asarray(mask)

        assert image.size == mask.size, (
            "Image-mask size mismatch"
        )

        values, counts = np.unique(
            array,
            return_counts=True
        )

        distribution = {
            str(int(v)): int(c)
            for v, c in zip(values, counts)
        }

        mask_values.update(distribution)

        print(
            f"Sample {index:02d}:",
            "image =", image.size,
            "mask =", array.shape,
            "values =", distribution
        )

        record = {
            "index": index,
            "image_size": list(image.size),
            "mask_shape": list(array.shape),
            "mask_mode": mask.mode,
            "mask_values": distribution
        }

        for key, value in sample.items():

            if isinstance(
                value,
                (str, int, float, bool)
            ):
                record[key] = value

        records.append(record)

        # Save original previews only.
        # No masks are modified or relabeled.

        if index <= 6:

            image.convert("RGB").save(
                OUTPUT / f"image_{index:02d}.png"
            )

            mask.save(
                OUTPUT / f"mask_{index:02d}.png"
            )

    print("\nCombined mask values:")
    print(dict(mask_values))

    # ======================================
    # 6. SOURCE INTEGRITY
    # ======================================

    assert sha256(CHECKPOINT) == EXPECTED_HASH

    receipt = {
        "project": "OCEAN-NET",
        "repository": REPO,
        "configuration": CONFIG,
        "split": SPLIT,
        "revision": revision,
        "features": str(builder.info.features),
        "split_information": str(builder.info.splits),
        "image_field": image_key,
        "mask_field": mask_key,
        "sample_metadata": metadata,
        "samples_inspected": len(records),
        "observed_mask_values": dict(mask_values),
        "sample_records": records,
        "checkpoint_integrity": True,
        "checkpoint_modified": False,
        "training_dataset_modified": False,
        "inference_performed": False,
        "retraining": False,
        "manual_annotation": False,
        "threshold_tuning": False,
        "class_semantics_verified": False,
        "session_independence_verified": False,
        "external_benchmark_approved": False
    }

    (OUTPUT / "preflight_receipt.json").write_text(
        json.dumps(receipt, indent=2)
    )

    print("\n" + "=" * 75)
    print("EXTERNAL SEAGRASS PREFLIGHT COMPLETED")
    print("=" * 75)

    print("Dataset access: PASS")
    print("Image-mask alignment: PASS")
    print("Samples inspected:", len(records))
    print("Checkpoint integrity: PASS")
    print("Class semantics verified: NO")
    print("Session independence verified: NO")
    print("External benchmark approved: NO")
    print("Inference performed: NO")
    print("Retraining: NO")
    print("Manual annotation: NO")
    print("Threshold tuning: NO")
    print("Output:", OUTPUT)

    print("=" * 75)


if __name__ == "__main__":
    main()
