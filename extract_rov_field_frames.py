
from pathlib import Path
import hashlib
import re
import time

import cv2
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

RAW = ROOT / "dataset/rov_field_v1/raw_videos"

OUTPUT = ROOT / "dataset/rov_field_frames_v1"

IMAGES = OUTPUT / "images"
PREVIEWS = OUTPUT / "contact_sheets"

INTERVAL_SECONDS = 5.0
JPEG_QUALITY = 95

EXCLUDED_VIDEO_IDS = {
    "459dd818": "indoor_camera_test"
}

EXTENSIONS = {
    ".webm",
    ".mp4",
    ".mov",
    ".avi",
    ".mkv"
}


# ============================================================
# SAFETY CHECKS
# ============================================================

if not RAW.exists():
    raise RuntimeError(
        f"Raw video directory not found: {RAW}"
    )

if OUTPUT.exists():
    raise RuntimeError(
        f"Output already exists: {OUTPUT}\n"
        "Existing dataset preserved."
    )

videos = sorted(
    p for p in RAW.rglob("*")
    if p.is_file()
    and p.suffix.lower() in EXTENSIONS
)

if not videos:
    raise RuntimeError("No video files found.")

IMAGES.mkdir(parents=True)
PREVIEWS.mkdir(parents=True)


# ============================================================
# UTILITIES
# ============================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def get_video_id(path):

    match = re.search(
        r"#([a-fA-F0-9]+)", path.stem
    )

    if match:
        return match.group(1)

    return hashlib.sha256(
        path.name.encode()
    ).hexdigest()[:12]


def calculate_quality_metrics(frame):

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    gray = cv2.resize(
        gray, (640, 360)
    )

    blur_score = cv2.Laplacian(
        gray, cv2.CV_64F
    ).var()

    brightness = np.mean(gray)

    contrast = np.std(gray)

    dark_fraction = np.mean(gray < 20)

    bright_fraction = np.mean(gray > 235)

    return {
        "blur_score": float(blur_score),
        "mean_brightness": float(brightness),
        "contrast": float(contrast),
        "dark_fraction": float(dark_fraction),
        "bright_fraction": float(bright_fraction)
    }


def create_contact_sheets(records, video_id):

    columns = 4
    rows = 4

    page_size = columns * rows

    tile_width = 320
    tile_height = 205

    for start in range(
        0, len(records), page_size
    ):

        page = records[
            start:start + page_size
        ]

        canvas = np.zeros(
            (
                rows * tile_height,
                columns * tile_width,
                3
            ),
            dtype=np.uint8
        )

        for index, record in enumerate(page):

            path = IMAGES / record["image"]

            image = cv2.imread(str(path))

            if image is None:
                continue

            image = cv2.resize(
                image, (320, 180)
            )

            row = index // columns
            col = index % columns

            y = row * tile_height
            x = col * tile_width

            canvas[
                y:y + 180,
                x:x + 320
            ] = image

            label = (
                f'{record["sample_id"]} | '
                f'{record["timestamp_seconds"]:.1f}s'
            )

            cv2.putText(
                canvas,
                label,
                (x + 5, y + 197),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        page_number = start // page_size + 1

        output_path = (
            PREVIEWS /
            f"{video_id}_page_{page_number:02d}.jpg"
        )

        if not cv2.imwrite(
            str(output_path), canvas
        ):
            raise RuntimeError(
                f"Failed to save {output_path}"
            )


# ============================================================
# SEQUENTIAL FRAME EXTRACTION
# ============================================================

print("=" * 70)
print("OCEAN-NET — ROV FIELD FRAME EXTRACTION")
print("=" * 70)

print(f"Videos discovered: {len(videos)}")
print(f"Sampling interval: {INTERVAL_SECONDS}s")
print("Sampling method: sequential decoding")
print("AI inference: DISABLED")
print("Automatic quality exclusion: DISABLED")

all_records = []
video_summary = []

seen_image_hashes = set()

start_time = time.time()

for video in videos:

    video_id = get_video_id(video)

    print("\n" + "-" * 70)
    print(f"Video: {video_id}")

    if video_id in EXCLUDED_VIDEO_IDS:

        reason = EXCLUDED_VIDEO_IDS[video_id]

        print(f"EXCLUDED: {reason}")

        video_summary.append({
            "video_id": video_id,
            "filename": video.name,
            "status": "excluded",
            "reason": reason
        })

        continue

    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():

        print("ERROR: Cannot open video.")

        video_summary.append({
            "video_id": video_id,
            "filename": video.name,
            "status": "failed",
            "reason": "video_open_failed"
        })

        continue

    fps = float(
        cap.get(cv2.CAP_PROP_FPS)
    )

    raw_count = cap.get(
        cv2.CAP_PROP_FRAME_COUNT
    )

    reported_frames = (
        int(raw_count)
        if np.isfinite(raw_count)
        and raw_count > 0
        else 0
    )

    if not np.isfinite(fps) or fps <= 0:

        cap.release()

        video_summary.append({
            "video_id": video_id,
            "filename": video.name,
            "status": "failed",
            "reason": "invalid_fps"
        })

        print("ERROR: Invalid FPS.")
        continue

    video_hash = sha256_file(video)

    print(f"FPS: {fps:.4f}")
    print(f"Reported frames: {reported_frames}")

    frame_index = 0
    sample_index = 0

    next_sample_time = 0.0

    video_records = []

    previous_decoder_time = None
    timestamp_reversals = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # Nominal timestamp derived from frame index.
        # Decoder timestamp is recorded separately.

        nominal_time = frame_index / fps

        decoder_time = (
            cap.get(cv2.CAP_PROP_POS_MSEC)
            / 1000.0
        )

        if np.isfinite(decoder_time):

            if previous_decoder_time is not None:

                if decoder_time < previous_decoder_time:
                    timestamp_reversals += 1

            previous_decoder_time = decoder_time

        if nominal_time + 1e-9 >= next_sample_time:

            sample_id = (
                f"{video_id}_{sample_index:04d}"
            )

            filename = (
                f"{sample_id}_"
                f"frame_{frame_index:06d}.jpg"
            )

            image_path = IMAGES / filename

            saved = cv2.imwrite(
                str(image_path),
                frame,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    JPEG_QUALITY
                ]
            )

            if not saved:
                cap.release()
                raise RuntimeError(
                    f"Failed to save {filename}"
                )

            image_hash = sha256_file(image_path)

            duplicate = (
                image_hash in seen_image_hashes
            )

            seen_image_hashes.add(image_hash)

            metrics = calculate_quality_metrics(
                frame
            )

            record = {
                "sample_id": sample_id,
                "image": filename,
                "video_id": video_id,
                "source_video": video.name,
                "source_video_sha256": video_hash,
                "frame_index": frame_index,
                "timestamp_seconds": nominal_time,
                "decoder_timestamp_seconds": decoder_time,
                "sampling_target_seconds": next_sample_time,
                "timestamp_basis": "frame_index_nominal_fps",
                "width": frame.shape[1],
                "height": frame.shape[0],
                "image_sha256": image_hash,
                "exact_duplicate_jpeg": duplicate,
                **metrics,
                "recording_session": "UNVERIFIED",
                "habitat_type": "UNREVIEWED",
                "seagrass_present": "UNREVIEWED",
                "coral_present": "UNREVIEWED",
                "quality_status": "UNREVIEWED",
                "evaluation_eligible": "PENDING",
                "review_notes": ""
            }

            video_records.append(record)
            all_records.append(record)

            sample_index += 1
            next_sample_time += INTERVAL_SECONDS

        frame_index += 1

        if frame_index % 1000 == 0:

            print(
                f"Decoded {frame_index} frames | "
                f"Extracted {sample_index} samples",
                flush=True
            )

    cap.release()

    decoded_frames = frame_index

    frame_difference = (
        decoded_frames - reported_frames
        if reported_frames > 0
        else None
    )

    decoded_duration = decoded_frames / fps

    if video_records:

        create_contact_sheets(
            video_records,
            video_id
        )

    print(f"Decoded frames: {decoded_frames}")
    print(f"Reported frames: {reported_frames}")
    print(f"Frame count difference: {frame_difference}")
    print(f"Decoded duration: {decoded_duration:.2f}s")
    print(f"Extracted images: {sample_index}")
    print(f"Timestamp reversals: {timestamp_reversals}")

    video_summary.append({
        "video_id": video_id,
        "filename": video.name,
        "status": (
            "decoded"
            if decoded_frames > 0
            else "failed"
        ),
        "reason": "",
        "fps": fps,
        "reported_frames": reported_frames,
        "decoded_frames": decoded_frames,
        "frame_count_difference": frame_difference,
        "decoded_duration_seconds": decoded_duration,
        "extracted_images": sample_index,
        "decoder_timestamp_reversals": timestamp_reversals,
        "source_video_sha256": video_hash
    })


# ============================================================
# SAVE RESULTS
# ============================================================

summary_df = pd.DataFrame(video_summary)

summary_df.to_csv(
    OUTPUT / "video_extraction_summary.csv",
    index=False
)

if not all_records:
    raise RuntimeError("No frames extracted.")

manifest = pd.DataFrame(all_records)

manifest.to_csv(
    OUTPUT / "frame_manifest.csv",
    index=False
)

review_columns = [
    "sample_id",
    "image",
    "video_id",
    "timestamp_seconds",
    "blur_score",
    "mean_brightness",
    "contrast",
    "recording_session",
    "habitat_type",
    "seagrass_present",
    "coral_present",
    "quality_status",
    "evaluation_eligible",
    "review_notes"
]

manifest[review_columns].to_csv(
    OUTPUT / "manual_review.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

elapsed = time.time() - start_time

print("\n" + "=" * 70)
print("OCEAN-NET — FRAME EXTRACTION SUMMARY")
print("=" * 70)

print(f"Videos discovered: {len(videos)}")

print(
    "Videos decoded:",
    int(
        (summary_df["status"] == "decoded").sum()
    )
)

print(
    "Videos excluded:",
    int(
        (summary_df["status"] == "excluded").sum()
    )
)

print(
    "Videos failed:",
    int(
        (summary_df["status"] == "failed").sum()
    )
)

print(f"Total extracted images: {len(manifest)}")

print(
    "Exact duplicate JPEGs:",
    int(manifest["exact_duplicate_jpeg"].sum())
)

print("\nImages per video:")

print(
    manifest.groupby("video_id")
    .size()
    .to_string()
)

print(f"\nProcessing time: {elapsed / 60:.2f} minutes")

print(f"Output directory: {OUTPUT}")

print("Original videos modified: NO")
print("Model weights modified: NO")
print("AI inference performed: NO")
print("Quality-based exclusions: NO")
print("Independent evaluation completed: NO")

print("\nFRAME EXTRACTION FINISHED")
