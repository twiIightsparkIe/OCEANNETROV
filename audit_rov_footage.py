
from pathlib import Path
import hashlib
import re
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

RAW = ROOT / "dataset/rov_field_v1/raw_videos"
OUTPUT = ROOT / "runs/rov_footage_audit_v1"

OUTPUT.mkdir(parents=True, exist_ok=True)

PREVIEWS = OUTPUT / "previews"
PREVIEWS.mkdir(exist_ok=True)

EXTENSIONS = {".webm", ".mp4", ".mov", ".avi", ".mkv"}

videos = sorted(
    p for p in RAW.rglob("*")
    if p.is_file() and p.suffix.lower() in EXTENSIONS
)

if not videos:
    raise RuntimeError("No video files found in raw_videos.")


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def get_video_id(path):
    match = re.search(r"#([a-fA-F0-9]+)", path.stem)

    if match:
        return match.group(1)

    return hashlib.sha256(
        str(path.relative_to(RAW)).encode()
    ).hexdigest()[:12]


def create_contact_sheet(frames, video_id):
    tiles = []

    for timestamp, frame in frames:
        tile = cv2.resize(frame, (400, 225))

        cv2.rectangle(
            tile, (0, 190), (400, 225),
            (0, 0, 0), -1
        )

        cv2.putText(
            tile,
            f"{video_id} | {timestamp:.2f}s",
            (10, 213),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        tiles.append(tile)

    if not tiles:
        return False

    columns = 3

    while len(tiles) % columns:
        tiles.append(
            np.zeros((225, 400, 3), dtype=np.uint8)
        )

    rows = []

    for i in range(0, len(tiles), columns):
        rows.append(
            np.hstack(tiles[i:i + columns])
        )

    sheet = np.vstack(rows)

    return cv2.imwrite(
        str(PREVIEWS / f"{video_id}_preview.jpg"),
        sheet
    )


print("=" * 70)
print("OCEAN-NET — ORIGINAL ROV FOOTAGE AUDIT")
print("=" * 70)

print(f"Videos discovered: {len(videos)}")

records = []
seen_hashes = set()

for index, video in enumerate(videos, 1):

    video_id = get_video_id(video)

    print("\n" + "-" * 70)
    print(f"[{index}/{len(videos)}] {video.name}")

    file_hash = sha256_file(video)

    duplicate = file_hash in seen_hashes
    seen_hashes.add(file_hash)

    subtitle = video.with_suffix(".ass")

    cap = cv2.VideoCapture(str(video))

    opened = cap.isOpened()

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    raw_frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    frame_count = (
        int(raw_frame_count)
        if np.isfinite(raw_frame_count)
        and raw_frame_count > 0
        else 0
    )

    valid_metadata = (
        np.isfinite(fps)
        and fps > 0
        and frame_count > 0
    )

    duration = (
        frame_count / fps
        if valid_metadata else None
    )

    samples = []
    decoded_frames = 0
    preview_saved = False

    if opened:

        if valid_metadata:

            indices = np.unique(
                np.linspace(
                    0,
                    frame_count - 1,
                    12,
                    dtype=int
                )
            )

            for frame_index in indices:

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    int(frame_index)
                )

                ret, frame = cap.read()

                if ret:
                    timestamp = cap.get(
                        cv2.CAP_PROP_POS_MSEC
                    ) / 1000

                    samples.append((timestamp, frame))
                    decoded_frames += 1

        else:
            ret, frame = cap.read()

            if ret:
                samples.append((0.0, frame))
                decoded_frames = 1

        preview_saved = create_contact_sheet(
            samples, video_id
        )

    cap.release()

    print(f"Video ID: {video_id}")
    print(f"Readable: {opened}")
    print(f"Resolution: {width} x {height}")
    print(f"FPS: {fps:.2f}")
    print(f"Reported frames: {frame_count}")

    if duration is not None:
        print(f"Estimated duration: {duration:.2f} seconds")
    else:
        print("Estimated duration: UNKNOWN")

    print(f"Subtitle available: {subtitle.exists()}")
    print(f"Byte-identical duplicate: {duplicate}")
    print(f"Preview frames decoded: {decoded_frames}")
    print(f"Contact sheet saved: {preview_saved}")

    records.append({
        "video_id": video_id,
        "filename": video.name,
        "relative_path": str(video.relative_to(RAW)),
        "file_size_mb": video.stat().st_size / 1024**2,
        "sha256": file_hash,
        "readable": opened,
        "width": width,
        "height": height,
        "fps": fps,
        "reported_frame_count": frame_count,
        "estimated_duration_seconds": duration,
        "subtitle_available": subtitle.exists(),
        "byte_identical_duplicate": duplicate,
        "preview_frames_decoded": decoded_frames,
        "preview_saved": preview_saved,
        "recording_session": "UNVERIFIED",
        "recording_location": "UNVERIFIED",
        "habitat_type": "UNREVIEWED",
        "quadrat_present": "UNREVIEWED",
        "previous_model_exposure": "UNVERIFIED",
        "physical_calibration": "UNVERIFIED",
        "independent_test_eligible": "PENDING"
    })

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "video_manifest.csv",
    index=False
)

print("\n" + "=" * 70)
print("ROV FOOTAGE AUDIT SUMMARY")
print("=" * 70)

print(f"Total videos: {len(df)}")
print(f"Readable videos: {df['readable'].sum()}")
print(f"Videos with subtitles: {df['subtitle_available'].sum()}")
print(f"Duplicate video files: {df['byte_identical_duplicate'].sum()}")
print(f"Preview frames: {df['preview_frames_decoded'].sum()}")

print(
    "Total known estimated duration:",
    df["estimated_duration_seconds"].sum(),
    "seconds"
)

print(f"\nOutput directory: {OUTPUT}")
print("Original videos modified: NO")
print("AI inference performed: NO")
print("Model weights modified: NO")
print("Independent evaluation completed: NO")

print("\nAUDIT FINISHED")
