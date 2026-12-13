from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"

PILOT = DATASET / "seagrass_annotation_pilot/images"

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_frame(name):
    return name.split(".rf.")[0]


def get_session(name):
    return re.split(r"_frame_\d+", name)[0]


pilot_images = sorted(
    p for p in PILOT.iterdir()
    if p.suffix.lower() in EXTENSIONS
)

print("===== OCEAN-NET PILOT OVERLAP AUDIT =====")

for dataset_name in ["seagrass_binary", "seagrass_grouped"]:

    print(f"\n===== {dataset_name.upper()} =====")

    for split in ["train", "valid", "test"]:

        folder = DATASET / dataset_name / split / "images"

        if not folder.exists():
            print(f"{split}: FOLDER NOT FOUND")
            continue

        images = [
            p for p in folder.iterdir()
            if p.suffix.lower() in EXTENSIONS
        ]

        frames = {get_frame(p.name) for p in images}
        sessions = {get_session(p.name) for p in images}

        frame_overlap = [
            p.name for p in pilot_images
            if get_frame(p.name) in frames
        ]

        session_overlap = [
            p.name for p in pilot_images
            if get_session(p.name) in sessions
        ]

        print(f"\nSplit: {split}")
        print(f"Frame overlap: {len(frame_overlap)}/{len(pilot_images)}")
        print(f"Session overlap: {len(session_overlap)}/{len(pilot_images)}")

        for name in frame_overlap:
            print(f"  MATCH: {name}")

print("\n===== AUDIT COMPLETE =====")