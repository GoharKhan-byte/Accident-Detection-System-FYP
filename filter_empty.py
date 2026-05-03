"""
Removes frames that contain none of the target classes.
Uses YOLOv8n (pretrained on COCO) to detect objects.
Frames with no relevant detections are moved to frames_rejected/empty/
"""

from ultralytics import YOLO
from pathlib import Path
import shutil
import os

# ── Settings ──────────────────────────────────────────────────────────────────
FRAMES_DIR      = "frames"
REJECTED_DIR    = "frames_rejected"
CONFIDENCE      = 0.15   # low threshold — ensures rickshaw frames are not wrongly removed

# COCO class IDs that map to our 6 classes
# person=0, bicycle=1, car=2, motorcycle=3, bus=5, truck=7
# Also including: tricycle-like (nothing exact for rickshaw)
RELEVANT_COCO_IDS = {0, 1, 2, 3, 5, 6, 7}
# Rickshaw has no COCO class — at confidence 0.15 the model will catch
# most rickshaw frames as bicycle/motorcycle and keep them
# ─────────────────────────────────────────────────────────────────────────────

def filter_folder(model, folder_path):
    folder = Path(folder_path)
    images = sorted(folder.glob("*.jpg"))

    if not images:
        print(f"  No frames in {folder_path}")
        return

    rejected_dir = Path(REJECTED_DIR) / "empty" / folder.name
    kept = 0
    removed = 0

    print(f"\n[{folder.name}]  {len(images)} frames — scanning for objects ...")

    for img_path in images:
        results = model(str(img_path), verbose=False, conf=CONFIDENCE)

        detected_classes = set()
        for box in results[0].boxes:
            detected_classes.add(int(box.cls))

        has_relevant = bool(detected_classes & RELEVANT_COCO_IDS)

        if not has_relevant:
            os.makedirs(rejected_dir, exist_ok=True)
            shutil.move(str(img_path), str(rejected_dir / img_path.name))
            removed += 1
        else:
            kept += 1

    print(f"  Kept    : {kept}")
    print(f"  Removed : {removed}  (no target objects detected)")


def main():
    print("Loading YOLOv8n model (downloads ~6MB if first run) ...")
    model = YOLO("yolov8n.pt")

    cameras = [d for d in Path(FRAMES_DIR).iterdir() if d.is_dir()]
    if not cameras:
        print(f"No subfolders found in {FRAMES_DIR}/")
        return

    for cam in sorted(cameras):
        filter_folder(model, cam)

    print(f"\n{'='*60}")
    print(f"Done. Empty frames moved to '{REJECTED_DIR}/empty/' — NOT deleted.")
    print(f"Next: upload '{FRAMES_DIR}/' to Roboflow for annotation.")


if __name__ == "__main__":
    main()
