"""
Reduces frames to exactly TARGET_TOTAL using proportional uniform sampling.
Extras are moved to frames_rejected/overcount/ — NOT deleted.

main_gate  (804)  → 336 kept  (proportional)
whitehouse (1590) → 664 kept  (proportional)
Total             → 1000 kept (Roboflow free tier)
"""

import os
import shutil
from pathlib import Path

# ── Settings ──────────────────────────────────────────────────────────────────
FRAMES_DIR   = "frames"
REJECTED_DIR = "frames_rejected/overcount"
TARGET_TOTAL = 1000
# ─────────────────────────────────────────────────────────────────────────────

def sample_folder(folder_path, target_keep):
    folder = Path(folder_path)
    images = sorted(folder.glob("*.jpg"))
    total  = len(images)

    if total == 0:
        print(f"  [{folder.name}] No frames found.")
        return

    if total <= target_keep:
        print(f"  [{folder.name}] {total} frames — already under target, keeping all.")
        return

    # Uniform spacing — picks evenly spread frames across the timeline
    step     = total / target_keep
    keep_idx = set(int(i * step) for i in range(target_keep))

    rejected_dir = Path(REJECTED_DIR) / folder.name
    kept = 0
    moved = 0

    for i, img_path in enumerate(images):
        if i in keep_idx:
            kept += 1
        else:
            os.makedirs(rejected_dir, exist_ok=True)
            shutil.move(str(img_path), str(rejected_dir / img_path.name))
            moved += 1

    print(f"  [{folder.name}] {total} → kept {kept}, moved {moved} to rejected")


def main():
    cameras = [d for d in Path(FRAMES_DIR).iterdir() if d.is_dir()]
    if not cameras:
        print(f"No folders found in {FRAMES_DIR}/")
        return

    # Count total frames
    totals = {}
    grand  = 0
    for cam in sorted(cameras):
        count = len(list(cam.glob("*.jpg")))
        totals[cam] = count
        grand += count

    if grand <= TARGET_TOTAL:
        print(f"Total frames ({grand}) already under {TARGET_TOTAL}. Nothing to do.")
        return

    print(f"Total frames : {grand}")
    print(f"Target       : {TARGET_TOTAL}")
    print(f"Will remove  : {grand - TARGET_TOTAL}\n")

    # Proportional target per camera
    for cam in sorted(cameras):
        proportion  = totals[cam] / grand
        cam_target  = round(TARGET_TOTAL * proportion)
        sample_folder(cam, cam_target)

    # Final count
    final = sum(len(list(Path(FRAMES_DIR, cam.name).glob("*.jpg"))) for cam in cameras)
    print(f"\nFinal frame count: {final}")
    print(f"Safe to upload to Roboflow free tier (limit: 1000)")
    print(f"Extras saved at: {REJECTED_DIR}/")


if __name__ == "__main__":
    main()
