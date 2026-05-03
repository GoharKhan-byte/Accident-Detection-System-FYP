import cv2
import os
import shutil
import numpy as np
from pathlib import Path

# ── Thresholds (tune if too aggressive or too lenient) ────────────────────────
BLUR_THRESHOLD       = 80    # Laplacian variance — below this = blurry
DARK_THRESHOLD       = 25    # Mean pixel value   — below this = too dark
BRIGHT_THRESHOLD     = 235   # Mean pixel value   — above this = overexposed
DUPLICATE_THRESHOLD  = 5     # Hamming distance   — lower = stricter dedup
# ─────────────────────────────────────────────────────────────────────────────

FRAMES_DIR   = "frames"
REJECTED_DIR = "frames_rejected"


def blur_score(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def phash(image, size=16):
    gray    = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (size, size))
    return (resized > resized.mean()).flatten()


def hamming(a, b):
    return int((a != b).sum())


def check_quality(image):
    gray     = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_val = gray.mean()
    if mean_val < DARK_THRESHOLD:
        return "dark"
    if mean_val > BRIGHT_THRESHOLD:
        return "overexposed"
    if blur_score(image) < BLUR_THRESHOLD:
        return "blurry"
    return None


def clean_folder(folder_path):
    folder   = Path(folder_path)
    images   = sorted(folder.glob("*.jpg"))
    if not images:
        print(f"  No frames found in {folder_path}")
        return

    rejected_folder = Path(REJECTED_DIR) / folder.name
    total = len(images)
    counts = {"dark": 0, "overexposed": 0, "blurry": 0, "duplicate": 0, "kept": 0}
    last_hash = None

    print(f"\n[{folder.name}]  {total} frames to scan ...")

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        reason = check_quality(img)

        if reason is None:
            h = phash(img)
            if last_hash is not None and hamming(h, last_hash) <= DUPLICATE_THRESHOLD:
                reason = "duplicate"
            else:
                last_hash = h

        if reason:
            os.makedirs(rejected_folder, exist_ok=True)
            shutil.move(str(img_path), str(rejected_folder / img_path.name))
            counts[reason] += 1
        else:
            counts["kept"] += 1

    removed = total - counts["kept"]
    print(f"  Kept      : {counts['kept']}")
    print(f"  Removed   : {removed}  "
          f"(dark={counts['dark']}, overexposed={counts['overexposed']}, "
          f"blurry={counts['blurry']}, duplicate={counts['duplicate']})")
    print(f"  Rejected frames moved to → {rejected_folder}")


def main():
    cameras = [d for d in Path(FRAMES_DIR).iterdir() if d.is_dir()]
    if not cameras:
        print(f"No subfolders found in {FRAMES_DIR}/")
        return

    print(f"Scanning {len(cameras)} camera folders ...\n")
    for cam in sorted(cameras):
        clean_folder(cam)

    print(f"\n{'='*60}")
    print(f"Done. Bad frames moved to '{REJECTED_DIR}/' — NOT deleted.")
    print(f"Check '{REJECTED_DIR}/' if anything looks wrong, frames can be recovered.")
    print(f"\nNext: upload '{FRAMES_DIR}/' to Roboflow for annotation.")


if __name__ == "__main__":
    main()
