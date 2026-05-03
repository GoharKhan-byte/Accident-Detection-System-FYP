"""
Fast version — no YOLO scanning.
1. Removes blurry and dark frames (instant, CPU math only)
2. Samples down to 1000 for Roboflow free tier
"""

import cv2
import os
import shutil
from pathlib import Path

FRAMES_DIR       = "frames"
REJECTED_DIR     = "frames_rejected"
TARGET_TOTAL     = 1000
BLUR_THRESHOLD   = 80
DARK_THRESHOLD   = 25
BRIGHT_THRESHOLD = 235

def is_bad(img_path):
    img = cv2.imread(str(img_path))
    if img is None: return "unreadable"
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = gray.mean()
    if mean < DARK_THRESHOLD:    return "dark"
    if mean > BRIGHT_THRESHOLD:  return "overexposed"
    if cv2.Laplacian(gray, cv2.CV_64F).var() < BLUR_THRESHOLD: return "blurry"
    return None

def move(src, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    shutil.move(str(src), str(Path(dst_dir) / src.name))

def main():
    cameras = sorted([d for d in Path(FRAMES_DIR).iterdir() if d.is_dir()])
    if not cameras:
        print("No folders found in frames/"); return

    # ── Phase 1: Remove bad quality frames ───────────────────────────────────
    print("── Phase 1: Quality filter ──")
    for cam in cameras:
        images = sorted(cam.glob("*.jpg"))
        kept = removed = 0
        for img_path in images:
            reason = is_bad(img_path)
            if reason:
                move(img_path, f"{REJECTED_DIR}/{reason}/{cam.name}")
                removed += 1
            else:
                kept += 1
        print(f"  [{cam.name}]  kept={kept}  removed={removed}")

    # ── Phase 2: Sample to 1000 ───────────────────────────────────────────────
    totals = {cam: len(list(cam.glob("*.jpg"))) for cam in cameras}
    grand  = sum(totals.values())
    print(f"\n── Phase 2: Sampling ──")
    print(f"  Frames after cleanup: {grand}")

    if grand <= TARGET_TOTAL:
        print(f"  Already under {TARGET_TOTAL} — no sampling needed.")
    else:
        for cam in cameras:
            images  = sorted(cam.glob("*.jpg"))
            total   = len(images)
            keep_n  = round(TARGET_TOTAL * (total / grand))
            step    = total / keep_n
            keep_idx= set(int(i * step) for i in range(keep_n))
            for i, p in enumerate(images):
                if i not in keep_idx:
                    move(p, f"{REJECTED_DIR}/overcount/{cam.name}")

    # ── Final count ───────────────────────────────────────────────────────────
    print(f"\n{'='*45}")
    final = 0
    for cam in cameras:
        count = len(list(cam.glob("*.jpg")))
        print(f"  frames/{cam.name}: {count} frames")
        final += count
    print(f"  TOTAL: {final} frames ready for Roboflow")

if __name__ == "__main__":
    main()
