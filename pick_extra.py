"""
Picks 200 extra frames from frames_rejected/overcount/
and copies them to frames_extra/ for uploading to Roboflow.
"""

import os
import shutil
from pathlib import Path

SOURCE_DIR  = "frames_rejected/overcount"
OUTPUT_DIR  = "frames_extra"
TARGET      = 200

def main():
    cameras = sorted([d for d in Path(SOURCE_DIR).iterdir() if d.is_dir()])
    totals  = {cam: len(list(cam.glob("*.jpg"))) for cam in cameras}
    grand   = sum(totals.values())

    print(f"Available in overcount: {grand} frames")
    print(f"Picking: {TARGET} frames\n")

    for cam in cameras:
        images   = sorted(cam.glob("*.jpg"))
        total    = len(images)
        keep_n   = round(TARGET * (total / grand))
        step     = total / keep_n
        keep_idx = set(int(i * step) for i in range(keep_n))
        out_dir  = Path(OUTPUT_DIR) / cam.name
        os.makedirs(out_dir, exist_ok=True)

        copied = 0
        for i, img_path in enumerate(images):
            if i in keep_idx:
                shutil.copy(str(img_path), str(out_dir / img_path.name))
                copied += 1

        print(f"  [{cam.name}] copied {copied} frames → {out_dir}")

    total_copied = sum(len(list((Path(OUTPUT_DIR) / cam.name).glob("*.jpg"))) for cam in cameras)
    print(f"\nDone. {total_copied} frames saved to '{OUTPUT_DIR}/'")
    print(f"Upload '{OUTPUT_DIR}/' folder to Roboflow.")

if __name__ == "__main__":
    main()
