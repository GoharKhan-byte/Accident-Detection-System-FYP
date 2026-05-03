import cv2
import os
from pathlib import Path

# ── Settings ──────────────────────────────────────────────────────────────────
CAMERAS = {
    "main_gate":  "videos/main_gate",
    "whitehouse": "videos/whitehouse",
}
FRAMES_OUT   = "frames"
TARGET_FRAMES_PER_VIDEO = 75   # 75 x 18 videos = ~1350 total (Roboflow free = 1000)
# ──────────────────────────────────────────────────────────────────────────────

def extract(video_path, out_dir, target):
    cap   = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30
    duration_min = total / fps / 60

    # Auto-calculate interval so we get exactly TARGET frames from this video
    interval = max(1, total // target)

    print(f"  {video_path.name:30s}  {duration_min:.1f} min  "
          f"{total:,} frames  → saving every {interval} frames  (~{total//interval} frames)")

    os.makedirs(out_dir, exist_ok=True)

    # Count existing frames so multiple videos don't overwrite each other
    existing = len(list(Path(out_dir).glob("*.jpg")))

    count, saved = 0, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % interval == 0:
            filename = os.path.join(out_dir, f"frame_{existing + saved:05d}.jpg")
            cv2.imwrite(filename, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
        count += 1

    cap.release()
    return saved


def main():
    grand_total = 0

    for camera, video_dir in CAMERAS.items():
        video_folder = Path(video_dir)
        out_dir      = os.path.join(FRAMES_OUT, camera)

        videos = sorted(
            list(video_folder.glob("*.mp4")) +
            list(video_folder.glob("*.avi")) +
            list(video_folder.glob("*.mov")) +
            list(video_folder.glob("*.MP4"))
        )

        if not videos:
            print(f"\n[{camera}] No videos found in {video_dir} — skipping.")
            continue

        print(f"\n[{camera}] {len(videos)} videos found:")
        cam_total = 0
        for v in videos:
            saved = extract(v, out_dir, TARGET_FRAMES_PER_VIDEO)
            cam_total += saved

        print(f"  → {camera} total: {cam_total} frames saved to {out_dir}")
        grand_total += cam_total

    print(f"\n{'='*60}")
    print(f"DONE. Total frames extracted: {grand_total}")
    print(f"\nNext steps:")
    print(f"  1. Open frames/ in File Explorer")
    print(f"  2. Delete: blurry, empty, or duplicate frames")
    print(f"  3. Upload remaining frames to Roboflow for annotation")


if __name__ == "__main__":
    main()
