import cv2
import os
from pathlib import Path
from ultralytics import YOLO
import numpy as np

# ── Settings ─────────────────────────────────────────────
CAMERAS = {
    "main_gate":  "videos/main_gate",
    "whitehouse": "videos/whitehouse",
}

OUT_DIR = "smart_frames"
TARGET_BUS = 50
TARGET_VAN = 50
CONF_THRESH = 0.4
FRAME_SKIP = 5
SIMILARITY_THRESH = 1000
# ─────────────────────────────────────────────────────────

model = YOLO("yolov8n.pt")

BUS_CLASS = 5
TRUCK_CLASS = 7  # treat as van


def is_similar(frame1, frame2):
    if frame1 is None or frame2 is None:
        return False
    f1 = cv2.resize(frame1, (64, 64))
    f2 = cv2.resize(frame2, (64, 64))
    diff = np.mean((f1 - f2) ** 2)
    return diff < SIMILARITY_THRESH


def process_video(video_path, base_out_dir, counts):
    cap = cv2.VideoCapture(str(video_path))
    prev_saved_frame = None

    print(f"\nProcessing: {video_path.name}")

    frame_id = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % FRAME_SKIP != 0:
            continue

        if counts["bus"] >= TARGET_BUS and counts["van"] >= TARGET_VAN:
            break

        results = model(frame, conf=CONF_THRESH, verbose=False)
        boxes = results[0].boxes

        if boxes is None:
            continue

        for box in boxes:
            cls = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            crop = frame[y1:y2, x1:x2]

            if is_similar(prev_saved_frame, frame):
                continue

            # ── BUS ─────────────────────────────
            if cls == BUS_CLASS and counts["bus"] < TARGET_BUS:
                bus_dir = os.path.join(base_out_dir, "bus")
                os.makedirs(bus_dir, exist_ok=True)

                filename = os.path.join(bus_dir, f"bus_{counts['bus']:03d}.jpg")
                cv2.imwrite(filename, frame)

                counts["bus"] += 1
                prev_saved_frame = frame.copy()
                print(f"  Saved BUS {counts['bus']}")

            # ── VAN (truck proxy) ───────────────
            elif cls == TRUCK_CLASS and counts["van"] < TARGET_VAN:
                van_dir = os.path.join(base_out_dir, "van")
                os.makedirs(van_dir, exist_ok=True)

                filename = os.path.join(van_dir, f"van_{counts['van']:03d}.jpg")
                cv2.imwrite(filename, frame)

                counts["van"] += 1
                prev_saved_frame = frame.copy()
                print(f"  Saved VAN {counts['van']}")

        if counts["bus"] >= TARGET_BUS and counts["van"] >= TARGET_VAN:
            break

    cap.release()


def main():
    counts = {"bus": 0, "van": 0}

    for camera, video_dir in CAMERAS.items():
        video_folder = Path(video_dir)
        base_out_dir = os.path.join(OUT_DIR, camera)

        videos = sorted(list(video_folder.glob("*.*")))

        if not videos:
            print(f"\n[{camera}] No videos found.")
            continue

        print(f"\n[{camera}] {len(videos)} videos")

        for video in videos:
            process_video(video, base_out_dir, counts)

            if counts["bus"] >= TARGET_BUS and counts["van"] >= TARGET_VAN:
                break

    print("\n" + "="*50)
    print(f"FINAL COUNT → Bus: {counts['bus']}, Van: {counts['van']}")
    print("Folders created and data organized ✅")


if __name__ == "__main__":
    main()