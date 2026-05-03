import cv2
import argparse
import threading
import queue
import time
from ultralytics import YOLO
from database import init_db

MODEL_PATH      = 'best.pt'
CONF            = 0.25
VEHICLE_CLASSES = {'car', 'bus', 'van', 'motorcycle', 'rickshaw'}
FACE_INTERVAL   = 30   # run face rec every N frames
ANPR_INTERVAL   = 15   # run ANPR every N frames

COLORS = {
    'person':     (0, 255, 0),
    'motorcycle': (255, 165, 0),
    'car':        (0, 165, 255),
    'bus':        (0, 0, 255),
    'van':        (255, 0, 255),
    'rickshaw':   (0, 255, 255),
}

# Shared state between threads
latest_frame     = [None]
latest_results   = [None]
frame_lock       = threading.Lock()
result_lock      = threading.Lock()
overlay_data     = {}   # box_id -> label info
alerts           = []
running          = [True]


def detection_worker(model, camera_name):
    frame_count = 0
    while running[0]:
        with frame_lock:
            frame = latest_frame[0]
        if frame is None:
            time.sleep(0.01)
            continue

        frame_count += 1
        results = model(frame, conf=CONF, verbose=False)[0]

        detections = []
        for box in results.boxes:
            cls_name = model.names[int(box.cls)]
            coords   = box.xyxy[0].tolist()
            conf_val = float(box.conf)
            detections.append({
                'cls': cls_name,
                'box': coords,
                'conf': conf_val
            })

        with result_lock:
            latest_results[0] = detections


def face_worker_fn(camera_name):
    from face_recog import process_person
    face_frame_count = 0
    while running[0]:
        with result_lock:
            detections = latest_results[0]
        with frame_lock:
            frame = latest_frame[0]

        if detections is None or frame is None:
            time.sleep(0.1)
            continue

        face_frame_count += 1
        if face_frame_count % FACE_INTERVAL != 0:
            time.sleep(0.05)
            continue

        for det in detections:
            if det['cls'] == 'person':
                x1, y1, x2, y2 = map(int, det['box'])
                pad  = 20
                crop = frame[max(0,y1-pad):y2+pad, max(0,x1-pad):x2+pad].copy()
                if crop.size == 0:
                    continue
                try:
                    _, name, authorized = process_person(crop, det['box'], camera_name)
                    key = f"{x1}_{y1}"
                    with result_lock:
                        overlay_data[key] = {
                            'label': name if name else 'Unknown',
                            'authorized': authorized,
                            'type': 'person'
                        }
                    if not authorized:
                        alerts.append('Unknown person detected')
                        if len(alerts) > 3:
                            alerts.pop(0)
                except Exception:
                    pass


def anpr_worker_fn(camera_name):
    from anpr import read_plate, check_and_log
    anpr_frame_count = 0
    while running[0]:
        with result_lock:
            detections = latest_results[0]
        with frame_lock:
            frame = latest_frame[0]

        if detections is None or frame is None:
            time.sleep(0.1)
            continue

        anpr_frame_count += 1
        if anpr_frame_count % ANPR_INTERVAL != 0:
            time.sleep(0.033)
            continue

        for det in detections:
            if det['cls'] in VEHICLE_CLASSES:
                x1, y1, x2, y2 = map(int, det['box'])
                pad  = 10
                crop = frame[max(0,y1-pad):y2+pad, max(0,x1-pad):x2+pad].copy()
                if crop.size == 0:
                    continue
                try:
                    plate_text, conf = read_plate(crop)
                    if plate_text and conf > 0.3:
                        owner, authorized = check_and_log(
                            plate_text, camera_name, det['cls']
                        )
                        key = f"{x1}_{y1}"
                        with result_lock:
                            overlay_data[key] = {
                                'label': f'{plate_text} | {owner}',
                                'authorized': authorized,
                                'type': 'vehicle'
                            }
                except Exception:
                    pass


def run(source, camera_name='Camera'):
    init_db()
    model = YOLO(MODEL_PATH)
    cap   = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f'Error: Cannot open: {source}')
        return

    print(f'Running: {source}')
    print('Press Q to quit')

    # Start background threads
    det_thread  = threading.Thread(target=detection_worker,
                                   args=(model, camera_name), daemon=True)
    face_thread = threading.Thread(target=face_worker_fn,
                                   args=(camera_name,), daemon=True)
    anpr_thread = threading.Thread(target=anpr_worker_fn,
                                   args=(camera_name,), daemon=True)
    det_thread.start()
    face_thread.start()
    anpr_thread.start()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        with frame_lock:
            latest_frame[0] = frame.copy()

        with result_lock:
            detections = latest_results[0] or []
            overlay    = dict(overlay_data)

        counts = {}
        for det in detections:
            cls_name = det['cls']
            x1, y1, x2, y2 = map(int, det['box'])
            color = COLORS.get(cls_name, (255, 255, 255))
            counts[cls_name] = counts.get(cls_name, 0) + 1

            key = f'{x1}_{y1}'
            if key in overlay:
                info  = overlay[key]
                color = (0, 255, 0) if info['authorized'] else (0, 0, 255)
                label = info['label']
            else:
                label = f'{cls_name} {det["conf"]:.2f}'

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(y1-8, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # Camera label
        cv2.putText(frame, camera_name, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Counts
        y = 65
        for cls_name, count in counts.items():
            color = COLORS.get(cls_name, (255, 255, 255))
            cv2.putText(frame, f'{cls_name}: {count}', (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            y += 25

        # Alerts
        for i, alert in enumerate(alerts[-3:]):
            cv2.putText(frame, f'ALERT: {alert}',
                        (10, frame.shape[0] - 30 - i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow(f'FYP — {camera_name}', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    running[0] = False
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--name', default='Camera')
    args = parser.parse_args()
    run(args.source, args.name)
