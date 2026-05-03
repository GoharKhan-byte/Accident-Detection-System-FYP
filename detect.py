import cv2
import argparse
from ultralytics import YOLO

MODEL_PATH = 'best.pt'
CONF_THRESHOLD = 0.4

COLORS = {
    'person':     (0, 255, 0),
    'motorcycle': (255, 165, 0),
    'car':        (0, 165, 255),
    'bus':        (0, 0, 255),
    'van':        (255, 0, 255),
    'rickshaw':   (0, 255, 255),
}

def run(source, camera_name='Camera'):
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f'Error: Could not open source: {source}')
        return

    print(f'Running detection on: {source}')
    print('Press Q to quit')

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]

        counts = {}
        for box in results.boxes:
            cls_name = model.names[int(box.cls)]
            conf = float(box.conf)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = COLORS.get(cls_name, (255, 255, 255))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f'{cls_name} {conf:.2f}',
                        (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, color, 2)

            counts[cls_name] = counts.get(cls_name, 0) + 1

        # Draw camera label
        cv2.putText(frame, camera_name, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Draw counts
        y = 65
        for cls_name, count in counts.items():
            color = COLORS.get(cls_name, (255, 255, 255))
            cv2.putText(frame, f'{cls_name}: {count}', (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            y += 25

        cv2.imshow(f'FYP Detection — {camera_name}', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True,
                        help='Video file path or IP camera URL (rtsp://...)')
    parser.add_argument('--name', default='Camera',
                        help='Camera label shown on screen')
    args = parser.parse_args()
    run(args.source, args.name)
