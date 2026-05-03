import cv2
import easyocr
import numpy as np
import re
from database import check_vehicle, log_detection

try:
    reader = easyocr.Reader(['en'], gpu=True)
except Exception:
    reader = easyocr.Reader(['en'], gpu=False)

def preprocess_plate(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh

def clean_plate_text(text):
    text = text.upper().strip()
    text = re.sub(r'[^A-Z0-9]', '', text)
    return text

def read_plate(vehicle_crop):
    processed = preprocess_plate(vehicle_crop)
    results = reader.readtext(processed, detail=1, paragraph=False)

    best_text = ''
    best_conf = 0.0

    for (_, text, conf) in results:
        cleaned = clean_plate_text(text)
        if len(cleaned) >= 4 and conf > best_conf:
            best_text = cleaned
            best_conf = conf

    return best_text, best_conf

def check_and_log(plate_text, camera, class_name, snapshot_path=None):
    if not plate_text:
        return None, False

    result = check_vehicle(plate_text)

    if result:
        authorized = result['authorized']
        owner = result['owner']
        log_detection(
            camera=camera,
            class_name=class_name,
            plate=plate_text,
            authorized=int(authorized),
            snapshot=snapshot_path
        )
        return owner, authorized
    else:
        log_detection(
            camera=camera,
            class_name=class_name,
            plate=plate_text,
            authorized=0,
            snapshot=snapshot_path
        )
        return 'Unknown', False

def draw_plate_result(frame, x1, y1, x2, y2, plate_text, owner, authorized):
    color = (0, 255, 0) if authorized else (0, 0, 255)
    label = f'{plate_text} | {owner}'

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    status = 'AUTHORIZED' if authorized else 'UNAUTHORIZED'
    cv2.putText(frame, status, (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

def process_vehicle(frame, box, camera, class_name, save_snapshot=False):
    if isinstance(frame, tuple) or frame is None:
        return frame
    x1, y1, x2, y2 = map(int, box)

    pad = 10
    crop = frame[max(0, y1-pad):y2+pad, max(0, x1-pad):x2+pad]
    if crop is None or crop.size == 0:
        return frame

    plate_text, conf = read_plate(crop)

    snapshot_path = None
    if save_snapshot and plate_text:
        import os
        os.makedirs('snapshots', exist_ok=True)
        from datetime import datetime
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        snapshot_path = f'snapshots/{plate_text}_{ts}.jpg'
        cv2.imwrite(snapshot_path, crop)

    if plate_text and conf > 0.4:
        owner, authorized = check_and_log(
            plate_text, camera, class_name, snapshot_path
        )
        draw_plate_result(frame, x1, y1, x2, y2, plate_text, owner, authorized)
        print(f'[ANPR] {class_name} | Plate: {plate_text} | Owner: {owner} | Auth: {authorized}')

    return frame
