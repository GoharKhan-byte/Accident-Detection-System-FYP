import cv2
import numpy as np
import os
import mediapipe as mp
from database import get_all_persons, log_detection

PERSONS_DIR     = 'persons_photos'
RECOGNIZER_PATH = 'face_model.yml'

mp_face = mp.solutions.face_detection
detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)
recognizer = cv2.face.LBPHFaceRecognizer_create()

label_map = {}  # id -> name/role

def train_recognizer():
    global label_map
    persons = get_all_persons()
    faces, labels = [], []

    os.makedirs(PERSONS_DIR, exist_ok=True)

    for person in persons:
        photo_path = f'{PERSONS_DIR}/{person["name"].replace(" ", "_")}.jpg'
        if not os.path.exists(photo_path):
            continue

        img  = cv2.imread(photo_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        img  = cv2.resize(img, (100, 100))
        faces.append(img)
        labels.append(person['id'])
        label_map[person['id']] = {'name': person['name'], 'role': person['role']}

    if faces:
        recognizer.train(faces, np.array(labels))
        recognizer.save(RECOGNIZER_PATH)
        print(f'Face recognizer trained on {len(faces)} persons.')
    else:
        print('No person photos found — face recognition will flag all as Unknown.')

def load_recognizer():
    if os.path.exists(RECOGNIZER_PATH) and label_map:
        recognizer.read(RECOGNIZER_PATH)
        return True
    return False

def detect_face(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)
    if not results.detections:
        return None
    d = results.detections[0]
    bb = d.location_data.relative_bounding_box
    h, w = frame.shape[:2]
    x = max(0, int(bb.xmin * w))
    y = max(0, int(bb.ymin * h))
    fw = int(bb.width * w)
    fh = int(bb.height * h)
    face_crop = frame[y:y+fh, x:x+fw]
    if face_crop.size == 0:
        return None
    return face_crop

def recognize_face(face_crop):
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (100, 100))
    try:
        label_id, confidence = recognizer.predict(gray)
        if confidence < 80 and label_id in label_map:
            person = label_map[label_id]
            return person['name'], person['role'], confidence
    except Exception:
        pass
    return None, None, 999

def process_person(frame, box, camera, save_snapshot=False):
    face_crop = detect_face(frame)

    if face_crop is None:
        return frame, None, False

    name, role, confidence = recognize_face(face_crop)

    snapshot_path = None
    if save_snapshot:
        os.makedirs('snapshots', exist_ok=True)
        from datetime import datetime
        ts    = datetime.now().strftime('%Y%m%d_%H%M%S')
        label = name if name else 'unknown'
        snapshot_path = f'snapshots/{label}_{ts}.jpg'
        cv2.imwrite(snapshot_path, face_crop)

    x1, y1, x2, y2 = map(int, box)

    if name:
        color      = (0, 255, 0)
        display    = f'{name} ({role})'
        authorized = True
        log_detection(camera=camera, class_name='person',
                      person_name=name, authorized=1,
                      snapshot=snapshot_path)
        print(f'[FACE] Known: {name} | Conf: {confidence:.1f}')
    else:
        color      = (0, 0, 255)
        display    = 'Unknown'
        authorized = False
        log_detection(camera=camera, class_name='person',
                      person_name='Unknown', authorized=0,
                      snapshot=snapshot_path)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, display, (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    return frame, name, authorized

# Train on startup
train_recognizer()
