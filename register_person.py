import cv2
import numpy as np
import os
from database import init_db, add_person, get_all_persons

PERSONS_DIR = 'persons_photos'

def capture_from_webcam(name):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Webcam not found.')
        return None

    print('Press SPACE to capture face, Q to cancel.')
    frame_captured = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.putText(frame, 'Press SPACE to capture | Q to cancel',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow('Capture Face', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            frame_captured = frame.copy()
            break
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return frame_captured

def load_from_photo(path):
    if not os.path.exists(path):
        print(f'File not found: {path}')
        return None
    return cv2.imread(path)

def get_face_embedding(frame):
    try:
        import insightface
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name='buffalo_l')
        app.prepare(ctx_id=0, det_size=(640, 640))
        faces = app.get(frame)
        if not faces:
            print('No face detected in image.')
            return None
        return faces[0].embedding
    except ImportError:
        print('InsightFace not installed. Run: pip install insightface onnxruntime')
        return None

def save_photo(frame, name):
    os.makedirs(PERSONS_DIR, exist_ok=True)
    filename = f'{PERSONS_DIR}/{name.replace(" ", "_")}.jpg'
    cv2.imwrite(filename, frame)
    print(f'Photo saved: {filename}')
    return filename

def main():
    init_db()
    print('\n=== Person Registration System ===')
    print('Commands: add | list | quit\n')

    while True:
        cmd = input('Command: ').strip().lower()

        if cmd == 'add':
            name   = input('Full name: ').strip()
            role   = input('Role (faculty/student/staff): ').strip().lower()
            source = input('Source (webcam/photo): ').strip().lower()

            frame = None
            if source == 'webcam':
                frame = capture_from_webcam(name)
            elif source == 'photo':
                path  = input('Photo path: ').strip()
                frame = load_from_photo(path)
            else:
                print('Invalid source. Use webcam or photo.')
                continue

            if frame is None:
                print('No image captured. Skipping.')
                continue

            save_photo(frame, name)
            print('Extracting face embedding...')
            embedding = get_face_embedding(frame)

            if embedding is not None:
                add_person(name, role, embedding)
                print(f'Person registered with face embedding: {name}')
            else:
                add_person(name, role, embedding=None)
                print(f'Person registered without embedding (no face detected): {name}')

        elif cmd == 'list':
            persons = get_all_persons()
            if not persons:
                print('No persons registered.')
            else:
                print(f'\n{"ID":<5} {"Name":<25} {"Role":<15} {"Embedding"}')
                print('-' * 60)
                for p in persons:
                    has_emb = 'YES' if p['embedding'] is not None else 'NO'
                    print(f'{p["id"]:<5} {p["name"]:<25} {p["role"]:<15} {has_emb}')
            print()

        elif cmd == 'quit':
            break

        else:
            print('Unknown command. Use: add | list | quit')

if __name__ == '__main__':
    main()
