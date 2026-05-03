import cv2
print('OpenCV loaded OK')

import easyocr
print('EasyOCR loading models...')
reader = easyocr.Reader(['en'], gpu=False)
print('EasyOCR ready')

cap = cv2.VideoCapture('videos/main_gate/21.mp4')
ret, frame = cap.read()
cap.release()

if not ret:
    print('ERROR: Could not read video frame')
else:
    print(f'Frame loaded: {frame.shape}')
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    results = reader.readtext(gray, detail=1)
    print(f'Text regions found: {len(results)}')
    for (_, text, conf) in results:
        if conf > 0.4:
            print(f'  Text: {text} | Conf: {conf:.2f}')
