import cv2
import torch
import numpy as np
from ultralytics import YOLO

# -------- CONFIG --------
streams = [
    "http://10.54.43.235:81/stream",
    "http://10.54.43.172:81/stream",
    "http://10.54.43.224:81/stream",
    "http://10.54.43.93:81/stream"
]

IMG_SIZE = 640
CONF = 0.4

# -------- GPU --------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

model = YOLO("yolov8n.pt").to(device)

# -------- OPEN STREAMS (FIX APPLIED HERE) --------
caps = []
for url in streams:
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    caps.append(cap)

# -------- LOOP --------
while True:
    frames = []
    originals = []

    # -------- SAFE FRAME READ --------
    for cap in caps:
        ret, frame = cap.read()

        if not ret or frame is None:
            frames.append(None)
            originals.append(None)
            continue

        frames.append(frame)
        originals.append(frame.copy())

    # valid frames only
    valid_idx = [i for i, f in enumerate(frames) if f is not None]
    batch = [frames[i] for i in valid_idx]

    if len(batch) == 0:
        continue

    # -------- YOLO BATCH --------
    results = model(batch, imgsz=IMG_SIZE, device=device, conf=CONF, classes=[2])

    output = [None]*len(frames)

    for idx, res in zip(valid_idx, results):
        frame = originals[idx]
        count = 0

        for box in res.boxes.xyxy:
            count += 1
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

        cv2.putText(frame, f"Cars: {count}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        output[idx] = frame

    # -------- HANDLE DROPPED STREAMS --------
    for i in range(len(output)):
        if output[i] is None:
            output[i] = np.zeros((360, 480, 3), dtype=np.uint8)

    # -------- DISPLAY GRID --------
    resized = [cv2.resize(f, (480, 360)) for f in output]

    top = np.hstack((resized[0], resized[1]))
    bottom = np.hstack((resized[2], resized[3]))
    grid = np.vstack((top, bottom))

    cv2.imshow("4-Cam Traffic Monitor", grid)

    if cv2.waitKey(1) == 27:
        break

cv2.destroyAllWindows()