import os
import cv2
import time
import importlib.util
import numpy as np
import mediapipe as mp
import pygame
import tensorflow as tf
from collections import deque
from pathlib import Path

# ---------- Absolute Path Setup ----------
BASE_DIR = Path(r"C:\Users\rraks\Desktop\VisionWake")
MODEL_PATH = BASE_DIR / "models" / "eye_cnn.keras"
PREP_SCRIPT = BASE_DIR / "src" / "03_preprocess_images.py"
TASK_PATH = BASE_DIR / "face_landmarker.task"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"❌ Could not find trained model at '{MODEL_PATH}'. Train the CNN first.")

if not TASK_PATH.exists():
    raise FileNotFoundError(
        f"❌ Could not find MediaPipe task model at '{TASK_PATH}'.\n"
        "Please make sure 'face_landmarker.task' is placed in your project root directory."
    )

# Load preprocessing module dynamically
spec = importlib.util.spec_from_file_location("prep", str(PREP_SCRIPT))
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)

print("Loading trained eye CNN model...")
model = tf.keras.models.load_model(str(MODEL_PATH))
model.predict(np.zeros((1, 64, 64, 1), dtype="float32"), verbose=0)   # warm-up

# ---------- Sounds Setup (Stereo 2-Channel Fix) ----------
pygame.mixer.init(frequency=44100, size=-16, channels=2)
def tone(freq, dur):
    t = np.linspace(0, dur, int(44100 * dur), False)
    arr = (np.sin(2 * np.pi * freq * t) * 16000).astype(np.int16)
    stereo_arr = np.column_stack((arr, arr))
    return pygame.sndarray.make_sound(stereo_arr)

beep_drowsy, beep_yawn = tone(1000, 0.8), tone(600, 0.4)
ch_d, ch_y = pygame.mixer.Channel(0), pygame.mixer.Channel(1)

# ---------- Modern MediaPipe Face Landmarker Setup ----------
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(TASK_PATH)),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_faces=1
)
face_landmarker = FaceLandmarker.create_from_options(options)

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_IDX = [78, 308, 13, 14, 82, 87, 312, 317]

def pts(lm, idx, w, h):
    return np.array([[lm[i].x * w, lm[i].y * h] for i in idx])

def crop_eye(img, p, margin=0.35):
    x1, y1 = p.min(axis=0); x2, y2 = p.max(axis=0)
    size = max(x2 - x1, (y2 - y1) * 1.6) * (1 + margin)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    xa, xb = int(max(cx - size / 2, 0)), int(min(cx + size / 2, img.shape[1]))
    ya, yb = int(max(cy - size / 3, 0)), int(min(cy + size / 3, img.shape[0]))
    c = img[ya:yb, xa:xb]
    return c if c.size else None

def mar(p):
    width = np.linalg.norm(p[0] - p[1])
    if width == 0:
        return 0.0
    return (np.linalg.norm(p[2] - p[3]) + np.linalg.norm(p[4] - p[5]) +
            np.linalg.norm(p[6] - p[7])) / (3.0 * width)

def head_pitch(lm):
    """~0.5 facing camera; larger = looking down."""
    nose, forehead, chin = lm[1].y, lm[10].y, lm[152].y
    return (nose - forehead) / max(chin - forehead, 1e-6)

def head_yaw(lm):
    """~0.5 facing camera; moves toward 0 or 1 when turning sideways."""
    nose, left, right = lm[1].x, lm[234].x, lm[454].x
    return (nose - left) / max(right - left, 1e-6)

# ---------- Settings & Tuning Thresholds ----------
CLOSED_PROB = 0.5        # p_open below this = eye closed
CLOSED_SECONDS = 1.5     # continuous closure -> alert
PERCLOS_WINDOW = 30      # seconds window
PERCLOS_LIMIT = 0.25     # 25% closed in window -> alert
MAR_THRESH = 0.45        # Yawn threshold (+/- keys adjust)
YAWN_SECONDS = 0.8
SMOOTH = 5
PITCH_DOWN = 0.62        # [ and ] keys adjust: above this = head down
YAW_LIMIT = 0.25         # |yaw - 0.5| above this = head turned sideways
HEAD_DOWN_SECONDS = 2.0

history = deque()
mar_buf = deque(maxlen=SMOOTH)
closed_start = yawn_start = head_down_start = None
yawn_counted = False
yawns = 0
last_yawn_msg = 0
fps_t, fps_n, fps = time.time(), 0, 0

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("❌ Could not open the camera. Try VideoCapture(1).")

print("✓ VisionWake Live Inference started. Press 'q' to quit, 'r' to reset, '+/-' for yawn threshold, '['/']' for pitch.")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    now = time.time()
    
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = face_landmarker.detect(mp_image)
    
    status, color = "ALERT", (0, 200, 0)
    p_open, perclos, m, pitch, yaw = 1.0, 0.0, 0.0, 0.5, 0.5

    if result.face_landmarks:
        lm = result.face_landmarks[0]

        # ----- Head Pose Estimation -----
        pitch, yaw = head_pitch(lm), head_yaw(lm)
        head_down = pitch > PITCH_DOWN
        head_turned = abs(yaw - 0.5) > YAW_LIMIT
        eyes_reliable = not head_down and not head_turned

        # ----- Eye State via Trained CNN -----
        crops = []
        for idx in (RIGHT_EYE, LEFT_EYE):
            c = crop_eye(frame, pts(lm, idx, w, h))
            if c is not None:
                crops.append(prep.preprocess(c))
        
        if len(crops) == 2:
            batch = np.array(crops, dtype="float32")[..., None] / 255.0
            p_open = float(model.predict(batch, verbose=0).mean())
        
        is_closed = (p_open < CLOSED_PROB) and eyes_reliable

        # ----- Temporal Logic (PERCLOS & Long Closure) -----
        if eyes_reliable:
            history.append((now, is_closed))
        while history and now - history[0][0] > PERCLOS_WINDOW:
            history.popleft()
        perclos = sum(c for _, c in history) / len(history) if history else 0.0

        if is_closed:
            closed_start = closed_start or now
        else:
            closed_start = None
        long_closure = closed_start is not None and now - closed_start >= CLOSED_SECONDS

        # ----- Head Down Timer -----
        if head_down:
            head_down_start = head_down_start or now
        else:
            head_down_start = None
        long_head_down = head_down_start is not None and now - head_down_start >= HEAD_DOWN_SECONDS

        # ----- Yawn Detection Logic -----
        mar_buf.append(mar(pts(lm, MOUTH_IDX, w, h)))
        m = float(np.mean(mar_buf))
        if m > MAR_THRESH:
            yawn_start = yawn_start or now
            if now - yawn_start >= YAWN_SECONDS and not yawn_counted:
                yawns += 1
                yawn_counted = True
                last_yawn_msg = now
                if not ch_y.get_busy():
                    ch_y.play(beep_yawn)
        else:
            yawn_start, yawn_counted = None, False

        # ----- Decision & Audio Alerts -----
        if long_closure or perclos > PERCLOS_LIMIT:
            status, color = "DROWSY! WAKE UP", (0, 0, 255)
            if not ch_d.get_busy():
                ch_d.play(beep_drowsy)
        elif long_head_down:
            status, color = "HEAD DOWN - LOOK AHEAD", (0, 140, 255)
            if not ch_d.get_busy():
                ch_d.play(beep_yawn)
        elif head_turned:
            status, color = "HEAD TURNED (eyes not checked)", (0, 200, 255)
        elif now - last_yawn_msg < 2.0:
            status, color = "YAWN DETECTED", (0, 165, 255)
        elif yawns >= 3:
            status, color = "TIRED (many yawns)", (0, 165, 255)

        # Draw Landmarks
        for p in (pts(lm, RIGHT_EYE, w, h), pts(lm, LEFT_EYE, w, h), pts(lm, MOUTH_IDX, w, h)):
            for x, y in p.astype(int):
                cv2.circle(frame, (x, y), 2, (0, 255, 255), -1)
    else:
        status, color = "NO FACE", (0, 165, 255)
        closed_start = yawn_start = head_down_start = None

    # ----- FPS Calculation -----
    fps_n += 1
    if time.time() - fps_t >= 1:
        fps, fps_n, fps_t = fps_n, 0, time.time()

    # UI Head-Up Display Overlays
    cv2.putText(frame, f"p_open {p_open:.2f}  PERCLOS {perclos:.2f}  Yawns {yawns}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
    cv2.putText(frame, f"MAR {m:.2f}(thr {MAR_THRESH:.2f})  pitch {pitch:.2f}(thr {PITCH_DOWN:.2f})  yaw {yaw:.2f}",
                (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
    cv2.putText(frame, f"FPS {fps}", (w - 90, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame, status, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)
    cv2.imshow("VisionWake | q quit | r reset | +/- yawn | [ ] head-down thr | s screenshot", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("r"):
        yawns = 0
        history.clear()
    elif key in (ord("+"), ord("=")):
        MAR_THRESH = min(MAR_THRESH + 0.05, 1.0)
    elif key in (ord("-"), ord("_")):
        MAR_THRESH = max(MAR_THRESH - 0.05, 0.15)
    elif key == ord("]"):
        PITCH_DOWN = min(PITCH_DOWN + 0.02, 1.0)
    elif key == ord("["):
        PITCH_DOWN = max(PITCH_DOWN - 0.02, 0.4)
    elif key == ord("s"):
        fn = str(BASE_DIR / "outputs" / f"screenshot_{int(now)}.png")
        cv2.imwrite(fn, frame)
        print("Saved screenshot ->", fn)

cap.release()
cv2.destroyAllWindows()