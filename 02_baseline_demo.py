import cv2, time
import numpy as np
import pygame

# ---------- sounds ----------
pygame.mixer.init(frequency=44100, size=-16, channels=2)
def tone(freq, dur):
    t = np.linspace(0, dur, int(44100 * dur), False)
    mono = (np.sin(2 * np.pi * freq * t) * 16000).astype(np.int16)
    return pygame.sndarray.make_sound(np.column_stack((mono, mono)))

beep_drowsy = tone(1000, 0.6)     # high = drowsy
beep_yawn = tone(600, 0.3)        # low = yawn
ch_drowsy = pygame.mixer.Channel(0)
ch_yawn = pygame.mixer.Channel(1)

# ---------- state variables ----------
blinks = 0
yawns = 0
closed_start = None
yawn_start = None
is_blinking = False
is_yawning = False

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open the camera. Try VideoCapture(1).")

print("✓ VisionWake Fast-Response Demo started. Press 'q' to quit, 'r' to reset counters.")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    now = time.time()
    
    status, color = "ALERT", (0, 200, 0)

    # Focus on central driver region (face box estimation)
    x1, x2 = int(w * 0.3), int(w * 0.7)
    y1, y2 = int(h * 0.2), int(h * 0.8)
    face_box = gray[y1:y2, x1:x2]
    
    fh, fw = face_box.shape
    upper_face = face_box[0:int(fh * 0.5), :]  # Eye region
    lower_face = face_box[int(fh * 0.5):fh, :]  # Mouth region

    # Compute openness/activity via pixel variance
    eye_act = float(np.std(upper_face))
    mouth_act = float(np.std(lower_face))

    # Responsive thresholds
    EYE_CLOSED_LIMIT = 24.0
    MOUTH_OPEN_LIMIT = 45.0

    # ----- Eye closure & Blink detection (Fast-response) -----
    if eye_act < EYE_CLOSED_LIMIT:
        if not is_blinking:
            is_blinking = True
            closed_start = now
        else:
            # Prolonged closure (drowsiness warning after 1.2s)
            if now - closed_start >= 1.2:
                status, color = "DROWSY! WAKE UP", (0, 0, 255)
                if not ch_drowsy.get_busy():
                    ch_drowsy.play(beep_drowsy)
    else:
        if is_blinking:
            duration = now - closed_start
            if duration < 0.5:  # Fast blink count
                blinks += 1
            is_blinking = False
        closed_start = None

    # ----- Yawn detection (Fast-response) -----
    if mouth_act > MOUTH_OPEN_LIMIT:
        if not is_yawning:
            is_yawning = True
            yawn_start = now
        else:
            # Trigger as soon as mouth stays open for >= 0.35 seconds
            if now - yawn_start >= 0.35:
                yawns += 1
                if not ch_yawn.get_busy():
                    ch_yawn.play(beep_yawn)
                # Reset timer so continuous yawning registers multiple distinct counts if held
                yawn_start = now + 0.5 
    else:
        is_yawning = False
        yawn_start = None

    if yawns >= 3 and status == "ALERT":
        status, color = "TIRED (many yawns)", (0, 165, 255)

    # Draw visual feedback
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.putText(frame, f"Eye Act: {eye_act:.1f}  Mouth Act: {mouth_act:.1f}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame, f"Blinks: {blinks}  Yawns: {yawns}",
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame, status, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

    cv2.imshow("VisionWake Fast Demo (q = quit, r = reset)", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("r"):
        blinks = yawns = 0

cap.release()
cv2.destroyAllWindows()