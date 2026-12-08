import os
import glob
import time
import csv
import cv2
import numpy as np
import urllib.request
from pathlib import Path

# ---------- Absolute Path Setup ----------
BASE_DIR = Path(r"C:\Users\rraks\Desktop\VisionWake")
IMG_DIR = BASE_DIR / "data" / "test_faces"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

IMG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

IMAGES = [f for f in IMG_DIR.glob("**/*") if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]

# Auto-generate dummy face image if folder is empty
if len(IMAGES) == 0:
    print(f"ℹ️ No images found in '{IMG_DIR}'. Generating a synthetic test face image...")
    dummy_face = np.ones((300, 300, 3), dtype=np.uint8) * 200
    cv2.circle(dummy_face, (150, 150), 80, (150, 180, 220), -1)  # Head
    cv2.circle(dummy_face, (120, 130), 10, (50, 50, 50), -1)      # Left eye
    cv2.circle(dummy_face, (180, 130), 10, (50, 50, 50), -1)      # Right eye
    cv2.ellipse(dummy_face, (150, 180), (30, 15), 0, 0, 180, (50, 50, 50), -1) # Mouth
    
    sample_path = IMG_DIR / "sample_face.jpg"
    cv2.imwrite(str(sample_path), dummy_face)
    IMAGES = [sample_path]
    print(f"✓ Created dummy test image at: {sample_path}")

print(f"✓ Found {len(IMAGES)} test images for benchmarking.")

detectors = {}

# 1. Haar Cascade (Robust fallback lookup)
haar_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
if not os.path.exists(haar_path):
    # Fallback to local opencv path if cv2.data fails
    import cv2 as cv_pkg
    haar_path = os.path.join(os.path.dirname(cv_pkg.__file__), "data", "haarcascade_frontalface_default.xml")

if os.path.exists(haar_path):
    haar = cv2.CascadeClassifier(haar_path)
    detectors["Haar Cascade"] = lambda img: len(
        haar.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), scaleFactor=1.1, minNeighbors=5)
    )
else:
    print("⚠️ Haar Cascade XML file not found, skipping.")

# 2. HOG + SVM (dlib)
try:
    import dlib
    hog = dlib.get_frontal_face_detector()
    detectors["HOG + SVM"] = lambda img: len(hog(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 1))
except ImportError:
    print("ℹ️ dlib not installed, skipping HOG + SVM")

# 3. RetinaFace
try:
    from retinaface import RetinaFace
    def run_retina(img):
        r = RetinaFace.detect_faces(img)
        return len(r) if isinstance(r, dict) else 0
    detectors["RetinaFace"] = run_retina
except ImportError:
    print("ℹ️ retina-face not installed, skipping RetinaFace")

# 4. YOLOv8 Face Weights Validation & Auto-Redownload if Corrupt
YOLO_WEIGHTS = MODELS_DIR / "yolov8n-face.pt"
weights_valid = False

if YOLO_WEIGHTS.exists():
    # Check if file size is too small (e.g. less than 1MB means it's an error page or corrupted)
    if YOLO_WEIGHTS.stat().st_size > 1024 * 1024:
        weights_valid = True
    else:
        print("⚠️ Existing yolov8n-face.pt is corrupted or incomplete. Re-downloading...")
        YOLO_WEIGHTS.unlink()

if not weights_valid:
    print("Downloading verified YOLOv8 face weights...")
    try:
        url = "https://github.com/derronqi/yolov8-face/raw/master/weights/yolov8n-face.pt"
        urllib.request.urlretrieve(url, YOLO_WEIGHTS)
        if YOLO_WEIGHTS.stat().st_size > 1024 * 1024:
            weights_valid = True
            print("✓ YOLOv8 weights downloaded successfully!")
    except Exception as e:
        print(f"✗ Failed to download YOLOv8 weights: {e}")

if weights_valid:
    try:
        from ultralytics import YOLO
        yolo = YOLO(str(YOLO_WEIGHTS))
        detectors["YOLOv8"] = lambda img: len(yolo(img, verbose=False)[0].boxes)
    except Exception as e:
        print(f"ℹ️ Could not initialize YOLOv8 model: {e}")
else:
    print("ℹ️ Skipping YOLOv8 due to missing/invalid weights.")

if not detectors:
    raise SystemExit("❌ Error: No active face detectors available to benchmark.")

# ---------- Run Benchmark ----------
rows = [["Detector", "Detection rate %", "FPS", "Avg ms/image"]]
print("\nRunning benchmark across detectors...")

for name, fn in detectors.items():
    try:
        # Warm-up run
        test_img = cv2.imread(str(IMAGES[0]))
        if test_img is not None:
            fn(test_img)
        
        found = 0
        t0 = time.time()
        for p in IMAGES:
            img = cv2.imread(str(p))
            if img is not None and fn(img) > 0:
                found += 1
        dt = time.time() - t0
        
        rate = (found / len(IMAGES)) * 100
        fps = len(IMAGES) / dt if dt > 0 else 0
        ms_per_img = (1000 * dt) / len(IMAGES)
        
        rows.append([name, f"{rate:.1f}", f"{fps:.1f}", f"{ms_per_img:.1f}"])
        print(f"  -> {name:14s} | Rate: {rate:5.1f}% | Speed: {fps:6.1f} FPS ({ms_per_img:.1f} ms/img)")
    except Exception as e:
        print(f"  -> Error running {name}: {e}")

# Save output report
csv_output = OUTPUTS_DIR / "detector_comparison.csv"
with open(csv_output, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerows(rows)

print(f"\n✓ Saved comparison report -> {csv_output}")