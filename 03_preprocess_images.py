import os
import glob
import cv2
import numpy as np
from pathlib import Path

# ---------- Absolute Path Setup ----------
BASE_DIR = Path(r"C:\Users\rraks\Desktop\VisionWake")
RAW_DIR = BASE_DIR / "data" / "raw" / "mrl_eye" / "mrleyedataset"  # Updated to your actual nested dataset path
OUT_DIR = BASE_DIR / "data" / "processed"
EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".pgm")

SIZE = 64
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

def letterbox(img, size):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(int(h * s), 1), max(int(w * s), 1)
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size), int(np.median(r)), dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = r
    return canvas

def preprocess(img):
    if img.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return letterbox(clahe.apply(img), SIZE)

if __name__ == "__main__":
    if not RAW_DIR.exists():
        raise SystemExit(f"❌ Error: Raw directory does not exist: {RAW_DIR}")

    print(f"Scanning raw directory: {RAW_DIR}")
    files = [f for f in RAW_DIR.glob("**/*") if f.suffix.lower() in EXTS]
    print(f"Found {len(files)} image files to process.")

    done = skipped = 0
    for path in files:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            skipped += 1
            continue
        
        # Maintain subfolder structure relative to raw root
        rel = path.relative_to(RAW_DIR)
        out_path = OUT_DIR / rel.with_suffix(".png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        
        cv2.imwrite(str(out_path), preprocess(img))
        done += 1

    print(f"\n✓ Processed: {done} | Skipped (corrupt): {skipped}")
    print(f"Processed images saved to -> {OUT_DIR}")