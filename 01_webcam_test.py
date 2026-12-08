import cv2
from pathlib import Path

# 0 = default webcam. Try 1 or 2 if the window is black or the camera is not found.
CAMERA_INDEX = 0

# Screenshots are saved here
OUT_DIR = Path(r"C:\Users\rraks\Desktop\VisionWake\outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)      # creates the folder if missing

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("Could not open the camera. Try CAMERA_INDEX = 1, or close other apps using the camera.")
    raise SystemExit

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Camera opened: {width}x{height}")
print("Press q to quit, s to save a screenshot.")
print("Screenshots will be saved in:", OUT_DIR)

shot = 0
while True:
    ok, frame = cap.read()
    if not ok:
        print("Failed to read a frame from the camera.")
        break

    cv2.imshow("Webcam Test (q = quit, s = save)", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("s"):
        path = OUT_DIR / f"webcam_shot_{shot}.png"
        if cv2.imwrite(str(path), frame):        # True only if the file was written
            print("Saved", path)
            shot += 1
        else:
            print("Save FAILED:", path)

cap.release()
cv2.destroyAllWindows()