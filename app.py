# ============================================================
# Real-Time Hand Gesture Recognition via Webcam
# File: app.py
# Run: python app.py
# Press Q to quit.
# ============================================================

import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model

# ── CONFIG ──────────────────────────────────────────────────
MODEL_PATH    = "models/best_model.keras"   # swap to gesture_model.h5 if needed
ENCODER_PATH  = "models/label_encoder.pkl"
IMG_SIZE      = (64, 64)
CONF_THRESHOLD = 0.60   # only show label when confidence > 60%

# ROI (Region Of Interest) — user places hand inside this box
ROI_TOP, ROI_BOTTOM = 100, 400
ROI_LEFT, ROI_RIGHT = 100, 400

# ── Load model & label encoder ──────────────────────────────
print("Loading model …")
model = load_model(MODEL_PATH)

with open(ENCODER_PATH, "rb") as f:
    le = pickle.load(f)

class_names = list(le.classes_)
print(f"Classes: {class_names}")
print("Webcam starting … press Q to quit.\n")

# ── Open webcam ─────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Cannot open webcam. Check camera connection.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame — exiting.")
        break

    # Mirror effect (more natural for selfie-style use)
    frame = cv2.flip(frame, 1)

    # ── Draw ROI box ────────────────────────────────────────
    cv2.rectangle(frame,
                  (ROI_LEFT, ROI_TOP), (ROI_RIGHT, ROI_BOTTOM),
                  (0, 255, 0), 2)
    cv2.putText(frame, "Place hand here",
                (ROI_LEFT, ROI_TOP - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

    # ── Crop, convert, resize, normalise ────────────────────
    roi         = frame[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]
    roi_gray    = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_resized = cv2.resize(roi_gray, IMG_SIZE)
    roi_norm    = roi_resized.astype(np.float32) / 255.0
    roi_input   = roi_norm.reshape(1, IMG_SIZE[0], IMG_SIZE[1], 1)

    # ── Predict ─────────────────────────────────────────────
    preds      = model.predict(roi_input, verbose=0)[0]
    class_idx  = np.argmax(preds)
    confidence = preds[class_idx]
    label      = class_names[class_idx]

    # ── Display result ──────────────────────────────────────
    if confidence >= CONF_THRESHOLD:
        display = f"{label}  ({confidence * 100:.1f}%)"
        color   = (0, 200, 0)          # green
    else:
        display = f"Uncertain ({confidence * 100:.1f}%)"
        color   = (0, 120, 255)        # orange

    cv2.putText(frame, display,
                (20, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)

    # Top-3 predictions mini-panel (bottom-left area)
    top3 = np.argsort(preds)[::-1][:3]
    for rank, idx in enumerate(top3):
        txt = f"#{rank+1} {class_names[idx]}: {preds[idx]*100:.1f}%"
        cv2.putText(frame, txt,
                    (20, 95 + rank * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow("Hand Gesture Recognition  |  Press Q to Quit", frame)

    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
        break

cap.release()
cv2.destroyAllWindows()
print("Webcam closed.")
