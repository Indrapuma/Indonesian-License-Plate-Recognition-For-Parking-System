import cv2
import time
import numpy as np
import re
import os

from ultralytics import YOLO
import easyocr

# Kalau kamu punya DB class sendiri, keep ini
from database import ParkingDatabase


# =========================
# CONFIG
# =========================
REPO_ID = "morsetechlab/yolov11-license-plate-detection"
WEIGHTS_FILENAME = "license-plate-finetune-v1n.pt"  # v1n paling ringan
CONF_THRES = 0.25
OCR_MIN_PROB = 0.40


def clamp_bbox(x1, y1, x2, y2, w, h):
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w))
    y2 = max(0, min(int(y2), h))
    return x1, y1, x2, y2


def clean_plate_text(text: str) -> str:
    # keep alnum only + uppercase
    return re.sub(r"[^0-9A-Za-z]", "", text).upper()


def refine_plate_indonesia(raw_text: str) -> str:
    """
    Refine Indonesian plate pattern: [Area] [Number] [Suffix]
    Example: B 1234 ABC
    Logic:
    - Area: 1-2 letters
    - Number: 1-4 digits
    - Suffix: 1-3 letters
    - Expiry: Often read at the end (e.g. 0927), should be removed.
    """
    if not raw_text:
        return ""

    # Mapping common OCR errors
    char_map = {
        '0': 'O', '1': 'I', '2': 'Z', '4': 'A', '5': 'S', '6': 'G', '7': 'T', '8': 'B'
    }
    num_map = {
        'O': '0', 'D': '0', 'I': '1', 'Z': '2', 'A': '4', 'S': '5', 'G': '6', 'T': '7', 'B': '8'
    }

    # 1. Determine Area Code (1 or 2 letters)
    area = ""
    idx = 0
    # First char is always a letter
    c1 = raw_text[0]
    area += char_map.get(c1, c1) if not c1.isalpha() else c1
    idx += 1

    # Check second char
    if idx < len(raw_text):
        c2 = raw_text[idx]
        # If second char is a letter, it's part of area code (e.g. AB, AD, etc)
        # But if it's a number, area code is only 1 char (e.g. B, D, F)
        if c2.isalpha() or (not c2.isdigit() and char_map.get(c2, '').isalpha()):
            area += char_map.get(c2, c2) if not c2.isalpha() else c2
            idx += 1

    # 2. Extract Numbers (1-4 digits)
    numbers = ""
    num_count = 0
    while idx < len(raw_text) and num_count < 4:
        c = raw_text[idx]
        if c.isdigit() or num_map.get(c, '').isdigit():
            numbers += num_map.get(c, c)
            num_count += 1
            idx += 1
        else:
            # If we hit a letter before 4 digits, stop number extraction
            break

    # 3. Extract Suffix (1-3 letters)
    suffix = ""
    suffix_count = 0
    while idx < len(raw_text) and suffix_count < 3:
        c = raw_text[idx]
        if c.isalpha() or char_map.get(c, '').isalpha():
            suffix += char_map.get(c, c) if not c.isalpha() else c
            suffix_count += 1
            idx += 1
        else:
            # If we hit a number (likely expiry date), stop suffix extraction
            break

    refined = area + numbers + suffix
    
    # 4. Strict Validation (Indonesian Pattern)
    # Pattern: 1-2 letters, 1-4 digits, 1-3 letters
    if re.match(r"^[A-Z]{1,2}\d{1,4}[A-Z]{1,3}$", refined):
        return refined
    
    return "" # Invalid pattern


def preprocess_plate_for_ocr(plate_roi_bgr):
    """
    OCR biasanya lebih stabil kalau:
    - grayscale
    - sedikit denoise
    - threshold adaptive / otsu
    """
    gray = cv2.cvtColor(plate_roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    # Otsu threshold
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Optional: invert kalau plate gelap di background terang (kadang OCR lebih cocok)
    # th = 255 - th

    return th


def process_frame(frame, plate_model, reader, db, target_size=(640, 480)):
    frame_resized = cv2.resize(frame, target_size)
    h, w = frame_resized.shape[:2]

    # DETECT PLATE (jangan pakai classes COCO di sini)
    results = plate_model.predict(frame_resized, conf=CONF_THRES, verbose=False)

    for r in results:
        if r.boxes is None or len(r.boxes) == 0:
            continue

        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = clamp_bbox(x1, y1, x2, y2, w, h)
            if x2 <= x1 or y2 <= y1:
                continue

            plate_roi = frame_resized[y1:y2, x1:x2]
            if plate_roi.size == 0:
                continue

            # Optional preprocess for OCR
            plate_for_ocr = preprocess_plate_for_ocr(plate_roi)

            # OCR on plate only
            ocr_results = reader.readtext(plate_for_ocr)
            if not ocr_results:
                # draw bbox even if OCR fails (optional)
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(frame_resized, "PLATE", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                continue

            # Join all detected text blocks to get the full plate (e.g., "B 1234 ABC")
            full_text = ""
            for (bbox, text, prob) in ocr_results:
                clean_part = clean_plate_text(text)
                full_text += clean_part

            # Refine for Indonesian pattern
            refined_text = refine_plate_indonesia(full_text)
            
            # Use max probability from the blocks for simplicity
            max_prob = max([res[2] for res in ocr_results])

            if len(refined_text) >= 3 and max_prob >= OCR_MIN_PROB:
                action = db.log_vehicle(refined_text)
                
                # Visual
                color = (0, 255, 0) if action != "DUPLICATE" else (0, 255, 255)
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), color, 2)
                label = f"{refined_text} ({action}) {max_prob:.2f}"
                cv2.putText(frame_resized, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if action != "DUPLICATE":
                    print(f"[{action}] Plate: {refined_text} (Raw: {full_text}, Conf: {max_prob:.2f})")
            else:
                # OCR kurang yakin / text kependekan
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(frame_resized, f"OCR low ({max_prob:.2f})", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    return frame_resized


def load_plate_model():
    model_path = os.path.join("models", "license-plate-finetune-v1n.pt")
    if not os.path.exists(model_path):
        # Fallback to downloading if local file is missing (optional, but let's stick to local as requested)
        print(f"[WARNING] Local model not found at {model_path}. Trying to load from HF...")
        return YOLO("morsetechlab/yolov11-license-plate-detection")
    return YOLO(model_path)


def run_alpr(source=0):
    # Load model from local folder
    plate_model = load_plate_model()

    # OCR reader
    reader = easyocr.Reader(['en'], gpu=False)

    # DB logger
    db = ParkingDatabase()

    # detect if image
    is_image = isinstance(source, str) and source.lower().split(".")[-1] in ["jpg", "jpeg", "png", "bmp", "webp"]

    if is_image:
        frame = cv2.imread(source)
        if frame is None:
            print(f"[ERROR] Could not read image: {source}")
            return

        out = process_frame(frame, plate_model, reader, db)
        cv2.imshow("ALPR Result", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # video / webcam
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {source}")
        return

    print("ALPR Running... press 'q' to quit.")
    last_t = time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_count += 1
        # Performance: Process every 2nd frame
        if frame_count % 2 != 0:
            continue

        try:
            out = process_frame(frame, plate_model, reader, db)
            
            # FPS display (simple)
            now = time.time()
            dt = now - last_t
            last_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            cv2.putText(out, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            cv2.imshow("ALPR System", out)
        except Exception as e:
            print(f"Error processing frame: {e}")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys

    input_source = sys.argv[1] if len(sys.argv) > 1 else 0

    # convert webcam index if numeric
    try:
        input_source = int(input_source)
    except ValueError:
        pass

    run_alpr(input_source)
