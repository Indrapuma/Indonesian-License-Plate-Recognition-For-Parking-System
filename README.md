# Indonesian License Plate Recognition (ALPR) for Parking System

A high-performance, automated license plate recognition system specifically optimized for Indonesian vehicle plates. Built using **YOLOv8** for detection and **EasyOCR** for text recognition, this system integrates a complete parking management logic with a real-time web dashboard.

## 🚀 Key Features

*   **Optimized Indonesian Plate Recognition**:
    *   **Pattern Refinement**: Intelligent logic to parse and validate the standard Indonesian format: `[Area Code] [Number] [Suffix]`.
    *   **OCR Error Mapping**: Automated correction for common OCR misreads (e.g., mapping '0' to 'O' in area codes and 'O' to '0' in number sections).
    *   **Expiry Date Filtering**: Automatically detects and ignores the small expiry date digits (e.g., "09.27") often found on Indonesian plates.
*   **Intelligent Parking Logic**:
    *   **State-Aware Logging**: Enforces a strict `ENTRY` then `EXIT` workflow.
    *   **Cooldown System**: Prevents duplicate logs and rapid status bouncing (10s for EXIT cooldown, 60s for re-entry).
*   **Performance Built-in**:
    *   **Frame Skipping**: Process every 2nd frame to maintain high FPS during real-time inference.
    *   **Robust Error Handling**: Graceful recovery from processing errors using `try-except` blocks.
*   **Web-Based Monitoring**: Real-time dashboard built with Flask for live viewing of detected plates and parking logs.

## 🛠️ Technology Stack

*   **Computer Vision**: YOLOv11 (Finetuned for License Plates), OpenCV
*   **OCR Engine**: EasyOCR
*   **Backend**: Python, Flask
*   **Database**: SQLite
*   **Frontend**: HTML, Vanilla CSS

## 📦 Installation

This project uses `uv` for lightning-fast dependency management, but standard `pip` works too.

```bash
# Using uv (Recommended)
uv add -r requirements.txt

# Or using pip
pip install -r requirements.txt
```

## 🚦 How to Use

### 1. Web Dashboard (Real-time or File)
Perfect for monitoring through a browser.

**Webcam Mode:**
```bash
python app.py
```

**Video File Mode:**
```bash
python app.py path/to/video.mp4
```
Access the dashboard at: `http://127.0.0.1:5001`

### 2. Command Line Interface (main.py)
Direct execution with various input sources:

```bash
# Webcam
python main.py 0

# Video File
python main.py path/to/video.mp4

# Static Image
python main.py path/to/image.jpg
```

## 📂 Project Structure

*   `app.py`: Web server and dashboard logic.
*   `main.py`: Core ALPR pipeline (Detection -> Preprocessing -> OCR -> Refinement).
*   `database.py`: SQLite interface for persistent parking logs.
*   `models/`: Contains the finetuned YOLO weights.
*   `static/` & `templates/`: Dashboard UI components.

---
*Developed for efficient vehicle management.*
