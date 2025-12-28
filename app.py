import os
import cv2
import time
from flask import Flask, render_template, Response, jsonify
import easyocr

from main import load_plate_model, process_frame, ParkingDatabase

app = Flask(__name__)
db = ParkingDatabase()

# Initialize Models
model = load_plate_model()
reader = easyocr.Reader(['en'], gpu=False)

def generate_frames():
    cap = cv2.VideoCapture(0)
    frame_count = 0
    
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        frame_count += 1
        
        if frame_count % 2 != 0:
            frame_resized = cv2.resize(frame, (640, 480))
            ret, buffer = cv2.imencode('.jpg', frame_resized)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            continue

        try:
            frame = process_frame(frame, model, reader, db, target_size=(640, 480))
        except Exception as e:
            print(f"Error: {e}")
        
        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/logs')
def get_logs():
    return jsonify(db.get_all_logs())

@app.route('/api/stats')
def get_stats():
    active = db.get_active_vehicles()
    all_logs = db.get_all_logs()
    return jsonify({
        "active_vehicles": len(active),
        "total_entries": len(all_logs)
    })

if __name__ == "__main__":
    app.run(debug=True, port=5001)
