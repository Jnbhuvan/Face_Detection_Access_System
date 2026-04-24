import os
import base64
import cv2 as cv
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ---------------- CONFIG ----------------
MODEL_PATH = 'Classifiers/TrainedLBPH.yml'
CONFIDENCE_THRESHOLD = 80  # lower = stricter

# ---------------- LOAD DATA ----------------
if os.path.exists('id-names.csv'):
    id_names = pd.read_csv('id-names.csv')[['id', 'name']]
else:
    id_names = pd.DataFrame(columns=['id', 'name'])

# Haar Cascade
face_classifier = cv.CascadeClassifier(
    cv.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# LBPH
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    recognizer = cv.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)
    return recognizer


# ---------------- ROUTES ----------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/success')
def success():
    return render_template('success.html')

@app.route('/verify', methods=['POST'])
def verify():
    recognizer = load_model()

    if recognizer is None:
        return jsonify({"status": "error", "message": "System Not Trained"})

    data = request.json.get('image')

    if not data:
        return jsonify({"status": "error", "message": "No Image Provided"})

    # Decode base64
    img_data = base64.b64decode(data.split(',')[1])
    np_arr = np.frombuffer(img_data, np.uint8)
    img = cv.imdecode(np_arr, cv.IMREAD_COLOR)

    grey = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    faces = face_classifier.detectMultiScale(grey, 1.1, 4)

    if len(faces) == 0:
        return jsonify({"status": "error", "message": "No Face Detected"})

    for (x, y, w, h) in faces:
        face = grey[y:y+h, x:x+w]
        face = cv.resize(face, (220, 220))

        label, confidence = recognizer.predict(face)

        if confidence < CONFIDENCE_THRESHOLD:
            try:
                name = id_names[id_names['id'] == label]['name'].item()
                return jsonify({
                    "status": "success",
                    "message": f"Access Granted",
                    "name": name,
                    "confidence": float(confidence)
                })
            except:
                pass

    return jsonify({
        "status": "denied",
        "message": "Unauthorized User"
    })


if __name__ == '__main__':
    app.run(debug=True)