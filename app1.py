import os
import cv2 as cv
import numpy as np
import pandas as pd
from datetime import datetime

# ---------- CHECK OPENCV FACE MODULE ----------
if not hasattr(cv, 'face'):
    raise ImportError("Install opencv-contrib-python (pip install opencv-contrib-python)")

# ---------- PATH SETUP ----------
os.makedirs('faces', exist_ok=True)
os.makedirs('Classifiers', exist_ok=True)

# ---------- CSV SETUP ----------
if os.path.exists('id-names.csv'):
    id_names = pd.read_csv('id-names.csv')[['id', 'name']]
else:
    id_names = pd.DataFrame(columns=['id', 'name'])
    id_names.to_csv('id-names.csv', index=False)


# =========================================================
# -------------------- TAKE PHOTOS ------------------------
# =========================================================
def take_photos():
    global id_names

    print("\n===== PHOTO CAPTURE =====")
    user_id = int(input("Enter ID (1-10000): "))

    if user_id in id_names['id'].values:
        name = id_names[id_names['id'] == user_id]['name'].item()
        print(f"Welcome back {name}!")
    else:
        name = input("Enter your name: ")
        os.makedirs(f'faces/{user_id}', exist_ok=True)

        new_row = pd.DataFrame([{'id': user_id, 'name': name}])
        id_names = pd.concat([id_names, new_row], ignore_index=True)
        id_names.to_csv('id-names.csv', index=False)

    print("\nPress 's' to capture | 'q' to quit")
    input("Press ENTER to start...")

    camera = cv.VideoCapture(0)

    face_classifier = cv.CascadeClassifier(
        cv.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    photos_taken = 0

    while True:
        ret, img = camera.read()
        if not ret:
            print("Camera error")
            break

        grey = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

        faces = face_classifier.detectMultiScale(grey, 1.1, 5, minSize=(50, 50))

        key = cv.waitKey(1) & 0xFF

        for (x, y, w, h) in faces:
            cv.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 2)
            face_region = grey[y:y+h, x:x+w]

            if key == ord('s') and np.average(face_region) > 50:
                face_img = cv.resize(face_region, (220, 220))
                img_name = f'face.{user_id}.{datetime.now().microsecond}.jpeg'
                cv.imwrite(f'faces/{user_id}/{img_name}', face_img)

                photos_taken += 1
                print(f"{photos_taken} photos taken")

        cv.imshow('Capture', img)

        if key == ord('q'):
            break

    camera.release()
    cv.destroyAllWindows()


# =========================================================
# ---------------------- TRAIN ----------------------------
# =========================================================
def train_model():
    print("\n===== TRAINING MODEL =====")

    lbph = cv.face.LBPHFaceRecognizer_create(threshold=500)

    faces = []
    labels = []

    for user_id in os.listdir('faces'):
        path = os.path.join('faces', user_id)

        if not os.path.isdir(path):
            continue

        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                face = cv.imread(img_path)
                face = cv.cvtColor(face, cv.COLOR_BGR2GRAY)

                faces.append(face)
                labels.append(int(user_id))
            except:
                pass

    if len(faces) == 0:
        print("No images found. Capture photos first.")
        return False

    print("Training...")
    lbph.train(np.array(faces), np.array(labels))
    lbph.save('Classifiers/TrainedLBPH.yml')
    print("Training complete!")

    return True


# =========================================================
# -------------------- RECOGNITION ------------------------
# =========================================================
def recognize_faces():
    print("\n===== FACE RECOGNITION =====")

    if not os.path.exists('Classifiers/TrainedLBPH.yml'):
        print("Model not found. Train first.")
        return

    id_names = pd.read_csv('id-names.csv')[['id', 'name']]

    face_classifier = cv.CascadeClassifier(
        cv.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    lbph = cv.face.LBPHFaceRecognizer_create(threshold=500)
    lbph.read('Classifiers/TrainedLBPH.yml')

    camera = cv.VideoCapture(0)

    print("Press 'q' to exit recognition")

    while True:
        ret, img = camera.read()
        if not ret:
            break

        grey = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

        faces = face_classifier.detectMultiScale(grey, 1.1, 4)

        for (x, y, w, h) in faces:
            face_region = grey[y:y+h, x:x+w]
            face_region = cv.resize(face_region, (220, 220))

            label, trust = lbph.predict(face_region)

            try:
                name = id_names[id_names['id'] == label]['name'].item()
                cv.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv.putText(img, name, (x, y+h+30),
                           cv.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255))
            except:
                pass

        cv.imshow("Recognition", img)

        if cv.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv.destroyAllWindows()


# =========================================================
# ----------------------- MAIN ----------------------------
# =========================================================
if __name__ == "__main__":
    print("\n===== FACE RECOGNITION APP =====")

    take_photos()
    if train_model():
        recognize_faces()

    print("\nDone.")