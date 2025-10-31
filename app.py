import os
import cv2
import time
import numpy as np
from collections import deque
from flask import Flask, render_template, Response, jsonify
import mediapipe as mp
import tensorflow as tf

# --- 1. PRE-PROCESSING FUNCTIONS ---
def normalize_landmarks(keypoints):
    """Normalizes landmarks based on shoulder position and distance."""
    arr = np.asarray(keypoints, dtype=np.float32).reshape(-1, 3)
    if arr.shape[0] <= 12:
        return arr.flatten()

    left_shoulder = arr[11]
    right_shoulder = arr[12]

    if np.all(left_shoulder == 0) or np.all(right_shoulder == 0):
        return arr.flatten()

    midpoint = (left_shoulder + right_shoulder) / 2.0
    arr_centered = arr - midpoint

    shoulder_dist = float(np.linalg.norm(left_shoulder - right_shoulder))
    if shoulder_dist > 1e-6:
        arr_centered /= shoulder_dist

    return arr_centered.flatten()

# --- 2. MODEL & CONSTANTS ---
MAX_SEQ_LENGTH = 60
FEATURE_COUNT_BASE = 225

base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "model/modelo_final.h5")
labels_path = os.path.join(base_dir, "model/labels.txt")

model = tf.keras.models.load_model(model_path)

with open(labels_path, "r", encoding="utf-8") as f:
    labels = [line.strip() for line in f.readlines() if line.strip()]
idx2label = {i: label for i, label in enumerate(labels)}

# --- 3. MEDIAPIPE SETUP ---
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
hands = mp_hands.Hands(max_num_hands=2,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# --- 4. FLASK SETUP ---
app = Flask(__name__)

sequence_buffer = deque(maxlen=MAX_SEQ_LENGTH)
last_prediction = ""
last_prediction_time = 0

# --- 5. FRAME GENERATOR ---
def gen_frames():
    global last_prediction, last_prediction_time
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results_pose = pose.process(image)
        results_hands = hands.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Draw landmarks for visualization
        if results_pose.pose_landmarks:
            mp_drawing.draw_landmarks(image, results_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        if results_hands.multi_hand_landmarks:
            for hand_landmarks in results_hands.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # --- Feature extraction ---
        keypoints = []
        if results_pose.pose_landmarks:
            keypoints.extend([[lm.x, lm.y, lm.z] for lm in results_pose.pose_landmarks.landmark])
        else:
            keypoints.extend([[0,0,0]]*33)

        left_hand, right_hand = [[0,0,0]]*21, [[0,0,0]]*21
        if results_hands.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(results_hands.multi_hand_landmarks,
                                                  results_hands.multi_handedness):
                label = handedness.classification[0].label.lower()
                coords = [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]
                if label == "left":
                    left_hand = coords
                elif label == "right":
                    right_hand = coords

        keypoints.extend(left_hand)
        keypoints.extend(right_hand)

        normalized = normalize_landmarks(keypoints)
        sequence_buffer.append(normalized)

        # --- Prediction ---
        prediction_text = ""
        if len(sequence_buffer) == MAX_SEQ_LENGTH:
            input_tensor = np.expand_dims(np.array(sequence_buffer), axis=0)
            predictions = model.predict(input_tensor, verbose=0)[0]

            top_idx = int(np.argmax(predictions))
            prediction_text = idx2label[top_idx]
            confidence = float(predictions[top_idx])

            # throttle updates (e.g. only every 1.5s)
            if time.time() - last_prediction_time > 1.5:
                last_prediction = f"{prediction_text} ({confidence*100:.1f}%)"
                last_prediction_time = time.time()



        ret, buffer = cv2.imencode('.jpg', image)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

# --- 6. ROUTES ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/prediction')
def prediction():
    return jsonify({"text": last_prediction})

# --- 7. START SERVER ---
if __name__ == '__main__':
    app.run(debug=True)
