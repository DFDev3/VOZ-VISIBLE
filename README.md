# Voz Visible

Real-time sign language recognition in the browser. The app reads your webcam, tracks your body and hands, and turns signs into words on screen.

## How It Works

1. **Capture**: OpenCV reads frames from the webcam.
2. **Landmarks**: MediaPipe extracts pose and hand landmarks for each frame (75 points × 3 coordinates).
3. **Normalization**: landmarks are centered on the midpoint between the shoulders and scaled by shoulder width, so predictions don't depend on where you stand or how close you are to the camera.
4. **Sequence model**: the last 60 frames go into a TensorFlow/Keras sequence model, which predicts the sign.
5. **Web interface**: Flask streams the annotated video and serves the latest prediction, which the page shows live.

## Vocabulary

The model recognizes **30 signs**, covering greetings, family, places, feelings and question words:

> Hola, Adiós, Gracias, Por favor, Perdón, Sí, No, Yo, Tú, Todos, Amigo, Madre, Padre, Niño, Familia, Casa, Colegio, Hospital, Trabajo, Estudiar, Comer, Beber, Agua, Feliz, Triste, Qué, Quién, Dónde, Cuándo, Cuánto

## Tech Stack

Python · TensorFlow / Keras · MediaPipe · OpenCV · NumPy · Flask · JavaScript

## Project Structure

```
app.py                Flask app: video stream + live prediction
inference.py          standalone webcam inference (no web server)
model/                trained models (.h5) and labels.txt
templates/index.html  page that shows the stream and polls /prediction
```

## Endpoints

| Route | What it does |
|---|---|
| `/` | Web interface |
| `/video_feed` | Webcam stream with landmarks drawn |
| `/prediction` | Latest recognized sign, as JSON |

## Running Locally

Requirements: Python 3.10 or 3.11 (TensorFlow 2.12) and a webcam.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app.py                 # open http://127.0.0.1:5000
```

To test the model without the web interface, run `python inference.py`.

## Author

**Deniss Felipe Diaz Delgado** · [GitHub](https://github.com/DFDev3) · [LinkedIn](https://www.linkedin.com/in/deniss-diaz)
