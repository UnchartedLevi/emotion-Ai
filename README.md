# STUDENTS-SURNAME_MAT.NO_EMOTION_DETECTION_WEB_APP

A simple Flask web app that demonstrates emotion detection from an uploaded image or live webcam capture.

Contents:
- `app.py` - Flask backend (prediction endpoints, SQLite persistence)
- `model.py` - Training script template (Keras/TensorFlow)
- `templates/index.html` - Frontend UI: upload + webcam capture
- `static/style.css` - Simple styling
- `requirements.txt` - Python dependencies
- `link_to_my_web_app.txt` - hosting link (placeholder)
- `users.db` - SQLite database created on first run (not checked into repo)
- `STUDENT_EMOTION_MODEL.h5` - expected trained model output (use `model.py` to create)

Quick start (local):
1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate    # on Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

2. (Optional) Train a model with `model.py` (or provide a trained model named `STUDENT_EMOTION_MODEL.h5` in the project root):

```bash
python model.py --epochs 10 --batch-size 32
```

3. Run the app:

```bash
python app.py
```

Open `http://127.0.0.1:5000`.

Notes & next steps:
- `model.py` contains a placeholder random-data loader; replace `load_data()` with a real dataset loader (FER2013 recommended).
- If TensorFlow is not installed, the app will use a random/dummy predictor. Install TensorFlow to enable real predictions.
- The SQLite DB `users.db` is created automatically on first run and stores submissions (name, timestamp, image blob, prediction).
- For deployment, consider using Gunicorn + a WSGI wrapper and a hosted model (or package the model with the app).

Security & privacy:
- This project stores uploaded images in the local SQLite DB. For production, be careful about storage, retention, and consent.

Instructor/Student: replace `STUDENTS-SURNAME_MAT.NO` with your actual surname and matric number when submitting.
