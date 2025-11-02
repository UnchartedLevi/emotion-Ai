import os
import io
import base64
import sqlite3
from datetime import datetime
from flask import Flask, render_template, request, jsonify, g
from PIL import Image
import numpy as np

# Try importing tensorflow/keras; if unavailable, use dummy predictor
try:
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

DB_PATH = os.path.join(os.path.dirname(__file__), 'users.db')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'EMOTION_MODEL_PLACEHOLDER.json')

app = Flask(__name__)

# Simple list of emotion labels (adjust if using FER2013 or other dataset)
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# ------------------------ Database helpers ------------------------

def get_db():
    db = getattr(g, '_database', None)
    if db is None:
        db = g._database = sqlite3.connect(DB_PATH)
        db.row_factory = sqlite3.Row
    return db

@app.teardown_appcontext
def close_connection(exception):
    db = getattr(g, '_database', None)
    if db is not None:
        db.close()

def init_db():
    db = get_db()
    cur = db.cursor()
    cur.execute('''
        CREATE TABLE IF NOT EXISTS submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            timestamp TEXT,
            input_type TEXT,
            image BLOB,
            prediction TEXT
        )
    ''')
    db.commit()

# ------------------------ Model loading & prediction ------------------------

model = None

def load_emotion_model(path=MODEL_PATH):
    global model
    if TF_AVAILABLE and os.path.exists(path.replace('.json', '.h5')):
        try:
            model = load_model(path.replace('.json', '.h5'))
            print('Loaded Keras model from', path.replace('.json', '.h5'))
            return True
        except Exception as e:
            print('Failed to load Keras model:', e)
    # Fallback: None -> use dummy
    print('Using dummy (random) predictor')
    model = None
    return False

def predict_emotion_from_image_pil(img_pil):
    """Accepts a Pillow Image and returns predicted label and confidence."""
    # Ensure grayscale 48x48 (common for FER2013). If color, convert to grayscale.
    if img_pil.mode != 'L':
        img_pil = img_pil.convert('L')
    img_resized = img_pil.resize((48, 48))
    arr = np.asarray(img_resized).astype('float32') / 255.0
    arr = arr.reshape(1, 48, 48, 1)

    if model is not None:
        preds = model.predict(arr)
        top_idx = int(np.argmax(preds))
        label = EMOTION_LABELS[top_idx]
        confidence = float(np.max(preds))
        return label, confidence
    else:
        # Dummy: pick most-likely 'neutral' with some randomness
        rng = np.random.RandomState(int(datetime.now().timestamp() * 1000) % 2**32)
        probs = rng.rand(len(EMOTION_LABELS))
        probs = probs / probs.sum()
        top_idx = int(np.argmax(probs))
        return EMOTION_LABELS[top_idx], float(probs[top_idx])

# ------------------------ Routes ------------------------

@app.route('/')
def index():
    init_db()
    return render_template('index.html')

@app.route('/predict-image', methods=['POST'])
def predict_image():
    # Accepts form-data with 'image' file and optional 'name'
    name = request.form.get('name', '')
    file = request.files.get('image')
    if not file:
        return jsonify({'success': False, 'error': 'No image uploaded'}), 400
    try:
        img = Image.open(file.stream).convert('RGB')
    except Exception as e:
        return jsonify({'success': False, 'error': 'Invalid image: %s' % e}), 400

    label, conf = predict_emotion_from_image_pil(img)

    # Save to DB
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    img_bytes = buf.getvalue()
    db = get_db()
    db.execute('INSERT INTO submissions (name, timestamp, input_type, image, prediction) VALUES (?, ?, ?, ?, ?)',
               (name, datetime.utcnow().isoformat(), 'upload', img_bytes, f'{label}:{conf:.4f}'))
    db.commit()

    return jsonify({'success': True, 'label': label, 'confidence': conf})

@app.route('/predict-frame', methods=['POST'])
def predict_frame():
    # Accepts JSON {"image":"data:image/jpeg;base64,..." , "name":"..."}
    data = request.get_json(force=True)
    b64 = data.get('image')
    name = data.get('name', '')
    if not b64:
        return jsonify({'success': False, 'error': 'No image provided'}), 400
    # strip header
    if ',' in b64:
        b64 = b64.split(',', 1)[1]
    try:
        img_bytes = base64.b64decode(b64)
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    except Exception as e:
        return jsonify({'success': False, 'error': 'Invalid image data: %s' % e}), 400

    label, conf = predict_emotion_from_image_pil(img)

    # Save to DB
    db = get_db()
    db.execute('INSERT INTO submissions (name, timestamp, input_type, image, prediction) VALUES (?, ?, ?, ?, ?)',
               (name, datetime.utcnow().isoformat(), 'frame', img_bytes, f'{label}:{conf:.4f}'))
    db.commit()

    return jsonify({'success': True, 'label': label, 'confidence': conf})

@app.route('/submissions', methods=['GET'])
def list_submissions():
    db = get_db()
    cur = db.execute('SELECT id, name, timestamp, input_type, prediction FROM submissions ORDER BY id DESC LIMIT 100')
    rows = [dict(r) for r in cur.fetchall()]
    return jsonify({'submissions': rows})

if __name__ == '__main__':
    load_emotion_model()
    app.run(host='0.0.0.0', port=5000, debug=True)
