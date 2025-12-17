from flask import Flask, render_template, request, jsonify
import os
import joblib
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Try load model and tokenizer if present, otherwise fallback to None
ROOT_DIR = os.path.dirname(__file__)

def _find_file_in_project(name):
    # search common locations: root, templates, static
    candidates = [
        os.path.join(ROOT_DIR, name),
        os.path.join(ROOT_DIR, 'templates', name),
        os.path.join(ROOT_DIR, 'static', name),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    # fallback to root path
    return os.path.join(ROOT_DIR, name)

MODEL_PATH = _find_file_in_project('model.pkl')
TOKENIZER_PATH = _find_file_in_project('tokenizer.pkl')

model = None
tokenizer = None

# Load model.pkl (flexible) — can be a model object, or a dict containing model and tokenizer
if os.path.exists(MODEL_PATH):
    try:
        pkg = joblib.load(MODEL_PATH)
        # If pkg is a dict with model/tokenizer
        if isinstance(pkg, dict):
            model = pkg.get('model') or pkg.get('estimator') or pkg.get('model_0') or None
            tokenizer = pkg.get('tokenizer') or pkg.get('tokeniser') or tokenizer
            if model is None:
                # maybe the dict itself is a scikit-learn pipeline
                model = pkg
        else:
            # object with predict
            model = pkg
    except Exception:
        model = None

# If not found via joblib, try loading a keras HDF5 model file
if model is None and os.path.exists(os.path.join(os.path.dirname(__file__), 'model.h5')):
    try:
        model = load_model(os.path.join(os.path.dirname(__file__), 'model.h5'))
    except Exception:
        model = None

# Try load tokenizer separately if present
if tokenizer is None and os.path.exists(TOKENIZER_PATH):
    try:
        tokenizer = joblib.load(TOKENIZER_PATH)
    except Exception:
        tokenizer = None


def predict_next_word(input_text):
    if not model:
        return "(no prediction — model not loaded)"
    if not tokenizer:
        return "(no prediction — tokenizer missing; upload via UI)"
    if not input_text:
        return "(no prediction)"

    # Convert text → tokens
    try:
        token_text = tokenizer.texts_to_sequences([input_text])[0]
    except Exception as e:
        app.logger.exception('tokenizer.texts_to_sequences failed')
        return "(no prediction — tokenizer error)"

    # Pad the sequence (assume maxlen 24 to match training)
    sequence_text = pad_sequences([token_text], maxlen=24, padding='pre')

    # Predict
    try:
        prediction = model.predict(sequence_text, verbose=0)
    except Exception:
        app.logger.exception('model.predict failed')
        return "(no prediction — model error)"

    # Normalize prediction to numpy array
    arr = np.asarray(prediction)
    try:
        if arr.ndim == 2:
            # shape (1, vocab) or (batch, vocab)
            pos = int(np.argmax(arr, axis=1)[0])
        elif arr.ndim == 1:
            pos = int(np.argmax(arr))
        else:
            # unexpected shape
            app.logger.error('unexpected prediction shape: %s', arr.shape)
            return "(no prediction — unexpected model output)"
    except Exception:
        app.logger.exception('argmax failed')
        return "(no prediction)"

    # Build index->word mapping once
    try:
        index_word = getattr(tokenizer, 'index_word', None)
        if not index_word:
            # invert word_index
            index_word = {v: k for k, v in tokenizer.word_index.items()}
        return index_word.get(pos, '(no prediction)')
    except Exception:
        app.logger.exception('mapping index->word failed')
        return "(no prediction)"


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json() or {}
    text = data.get('text', '')
    pred = predict_next_word(text)
    return jsonify({'prediction': pred})


@app.route('/upload-tokenizer', methods=['POST'])
def upload_tokenizer():
    # Accepts multipart file upload with field name 'tokenizer'
    if 'tokenizer' not in request.files:
        return jsonify({'ok': False, 'error': 'no file part "tokenizer"'}), 400
    f = request.files['tokenizer']
    if f.filename == '':
        return jsonify({'ok': False, 'error': 'no selected file'}), 400
    save_path = TOKENIZER_PATH
    try:
        f.save(save_path)
        global tokenizer
        tokenizer = joblib.load(save_path)
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)
