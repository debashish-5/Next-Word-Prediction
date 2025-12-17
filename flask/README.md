# Next Word Predictor (Flask)

Simple Flask UI that sends typed text to a server endpoint `/predict` and displays the predicted next word.

Files added:
- `flask.py` — Flask app and `/predict` endpoint
- `templates/index.html` — modern responsive UI
- `static/style.css` — UI styles
- `static/script.js` — client code that calls `/predict` with debounce
- `requirements.txt` — Python packages

Setup & run (Windows / PowerShell):

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
python flask.py
```

Notes:
- Place your trained `model.pkl` and `tokenizer.pkl` beside `flask.py` to enable predictions.
- If `model.pkl` or `tokenizer.pkl` are missing, the UI will still run but return `(no prediction)`.
