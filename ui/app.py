from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle, numpy as np, xgboost as xgb
import webbrowser, threading, os

# Always resolve relative to this file's location, then go up to project root
# Works whether you run: python app.py (from ui/) or python ui/app.py (from root)
FILE_DIR  = os.path.dirname(os.path.abspath(__file__))
BASE_DIR  = os.path.dirname(FILE_DIR) if os.path.basename(FILE_DIR) == "ui" else FILE_DIR
MODEL_DIR = os.path.join(BASE_DIR, "model")
UI_DIR    = os.path.join(BASE_DIR, "ui")

app = Flask(__name__, static_folder=UI_DIR)
CORS(app)

# ── Load model artifacts ──────────────────────────────────────────────────────
model = xgb.XGBClassifier()
model.load_model(os.path.join(MODEL_DIR, "medical_model.ubj"))

with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
    le = pickle.load(f)

with open(os.path.join(MODEL_DIR, "feature_cols.pkl"), "rb") as f:
    FEATURE_COLS = pickle.load(f)

# ── Serve the frontend ────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(UI_DIR, "index.html")

@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(UI_DIR, filename)

# ── Health check ──────────────────────────────────────────────────────────────
@app.route("/health")
def health():
    return jsonify({"status": "ok"})

# ── Prediction endpoint ───────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(silent=True) or {}
    symptoms = body.get("symptoms", [])

    patient = {col: 0 for col in FEATURE_COLS}
    for s in symptoms:
        key = s.strip().lower().replace(" ", "_")
        if key in patient:
            patient[key] = 1

    X = np.array([[patient[c] for c in FEATURE_COLS]], dtype=np.float32)

    probs = model.predict_proba(X)[0]
    top3_idx = np.argsort(probs)[-3:][::-1]

    results = [
        {
            "disease": le.inverse_transform([i])[0],
            "confidence": round(float(probs[i]) * 100, 1),
        }
        for i in top3_idx
    ]

    return jsonify(results)

# ── Auto-open browser ─────────────────────────────────────────────────────────
def open_browser():
    webbrowser.open("http://127.0.0.1:5000")

if __name__ == "__main__":
    threading.Timer(1.2, open_browser).start()
    print("\n  MedicalAI running → http://127.0.0.1:5000\n")
    app.run(host="127.0.0.1", port=5000, debug=False)