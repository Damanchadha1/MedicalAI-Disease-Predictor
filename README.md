# MedicalAI — Disease Predictor

A symptom-based disease prediction web app powered by an XGBoost classifier (83.8% accuracy). Select your symptoms, and the model returns the top 3 most likely conditions with confidence scores.

---

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run from the ui/ folder
cd ui
python app.py
```

The app opens automatically at **http://127.0.0.1:5000**

---

## Example

**POST** `/predict`
```json
{ "symptoms": ["fever", "cough", "fatigue"] }
```
```json
[
  { "disease": "Pneumonia",  "confidence": 61.3 },
  { "disease": "Bronchitis", "confidence": 18.7 },
  { "disease": "Influenza",  "confidence": 12.4 }
]
```

---

> For informational purposes only — not a substitute for professional medical advice.