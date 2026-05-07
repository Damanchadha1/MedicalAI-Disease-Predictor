import pandas as pd
import numpy as np
import pickle
import xgboost as xgb

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)
with open("feature_cols.pkl", "rb") as f:
    FEATURE_COLS = pickle.load(f)

model = xgb.XGBClassifier()
model.load_model("medical_model.ubj")

def predict_disease(symptoms: list[str], top_n: int = 3):
    patient = pd.DataFrame(0, index=[0], columns=FEATURE_COLS)
    not_found = []
    for symptom in symptoms:
        key = symptom.strip().lower().replace(" ", "_")
        if key in patient.columns:
            patient.at[0, key] = 1.0
        else:
            not_found.append(symptom)

    if not_found:
        print(f"Warning: symptoms not recognised: {not_found}")

    probs = model.predict_proba(patient.values.astype(np.float32))[0]
    top_indices = np.argsort(probs)[-top_n:][::-1]

    print(f"\nTop {top_n} predictions:")
    print("-" * 50)
    for idx in top_indices:
        print(f"  {le.inverse_transform([idx])[0]:<45} {probs[idx]*100:.2f}%")
    print("-" * 50)
    return le.inverse_transform([top_indices[0]])[0]

if __name__ == "__main__":
    symptoms = ["fever", "cough", "fatigue", "shortness_of_breath"]
    print(f"Input symptoms: {symptoms}")
    result = predict_disease(symptoms)
    print(f"\nFinal prediction: {result}")