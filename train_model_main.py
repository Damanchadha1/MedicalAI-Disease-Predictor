import pandas as pd
import numpy as np
import pickle
import re
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

print("Loading data...")
df = pd.read_csv(r"E:\medicalAI\datasets\Final_Augmented_dataset_Diseases_and_Symptoms.csv")
df.columns = df.columns.str.strip().str.lower()
df.columns = [re.sub(r"[^\w\s]", "", c).strip().replace(" ", "_") for c in df.columns]
df = df.loc[:, ~df.columns.str.endswith("_1")]
df = df.dropna().reset_index(drop=True)
df["diseases"] = df["diseases"].str.strip().str.title()

# Remove near-duplicate disease variants that share identical symptoms
# Keep only the most distinct, unambiguous diseases
REMOVE_PREFIXES = [
    "Anemia Due", "Anemia Of",           # keep just "Anemia"
    "Acute Bronchiolitis", "Acute Bronchospasm",  # keep Acute Bronchitis
    "Acute Fatty", "Acute Stress",
    "Adrenal Adenoma",                    # keep Adrenal Cancer
    "Alcohol Intoxication", "Alcohol Withdrawal",  # keep Alcohol Abuse
    "Allergy To Animals",                 # keep Allergy
    "Atrophic Skin",                      # keep Atrophic Vaginitis
    "Benign Kidney", "Benign Vaginal",
    "Bladder Disorder",                   # keep Bladder Cancer, Bladder Obstruction
    "Bone Disorder",                      # keep Bone Cancer
    "Central Atherosclerosis",
    "Conjunctivitis Due To Bacteria", "Conjunctivitis Due To Virus",  # keep Conjunctivitis
    "Drug Abuse (Barbiturates)", "Drug Abuse (Cocaine)",
    "Drug Abuse (Methamphetamine)", "Drug Abuse (Opioids)",  # keep Drug Abuse
    "Fracture Of The Ankle", "Fracture Of The Arm", "Fracture Of The Facial",
    "Fracture Of The Finger", "Fracture Of The Foot", "Fracture Of The Hand",
    "Fracture Of The Jaw", "Fracture Of The Neck", "Fracture Of The Patella",
    "Fracture Of The Pelvis", "Fracture Of The Rib", "Fracture Of The Shoulder",
    "Fracture Of The Skull", "Fracture Of The Vertebra",  # keep Fracture Of The Leg
    "Idiopathic Absence", "Idiopathic Excessive", "Idiopathic Infrequent",
    "Idiopathic Irregular", "Idiopathic Nonmenstrual",  # keep Idiopathic Painful
    "Injury To The Abdomen", "Injury To The Arm", "Injury To The Face",
    "Injury To The Finger", "Injury To The Hand", "Injury To The Hip",
    "Injury To The Knee", "Injury To The Leg", "Injury To The Shoulder",
    "Injury To The Spinal", "Injury To The Trunk",  # keep Injury To Internal Organ
    "Open Wound Of The Abdomen", "Open Wound Of The Arm", "Open Wound Of The Back",
    "Open Wound Of The Cheek", "Open Wound Of The Chest", "Open Wound Of The Ear",
    "Open Wound Of The Eye", "Open Wound Of The Face", "Open Wound Of The Finger",
    "Open Wound Of The Foot", "Open Wound Of The Hand", "Open Wound Of The Head",
    "Open Wound Of The Jaw", "Open Wound Of The Knee", "Open Wound Of The Lip",
    "Open Wound Of The Mouth", "Open Wound Of The Neck", "Open Wound Of The Nose",
    "Open Wound Of The Shoulder",  # keep Open Wound Due To Trauma
    "Poisoning Due To Anticonvulsants", "Poisoning Due To Antidepressants",
    "Poisoning Due To Antihypertensives", "Poisoning Due To Antimicrobial",
    "Poisoning Due To Antipsychotics", "Poisoning Due To Ethylene",
    "Poisoning Due To Gas", "Poisoning Due To Opioids",
    "Poisoning Due To Sedatives",  # keep Poisoning Due To Analgesics
    "Dislocation Of The Ankle", "Dislocation Of The Elbow", "Dislocation Of The Finger",
    "Dislocation Of The Foot", "Dislocation Of The Hip", "Dislocation Of The Knee",
    "Dislocation Of The Patella", "Dislocation Of The Vertebra",
    "Dislocation Of The Wrist",  # keep Dislocation Of The Shoulder
]

mask = ~df["diseases"].apply(lambda d: any(d.startswith(p) for p in REMOVE_PREFIXES))
df = df[mask].reset_index(drop=True)

counts = df["diseases"].value_counts()
df = df[df["diseases"].isin(counts[counts >= 2].index)].reset_index(drop=True)

print(f"Diseases after deduplication: {df['diseases'].nunique()}")

FEATURE_COLS = [c for c in df.columns if c != "diseases"]
X = df[FEATURE_COLS].values.astype(np.float32)
le = LabelEncoder()
y_enc = le.fit_transform(df["diseases"])
num_classes = len(le.classes_)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)
print(f"Train: {X_train.shape}  Test: {X_test.shape}  Classes: {num_classes}")

os.makedirs("checkpoints", exist_ok=True)

model = xgb.XGBClassifier(
    objective="multi:softprob",
    num_class=num_classes,
    n_estimators=5000,
    learning_rate=0.1,
    max_depth=8,
    min_child_weight=1,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    tree_method="hist",
    device="cuda",
    eval_metric="mlogloss",
    early_stopping_rounds=150,
    random_state=42,
    callbacks=[
        xgb.callback.TrainingCheckPoint(
            directory="checkpoints",
            name="medical_xgb",
            interval=500
        )
    ]
)

print("Training on GPU...")
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=50)

y_pred = model.predict(X_test)
y_pred_labels = le.inverse_transform(y_pred)
y_test_labels = le.inverse_transform(y_test)

total = len(y_test)
correct = int((y_pred == y_test).sum())
accuracy = (correct / total) * 100

print(f"\nAccuracy:            {accuracy:.2f}%")
print(f"Total Correct:       {correct}")
print(f"Total Incorrect:     {total - correct}")
print(f"Total Predictions:   {total}")
print(f"\nSample Predictions:")
for i in range(10):
    match = "v" if y_pred_labels[i] == y_test_labels[i] else "x"
    print(f"  {match}  Predicted: {y_pred_labels[i]:<45} Actual: {y_test_labels[i]}")

model.save_model("medical_model.ubj")
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)
with open("feature_cols.pkl", "wb") as f:
    pickle.dump(FEATURE_COLS, f)

print("\nSaved: medical_model.ubj, label_encoder.pkl, feature_cols.pkl")