import pandas as pd
from sklearn.preprocessing import LabelEncoder
 
le = LabelEncoder()
 
df = pd.read_csv(r"D:\medicalAI\datasets\Final_Augmented_dataset_Diseases_and_Symptoms.csv")
 
df.columns = df.columns.str.strip().str.lower()
df = df.dropna().reset_index(drop=True)
 
df['diseases'] = df['diseases'].str.strip().str.title()
 
df_encoded = pd.get_dummies(df, columns=['diseases'], prefix='disease') * 1
df_main = pd.concat([df, df_encoded], axis=1)
 
df_main['outcome variable'] = le.fit_transform(df['diseases'])
 
df_main.to_csv(r"D:\medicalAI\datasets\medicaldatasetMAIN__1.csv", index=False)
 
print(f"Saved: {df_main.shape[0]} rows, {df_main.shape[1]} columns")
print(f"Unique diseases: {df['diseases'].nunique()}")