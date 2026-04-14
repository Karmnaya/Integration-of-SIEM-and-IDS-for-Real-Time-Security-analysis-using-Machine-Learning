import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import joblib

print("Loading dataset...")
df = pd.read_csv("final_dataset.csv", low_memory=False)

print("Initial rows:", len(df))

# -----------------------------
# 1. REMOVE NaN & INF
# -----------------------------
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()
print("Rows after cleaning:", len(df))

# -----------------------------
# 2. FIX STRING COLUMNS
# -----------------------------
print("\nChecking column types...")
for col in df.columns:
    if df[col].dtype == "object":
        print(f"Encoding string column → {col}")
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

# -----------------------------
# 3. PREPARE X AND y
# -----------------------------
if "Label" not in df.columns:
    raise ValueError("ERROR: Column 'Label' not found. Run check_columns.py again.")

X = df.drop("Label", axis=1)
y = df["Label"]

# -----------------------------
# 4. TRAIN / TEST SPLIT
# -----------------------------
print("\nSplitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 5. MODEL TRAINING
# -----------------------------
print("\nTraining RandomForest...")
model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# -----------------------------
# 6. EVALUATE MODEL
# -----------------------------
print("\nEvaluating model...")
y_pred = model.predict(X_test)

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))

print("\n=== CONFUSION MATRIX ===")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# 7. SAVE MODEL
# -----------------------------
joblib.dump(model, "ids_model_clean.pkl")
print("\nSaved model as ids_model_clean.pkl ✔")
