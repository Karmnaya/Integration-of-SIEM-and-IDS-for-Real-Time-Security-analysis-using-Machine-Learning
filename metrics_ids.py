import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ---- Load dataset ----
df = pd.read_csv("final_dataset.csv")

# ---- Prepare features and labels ----
X = df.drop("Label", axis=1)
y = df["Label"]

# Clean and encode labels
y = y.astype(str).str.strip().str.upper()
y = y.map({"BENIGN": 0, "ATTACK": 1})

# Remove invalid rows
mask = y.notna()
X = X[mask]
y = y[mask].astype(int)

# ---- Train-test split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- Load trained model ----
with open("ids_model.pkl", "rb") as f:
    model = pickle.load(f)

print("Model type:", type(model))

# ---- Predict ----
y_pred = model.predict(X_test)

# ---- Metrics ----
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Macro Precision:", precision_score(y_test, y_pred, average="macro", zero_division=0))
print("Macro Recall:", recall_score(y_test, y_pred, average="macro", zero_division=0))
print("Macro F1:", f1_score(y_test, y_pred, average="macro", zero_division=0))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

