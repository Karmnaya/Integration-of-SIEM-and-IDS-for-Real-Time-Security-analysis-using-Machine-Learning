import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Loading model...")
model = joblib.load("ids_model.pkl")

print("Loading dataset...")
df = pd.read_csv("final_dataset.csv").dropna()

X = df.drop("Label", axis=1)
y = df["Label"]

print("Predicting...")
y_pred = model.predict(X)

print("\nAccuracy:", accuracy_score(y, y_pred))
print("\nClassification Report:\n", classification_report(y, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y, y_pred))
