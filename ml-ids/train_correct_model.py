import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

print("Loading dataset...")
df = pd.read_csv("final_dataset.csv")

print("Cleaning dataset...")
df = df.dropna()
print("Rows after removing NaN:", len(df))

# Use correct column name
label_col = "Label"

# Split X and y
X = df.drop(label_col, axis=1)
y = df[label_col]

# Train-test split
print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training model...")
model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

print("Evaluating...")
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(model, "ids_model.pkl")
print("\nModel saved as ids_model.pkl")
