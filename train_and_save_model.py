import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ---- Load dataset ----
df = pd.read_csv("final_dataset.csv")
df = df.fillna(0)
# ---- Split X and y ----
X = df.drop("Label", axis=1)
y = df["Label"]

# ---- Train-test split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- Train model ----
clf = RandomForestClassifier(n_estimators=150, random_state=42)
clf.fit(X_train, y_train)

# ---- Predict ----
y_pred = clf.predict(X_test)

# ---- Print Metrics ----
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average="weighted"))
print("Recall:", recall_score(y_test, y_pred, average="weighted"))
print("F1 Score:", f1_score(y_test, y_pred, average="weighted"))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ---- Save correct model ----
with open("ids_model.pkl", "wb") as f:
    pickle.dump(clf, f)

print("\nModel saved to ids_model.pkl successfully!")
