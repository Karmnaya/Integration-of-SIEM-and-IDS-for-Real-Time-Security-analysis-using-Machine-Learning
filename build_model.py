import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import numpy as np

print("Loading final_dataset.csv...")
df = pd.read_csv("final_dataset.csv")
print("Dataset loaded:", df.shape)

# ==========================
# Fix: Replace inf with NaN and drop NaNs
# ==========================
print("Cleaning infinities...")
df.replace([np.inf, -np.inf], np.nan, inplace=True)

print("Dropping NaN rows...")
df.dropna(inplace=True)
print("Clean shape:", df.shape)

# ==========================
# Fix: Downsample dataset to avoid OOM
# ==========================
print("Downsampling to 100,000 rows to avoid memory crash...")
df = df.sample(n=100000, random_state=42)
print("Using reduced dataset shape:", df.shape)

# ==========================
# Encode Labels
# ==========================
print("Encoding labels...")
label_enc = LabelEncoder()
df["Label"] = label_enc.fit_transform(df["Label"])

# ==========================
# Split Data
# ==========================
X = df.drop("Label", axis=1)
y = df["Label"]

print("Splitting...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================
# Train RandomForest
# ==========================
print("Training RandomForest model...")
model = RandomForestClassifier(n_estimators=80, max_depth=12, n_jobs=-1)
model.fit(X_train, y_train)

print("Saving model...")
joblib.dump(model, "ids_model.pkl")

print("Training complete ✔")
