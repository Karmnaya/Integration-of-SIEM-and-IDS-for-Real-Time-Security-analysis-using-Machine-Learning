import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

print("Loading dataset...")
df = pd.read_csv("final_dataset.csv")

print("Original rows:", len(df))

# Remove NaN
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()

print("Rows after removing NaN & Inf:", len(df))

# Remove extremely large values
df = df.clip(lower=-1e10, upper=1e10)

# Extract features/labels
X = df.drop("Label", axis=1)
y = df["Label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the model
print("Training RandomForest...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Saving Model...")
joblib.dump(model, "ids_model.pkl")

print("Model trained & saved successfully!")
