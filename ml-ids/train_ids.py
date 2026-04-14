import pandas as pd
import glob
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# ================================
# LOAD DATA
# ================================
folder = "/home/karmanya/cicids2017/"
files = glob.glob(folder + "*.csv")

df_list = []

for f in files:
    print(f"\nReading: {f}")
    try:
        data = pd.read_csv(f, low_memory=False)
    except Exception as e:
        print("❌ Error reading file:", f, e)
        continue

    # Auto-detect label column
    label_col = None
    for col in data.columns:
        if col.strip().lower() == "label":
            label_col = col
            break

    if label_col is None:
        print("❌ No 'Label' detected, skipping file:", f)
        continue

    data.rename(columns={label_col: "Label"}, inplace=True)
    print("✔ Label column:", label_col)
    print(data["Label"].value_counts())

    df_list.append(data)

# ================================
# MERGE ALL FILES
# ================================
df = pd.concat(df_list, ignore_index=True)
print("\n===== FINAL DATASET =====")
print("Shape:", df.shape)
print(df["Label"].value_counts())

# ================================
# CLEAN DATA
# ================================
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

X = df.drop("Label", axis=1)
y = df["Label"]

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ================================
# SPLIT DATA
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================================
# TRAIN MODEL
# ================================
print("\nTraining Random Forest...")
model = RandomForestClassifier(n_estimators=120, random_state=42)
model.fit(X_train, y_train)

# ================================
# EVALUATE
# ================================
pred = model.predict(X_test)

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, pred, target_names=le.classes_))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, pred))

# ================================
# SAVE MODEL
# ================================
joblib.dump(model, "ids_model.pkl")
joblib.dump(le, "label_encoder.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\n🎉 MODEL SAVED SUCCESSFULLY!")
