import pandas as pd
import joblib
import glob
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# ---- Load CICIDS2017 CSV files ----
files = glob.glob("/home/karmanya/cicids2017/*.csv")
df_list = [pd.read_csv(f) for f in files]
df = pd.concat(df_list, ignore_index=True)

# ---- Clean data ----
df = df.replace([float("inf"), -float("inf")], 0)
df = df.fillna(0)

# ---- Labels ----
df["Label"] = df["Label"].astype(str).str.upper()
df["Label"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

# ---- Features & labels ----
X = df.drop("Label", axis=1)
y = df["Label"]

# ---- Train-test split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- Train model ----
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# ---- Evaluate ----
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# ---- SAVE MODEL (CRITICAL) ----
joblib.dump(model, "ids_model.pkl")
print("✅ CICIDS-trained model saved as ids_model.pkl")
