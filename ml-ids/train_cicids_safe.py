import pandas as pd
import joblib
import glob
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# ---- Load CICIDS files with sampling ----
files = glob.glob("/home/karmanya/cicids2017/*.csv")

df_list = []
for f in files:
    print(f"Loading {f}")
    chunk = pd.read_csv(f, nrows=200000)
    df_list.append(chunk)

df = pd.concat(df_list, ignore_index=True)

# ---- Normalize column names (CRITICAL) ----
df.columns = df.columns.str.strip()

# ---- Clean data ----
df = df.replace([float("inf"), -float("inf")], 0)
df = df.fillna(0)

# ---- Encode labels ----
df["Label"] = df["Label"].astype(str).str.upper()
df["Label"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

# ---- Features & labels ----
X = df.drop("Label", axis=1)
y = df["Label"]

# ---- Train-test split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- Train model (safe RF) ----
model = RandomForestClassifier(
    n_estimators=50,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ---- Evaluate ----
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# ---- Save model ----
joblib.dump(model, "ids_model.pkl")
print("✅ CICIDS model trained and saved successfully")
