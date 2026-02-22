# train_model.py
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

CSV_PATH = "datasetml.csv"
OUT_PATH = "model.pkl"

df = pd.read_csv(CSV_PATH)

# Clean column names (your dataset has trailing spaces in names)
df.columns = [c.strip() for c in df.columns]

# Target
y = df["Result"].astype(int)

# Features
X = df.drop(columns=["Result"])

# Drop index column if present
if "index" in X.columns:
    X = X.drop(columns=["index"])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=400,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample"
)
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
print(f"Test accuracy: {acc:.4f}")

payload = {
    "model": model,
    "columns": list(X.columns)  # exact training feature order
}

with open(OUT_PATH, "wb") as f:
    pickle.dump(payload, f)

print(f"Saved -> {OUT_PATH}")
