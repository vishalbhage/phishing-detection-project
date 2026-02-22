# app.py
from flask import Flask, render_template, request, session
import pickle
import pandas as pd

from feature_extraction import (
    extract_features,
    normalize_url,
    is_ip_url,
    has_at_symbol,
    is_shortener,
)

app = Flask(__name__)
app.secret_key = "phishing_detector_secret_key_2026"

# ---------------- Load Model ----------------
with open("model.pkl", "rb") as f:
    saved = pickle.load(f)

model = saved["model"]
model_columns = saved["columns"]


# ---------------- Routes ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    error = None

    if "history" not in session:
        session["history"] = []

    if request.method == "POST":
        raw_url = request.form.get("url", "").strip()
        url = normalize_url(raw_url)

        if not url:
            error = "Please enter a valid URL."
            return render_template(
                "index.html",
                prediction=None,
                confidence=None,
                history=session.get("history", []),
                error=error
            )

        # ✅ Hard rules first (very strong phishing indicators)
        if is_ip_url(url) or has_at_symbol(url) or is_shortener(url):
            prediction = "Phishing Website"
            confidence = 99.0
        else:
            try:
                feats = extract_features(url, model_columns)
                X = pd.DataFrame([feats], columns=model_columns)

                y = int(model.predict(X)[0])

                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X)[0]
                    confidence = round(float(max(proba)) * 100, 2)

                prediction = "Legitimate Website" if y == 1 else "Phishing Website"

            except Exception as e:
                error = f"Error while processing URL: {e}"
                prediction = None
                confidence = None

        # History update
        if prediction:
            history = session["history"]
            history.insert(0, (raw_url, prediction))  # store what user typed
            session["history"] = history[:10]

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        history=session.get("history", []),
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)