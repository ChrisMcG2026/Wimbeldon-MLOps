import joblib
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

# Load the model saved by WimbeldonMLOps.py once, when the app starts
model = joblib.load("model.pkl")
FEATURES = list(model.feature_names_in_)   # the columns the model was trained on


def to_value(text):
    """Numbers become floats; words such as R or R32 stay as text."""
    try:
        return float(text)
    except ValueError:
        return text


@app.route("/")
def home():
    return f"Wimbledon aces predictor Version 2. Call /predict with: {', '.join(FEATURES)}"



@app.route("/predict")
def predict():
    missing = [f for f in FEATURES if f not in request.args]
    if missing:
        return jsonify(error=f"missing inputs: {missing}"), 400
    row = {f: to_value(request.args[f]) for f in FEATURES}
    aces = model.predict(pd.DataFrame([row]))[0]
    return jsonify(predicted_aces=round(float(aces), 1))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
