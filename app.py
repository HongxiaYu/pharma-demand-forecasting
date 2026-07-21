import pandas as pd
from flask import Flask, jsonify, request

from src.model import load_model

app = Flask(__name__)
model = load_model()

FEATURE_COLUMNS = [
    "month",
    "season",
    "holiday",
    "promotion",
    "prev_sales",
    "weekday",
    "is_weekend",
    "sales_7d_avg",
]


def build_feature_frame(data):
    payload = data or {}
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")

    season = payload.get("season", 0)
    season_map = {"winter": 1.0, "spring": 0.8, "summer": 0.5, "autumn": 0.9, "other": 0.6}
    if isinstance(season, str):
        season = season_map.get(season.lower(), 0.0)
    else:
        season = float(season)

    month = float(payload.get("month", 1))
    holiday = int(payload.get("holiday", 0))
    promotion = int(payload.get("promotion", 0))
    prev_sales = float(payload.get("prev_sales", 0))
    weekday = int(payload.get("weekday", 0))
    is_weekend = int(payload.get("is_weekend", 1 if weekday >= 5 else 0))
    sales_7d_avg = float(payload.get("sales_7d_avg", 0))

    row = {
        "month": month,
        "season": season,
        "holiday": holiday,
        "promotion": promotion,
        "prev_sales": prev_sales,
        "weekday": weekday,
        "is_weekend": is_weekend,
        "sales_7d_avg": sales_7d_avg,
    }

    feature_frame = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    if hasattr(model, "feature_names_in_"):
        feature_frame = feature_frame.reindex(columns=list(model.feature_names_in_))

    return feature_frame


@app.route("/")
def home():
    return "Pharma Demand Forecast API is running"


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    try:
        feature_frame = build_feature_frame(data)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    prediction = model.predict(feature_frame)
    return jsonify({"predicted_sales": float(prediction[0])})


if __name__ == "__main__":
    app.run(debug=True)

