import json
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request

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


@app.route("/dashboard")
def dashboard():
    output_dir = Path("output")
    metrics_json = output_dir / "metrics.json"
    metrics_csv = output_dir / "metrics.csv"

    metrics_table = "<p>No metrics file found yet. Train the model first.</p>"
    chart_labels = []
    chart_values = []
    if metrics_csv.exists():
        table = pd.read_csv(metrics_csv)
        if "params" in table.columns:
            table = table.drop(columns=["params"])
        metrics_table = table.to_html(index=False)
        chart_labels = [str(value) for value in table.get("model", [])]
        chart_values = [float(value) for value in table.get("test_r2", [])]

    best_model = "n/a"
    if metrics_json.exists():
        with metrics_json.open("r", encoding="utf-8") as handle:
            metrics_data = json.load(handle)
        best_model = metrics_data.get("best_model", "n/a")

    return render_template(
        "dashboard.html",
        metrics_table=metrics_table,
        best_model=best_model,
        chart_labels=chart_labels,
        chart_values=chart_values,
    )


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

