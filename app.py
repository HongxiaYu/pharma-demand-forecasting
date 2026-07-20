from flask import Flask, request, jsonify
from src.model import load_model

app = Flask(__name__)
model = load_model()

@app.route("/")
def home():
    return "Pharma Demand Forecast API is running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    month = data.get("month")
    season = data.get("season") # 0 or 1

    prediction = model.predict([[month, season]])

    return jsonify({
        "predicted_sales": float(prediction[0][0])
    })

if __name__ == "__main__":
    app.run(debug=True)

