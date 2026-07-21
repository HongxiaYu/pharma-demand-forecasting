# Pharmaceutical Demand Forecasting System

## Overview
This project builds a small demand-forecasting pipeline for pharmaceutical sales data. It generates a realistic synthetic dataset, trains multiple regression models, evaluates them, and exposes predictions through a simple Flask API.

## What this project includes
- A realistic synthetic sales dataset generator with multiple medicines
- Demand features such as seasonality, holidays, promotions, and stockouts
- Data validation for required columns and missing values
- Model training with scikit-learn regression models
- A Flask API for making single-point sales predictions
- A simple dashboard for model metrics and predictions

## Project structure
- `src/generate_data.py` — creates and validates the synthetic sales dataset
- `src/train.py` — trains models and saves metrics
- `src/model.py` — loads the trained model
- `app.py` — Flask API for prediction requests
- `data/` and `output/` — generated datasets and model outputs

## Tech stack
- Python
- pandas
- NumPy
- scikit-learn
- Flask
- Matplotlib
- statsmodels / Prophet / TensorFlow (optional model support)

## Getting started

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate and validate data
```bash
python src/generate_data.py
```

### 3. Train models
```bash
python src/train.py
```

### 4. Run the API
```bash
python app.py
```

### 4. Dashboard URL
http://127.0.0.1:5000/dashboard

![alt text](image.png)


## Model comparison and reporting
After training, the project compares multiple models and saves the results to output files such as:
- `output/metrics.json` — summary of the best model and all evaluated models
- `output/metrics.csv` — tabular leaderboard of model metrics
- `output/report.html` — an HTML report with model comparison charts and summaries

The comparison includes common regression metrics such as:
- RMSE
- MAE
- R-squared (R2)

This makes it easy to see which approach performs best for the synthetic pharmaceutical demand data.

## API usage
Send a POST request to `/predict` with JSON such as:

```json
{
  "month": 3,
  "season": "winter",
  "holiday": 1,
  "promotion": 1,
  "prev_sales": 120,
  "weekday": 2,
  "is_weekend": 0,
  "sales_7d_avg": 115
}
```

Example response:

```json
{
  "predicted_sales": 142.3
}
```

## Notes
- The project uses synthetic data for demonstration and experimentation.
- The model input should include the same feature columns used during training.

## Future improvements
- Add real-world pharmaceutical sales data
- Compare and tune the existing ARIMA and Prophet model paths more deeply
- Improve dashboard for model metrics and predictions