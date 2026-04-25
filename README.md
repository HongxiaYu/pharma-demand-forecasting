# Pharamceutical Demand Forecasting System

## Overview
This project simulates how pharmaecutial companies forecast medicine demand to optimize inventory and reduce waste.

## Problem
Accurate demand predictions is crutiacl in pharmaceutical logistics to avoid shortages and expired products.

## Solution
A machine learning model is build using historical sales data and seasonal patterns.

## tech Stack
 - Python
 - pandas
 - scikit-learn
 - Flask
 - Docker

## Features
- Demand prediction model
- REST API for predictions
- Simulated dataset with seasonal trends

## How to run

### 1. Generate data
python data/generate_data.py

### 2. Train model
python src/train.py

### 3. Run API
python app.py

### 4. Test API
POST /predict
{
    "month": 1,
    "season": 1
}

## Future Improvements
- Real-world dataset integration
- Advanced time-serias model(ARIMA, LSTM)