import json
import math
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import pickle

from pathlib import Path


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.weekday
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["season"] = df["season"].map({"winter": 1, "other": 0})

    for col in ["holiday", "promotion"]:
        if col not in df.columns:
            df[col] = 0

    df["prev_sales"] = df.groupby("medicine")["sales"].shift(1)
    df["prev_sales"] = df.groupby("medicine")["prev_sales"].transform(lambda x: x.bfill())
    df["sales_7d_avg"] = df.groupby("medicine")["sales"].transform(
        lambda x: x.shift(1).rolling(window=7, min_periods=1).mean()
    ).fillna(0)

    return df


def evaluate_predictions(y_true, y_pred):
    return {
        "train_rmse": math.sqrt(mean_squared_error(y_true[0], y_pred[0])),
        "train_mae": mean_absolute_error(y_true[0], y_pred[0]),
        "train_r2": r2_score(y_true[0], y_pred[0]),
        "test_rmse": math.sqrt(mean_squared_error(y_true[1], y_pred[1])),
        "test_mae": mean_absolute_error(y_true[1], y_pred[1]),
        "test_r2": r2_score(y_true[1], y_pred[1]),
    }


def train_prophet(df: pd.DataFrame):
    try:
        from prophet import Prophet
    except ImportError:
        return None, None

    dfp = df[["date", "sales", "holiday", "promotion"]].copy()
    dfp.columns = ["ds", "y", "holiday", "promotion"]
    dfp["ds"] = pd.to_datetime(dfp["ds"])
    dfp = dfp.sort_values("ds")

    split = int(len(dfp) * 0.8)
    train = dfp.iloc[:split]
    test = dfp.iloc[split:]

    model = Prophet()
    model.add_regressor("holiday")
    model.add_regressor("promotion")
    model.fit(train)

    future = model.make_future_dataframe(periods=len(test), freq="D")
    future = future.merge(
        pd.concat([train[["holiday", "promotion"]], test[["holiday", "promotion"]]], ignore_index=True),
        left_index=True,
        right_index=True,
        how="left",
    )

    forecast = model.predict(future)
    train_pred = forecast.iloc[: len(train)]["yhat"].values
    test_pred = forecast.iloc[-len(test):]["yhat"].values

    metrics = {
        "train_rmse": math.sqrt(mean_squared_error(train["y"], train_pred)),
        "train_mae": mean_absolute_error(train["y"], train_pred),
        "train_r2": r2_score(train["y"], train_pred),
        "test_rmse": math.sqrt(mean_squared_error(test["y"], test_pred)),
        "test_mae": mean_absolute_error(test["y"], test_pred),
        "test_r2": r2_score(test["y"], test_pred),
    }
    return model, metrics


def train_arima(df: pd.DataFrame):
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except ImportError:
        return None, None

    series = df.set_index("date")["sales"].astype(float)
    split = int(len(series) * 0.8)
    train = series.iloc[:split]
    test = series.iloc[split:]

    model = ARIMA(train, order=(1, 1, 1))
    fit = model.fit()

    train_pred = fit.predict(start=train.index[0], end=train.index[-1])
    test_pred = fit.forecast(steps=len(test))

    metrics = {
        "train_rmse": mean_squared_error(train, train_pred, squared=False),
        "train_mae": mean_absolute_error(train, train_pred),
        "train_r2": r2_score(train, train_pred),
        "test_rmse": mean_squared_error(test, test_pred, squared=False),
        "test_mae": mean_absolute_error(test, test_pred),
        "test_r2": r2_score(test, test_pred),
    }
    return fit, metrics


def train_lstm(df: pd.DataFrame, seq_length: int = 7):
    try:
        import numpy as np
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import Dense, LSTM
        from tensorflow.keras.models import Sequential
    except ImportError:
        return None, None

    series = df.sort_values("date")["sales"].astype(float).values
    sequences = []
    targets = []
    for i in range(seq_length, len(series)):
        sequences.append(series[i - seq_length : i])
        targets.append(series[i])

    if len(sequences) < 2:
        return None, None

    X = np.array(sequences).reshape(-1, seq_length, 1)
    y = np.array(targets)
    split = int(len(X) * 0.8)

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Sequential(
        [
            LSTM(32, input_shape=(seq_length, 1)),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=16,
        callbacks=[early_stop],
        verbose=0,
    )

    train_pred = model.predict(X_train).flatten()
    test_pred = model.predict(X_test).flatten()
    metrics = {
        "train_rmse": math.sqrt(mean_squared_error(y_train, train_pred)),
        "train_mae": mean_absolute_error(y_train, train_pred),
        "train_r2": r2_score(y_train, train_pred),
        "test_rmse": math.sqrt(mean_squared_error(y_test, test_pred)),
        "test_mae": mean_absolute_error(y_test, test_pred),
        "test_r2": r2_score(y_test, test_pred),
    }
    return model, metrics


# Load data
df = pd.read_csv("output/medicine_sales.csv")
df = build_features(df)

feature_columns = [
    "month",
    "season",
    "holiday",
    "promotion",
    "prev_sales",
    "weekday",
    "is_weekend",
    "sales_7d_avg",
]

x = df[feature_columns]
y = df["sales"]

# divide data (keep time order for train/test split)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, shuffle=False
)

models = {
    "linear_regression": LinearRegression(),
    "random_forest": RandomForestRegressor(
        n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
    ),
    "gradient_boosting": GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.1, max_depth=4, random_state=42
    ),
}

all_metrics = {}
best_model_name = None
best_model = None
best_score = float("-inf")

for name, candidate in models.items():
    candidate.fit(x_train, y_train)

    pred_train = candidate.predict(x_train)
    pred_test = candidate.predict(x_test)

    candidate_metrics = {
        "train_rmse": math.sqrt(mean_squared_error(y_train, pred_train)),
        "train_mae": mean_absolute_error(y_train, pred_train),
        "train_r2": r2_score(y_train, pred_train),
        "test_rmse": math.sqrt(mean_squared_error(y_test, pred_test)),
        "test_mae": mean_absolute_error(y_test, pred_test),
        "test_r2": r2_score(y_test, pred_test),
    }
    all_metrics[name] = candidate_metrics

    if candidate_metrics["test_r2"] > best_score:
        best_score = candidate_metrics["test_r2"]
        best_model_name = name
        best_model = candidate

file_path = Path("output")
file_path.mkdir(parents=True, exist_ok=True)

best_model_path = file_path / f"model_{best_model_name}.pkl"
with open(best_model_path, "wb") as f:
    pickle.dump(best_model, f)

metrics_path = file_path / "metrics.json"
with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump({"best_model": best_model_name, "models": all_metrics}, f, indent=2)

print(f"Best model: {best_model_name}")
print(f"Best model saved as {best_model_path}")
print(f"Metrics saved as {metrics_path}")
