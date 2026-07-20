import json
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

    df["prev_sales"] = df.groupby("medicine")["sales"].shift(1).fillna(method="bfill")
    df["sales_7d_avg"] = (
        df.groupby("medicine")["sales"]
        .apply(lambda x: x.shift(1).rolling(window=7, min_periods=1).mean())
        .fillna(0)
    )

    return df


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
        "train_rmse": mean_squared_error(y_train, pred_train, squared=False),
        "train_mae": mean_absolute_error(y_train, pred_train),
        "train_r2": r2_score(y_train, pred_train),
        "test_rmse": mean_squared_error(y_test, pred_test, squared=False),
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
