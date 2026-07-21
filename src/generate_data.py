from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from datetime import datetime
from config import update_active_data_config

expected_columns = ["date", "medicine", "month", "season", "holiday", "promotion", "stockout", "sales"]

def build_dataset(start_date: str = "2022-01-01", end_date: str = "2024-12-31") -> pd.DataFrame:
    np.random.seed(42)

    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    holidays = {
        "2022-01-01",
        "2022-02-14",
        "2022-10-31",
        "2022-12-25",
        "2023-01-01",
        "2023-02-14",
        "2023-10-31",
        "2023-12-25",
        "2024-01-01",
        "2024-02-14",
        "2024-10-31",
        "2024-12-25",
    }

    medicine_profiles = [
        {"name": "cold_medicine", "base": 65, "seasonality": 1.25, "trend": 0.015, "promotion_sensitivity": 1.4, "stockout_rate": 0.05},
        {"name": "fever_relief", "base": 45, "seasonality": 1.0, "trend": 0.01, "promotion_sensitivity": 1.1, "stockout_rate": 0.03},
        {"name": "pain_relief", "base": 55, "seasonality": 0.9, "trend": 0.012, "promotion_sensitivity": 1.25, "stockout_rate": 0.06},
        {"name": "antibiotic", "base": 35, "seasonality": 1.1, "trend": 0.008, "promotion_sensitivity": 0.95, "stockout_rate": 0.02},
    ]

    rows: List[dict] = []
    for medicine in medicine_profiles:
        for d in dates:
            month = d.month
            season = "winter" if month in [12, 1, 2] else "summer" if month in [6, 7, 8] else "spring" if month in [3, 4, 5] else "autumn"
            holiday = 1 if d.strftime("%Y-%m-%d") in holidays or d.weekday() >= 5 else 0

            promotion = 1 if (month in [3, 6, 9, 12] and d.day <= 7) or np.random.rand() < 0.06 else 0
            stockout = 1 if (promotion and np.random.rand() < 0.3) or np.random.rand() < medicine["stockout_rate"] else 0

            base_demand = medicine["base"]
            if season == "winter":
                base_demand *= medicine["seasonality"]
            elif season == "summer":
                base_demand *= 0.9

            trend_component = medicine["trend"] * max(0, (d - pd.Timestamp(start_date)).days)
            holiday_component = 1.2 if holiday else 1.0
            promotion_component = 1.25 if promotion else 1.0
            stockout_component = 0.75 if stockout else 1.0

            demand = base_demand + trend_component
            demand *= holiday_component * promotion_component * stockout_component
            demand += np.random.normal(0, 4)
            sales = max(0, int(round(demand)))

            rows.append(
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "medicine": medicine["name"],
                    "month": month,
                    "season": season,
                    "holiday": holiday,
                    "promotion": promotion,
                    "stockout": stockout,
                    "sales": sales,
                }
            )

    df = pd.DataFrame(rows, columns=expected_columns)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned = cleaned.sort_values("date").reset_index(drop=True)
    cleaned["month"] = cleaned["month"].fillna(cleaned["date"].dt.month)
    cleaned["season"] = cleaned["season"].fillna("other")
    cleaned["holiday"] = cleaned["holiday"].fillna(0).astype(int)
    cleaned["promotion"] = cleaned["promotion"].fillna(0).astype(int)
    cleaned["stockout"] = cleaned["stockout"].fillna(0).astype(int)
    cleaned["sales"] = cleaned["sales"].fillna(0).astype(int)
    cleaned["medicine"] = cleaned["medicine"].fillna("unknown")
    return cleaned


def validate_dataset(df: pd.DataFrame) -> List[str]:
    issues: List[str] = []

    missing_columns = [column for column in expected_columns if column not in df.columns]
    if missing_columns:
        issues.append(f"Missing expected columns: {', '.join(missing_columns)}")

    if df.empty:
        issues.append("Dataset is empty")

    if "date" in df.columns and df["date"].isna().any():
        issues.append("Missing values found in date")
    if "medicine" in df.columns and df["medicine"].isna().any():
        issues.append("Missing values found in medicine")
    for column in ["month", "season", "holiday", "promotion", "stockout", "sales"]:
        if column in df.columns and df[column].isna().any():
            issues.append(f"Missing values found in {column}")

    if "holiday" in df.columns and not df["holiday"].isin([0, 1]).all():
        issues.append("holiday contains values other than 0 or 1")
    if "promotion" in df.columns and not df["promotion"].isin([0, 1]).all():
        issues.append("promotion contains values other than 0 or 1")
    if "stockout" in df.columns and not df["stockout"].isin([0, 1]).all():
        issues.append("stockout contains values other than 0 or 1")
    if "sales" in df.columns and (df["sales"] < 0).any():
        issues.append("sales contains negative values")

    return issues


def save_dataset(df: pd.DataFrame) -> Path:
    cleaned_df = clean_dataset(df)
    issues = validate_dataset(cleaned_df)
    if issues:
        print("Validation issues detected:")
        for issue in issues:
            print(f"- {issue}")
        if any(issue.startswith("Missing expected columns") for issue in issues):
            raise ValueError("Dataset validation failed")

    
    """Save data and update config"""
    timestamp = datetime.now()
    output_file = Path(f"data/{timestamp.strftime('%Y%m%d%H%M%S')}/medicine_sales.csv")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_file, index=False)

    update_active_data_config(active_data_path=str(output_file), version_info={
        "path": str(output_file.parent),
        "created": timestamp.strftime('%Y-%m-%d %H:%M:%S'),
        "description": "Generated mock data",
        "metrics": {
            "samples": len(df),
            "features": len(df.columns)
        }
    })

    print(f"Data generated and validated: {output_file}")
    return output_file


if __name__ == "__main__":
    dataset = build_dataset()
    save_dataset(dataset)
