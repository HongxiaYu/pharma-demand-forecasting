import pandas as pd
import numpy as np
from pathlib import Path

file_name = "output/medicine_sales.csv"

np.random.seed(42)

dates = pd.date_range(start="2022-01-01",end="2024-12-31")
data = []

holidays = {
    "2022-01-01", "2022-02-14", "2022-10-31", "2022-12-25",
    "2023-01-01", "2023-02-14", "2023-10-31", "2023-12-25",
    "2024-01-01", "2024-02-14", "2024-10-31", "2024-12-25",
}

for d in dates:
    season = "winter" if d.month in [12, 1, 2] else "other"
    base = 50
    if season == "winter":
        base += 30

    holiday = 1 if d.strftime("%Y-%m-%d") in holidays or d.weekday() >= 5 else 0
    promotion = 1 if (d.month in [3, 6, 9, 12] and d.day <= 7) or np.random.rand() < 0.05 else 0

    sales = base + holiday * 15 + promotion * 10 + np.random.randint(-10, 10)

    data.append([d, "cold_medicine", d.month, season, holiday, promotion, sales])

# include the new holiday and promotion columns in the dataset
df = pd.DataFrame(data, columns=["date", "medicine", "month", "season", "holiday", "promotion", "sales"])

file_path = Path(file_name)
file_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(file_path, index=False)

print(f"Data generated: {file_path}")