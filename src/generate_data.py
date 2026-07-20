import pandas as pd
import numpy as np
from pathlib import Path

file_name = "output/medicine_sales.csv"

np.random.seed(42)

dates = pd.date_range(start="2022-01-01",end="2024-12-31")
data = []

for d in dates:
    season = "winter" if d.month in [12,1,2] else "other"
    base = 50
    if season == "winter":
        base =+ 30

    sales = base + np.random.randint(-10, 10)

    data.append([d, "cold_medicine", d.month, season, sales])

df = pd.DataFrame(data, columns=["date", "medicine", "month", "season", "sales"])

file_path = Path(file_name)
file_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(file_path, index=False)

print(f"Data generated: {file_path}")