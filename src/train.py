import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

from pathlib import Path

# Load data
df = pd.read_csv("output/medicine_sales.csv")

# Feature project
df["season"] = df["season"].map({"winter": 1, "other": 0})

x = df[["month", "season"]]
y = df[["sales"]]

# divide data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

# model
model = LinearRegression()
model.fit(x_train, y_train)

file_path = Path("output/model.pkl")
file_path.parent.mkdir(parents=True, exist_ok=True)

# save model
with open(file_path, "wb") as f:
    pickle.dump(model, f)
print(f"Model trained and saved as {file_path}")
