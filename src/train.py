import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# Load data
df = pd.read_csv("data/medicine_sales.csv")

# Feature project
df["season"] = df["season"].map({"winter": 1, "other": 0})

x = df[["month", "season"]]
y = df[["sales"]]

# divide data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

# model
model = LinearRegression()
model.fit(x_train, y_train)

# save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved as model.pkl")    
