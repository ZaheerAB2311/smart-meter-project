# train_stacked.py
import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression

df = pd.read_csv(r"C:\firbase_tutorial\smart_meter\new_models\models\stacked_reg\normal_training_data.csv")

X = df[["voltage", "current", "power"]]
y = df["energy"]

model = LinearRegression()
model.fit(X, y)

with open("stacked_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Stacked regression trained")