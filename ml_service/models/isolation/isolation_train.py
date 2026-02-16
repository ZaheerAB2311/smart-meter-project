# train_isolation_forest.py
import pandas as pd
import pickle
from sklearn.ensemble import IsolationForest

df = pd.read_csv(r"C:\firbase_tutorial\smart_meter\new_models\models\isolation\normal_training_data.csv")
X = df[["voltage", "current", "power", "energy"]]

model = IsolationForest(
    n_estimators=300,
    contamination=0.03,
    random_state=42
)

model.fit(X)

with open("isolation_forest.pkl", "wb") as f:
    pickle.dump(model, f)

print("Isolation Forest trained")