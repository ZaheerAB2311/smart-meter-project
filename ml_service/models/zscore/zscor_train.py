# train_zscore.py
import pandas as pd
import pickle

df = pd.read_csv(r"C:\firbase_tutorial\smart_meter\new_models\models\zscore\normal_training_data.csv")

stats = {
    "mean": df.mean().to_dict(),
    "std": df.std().to_dict()
}

with open("zscore.pkl", "wb") as f:
    pickle.dump(stats, f)

print("Z-Score model trained")