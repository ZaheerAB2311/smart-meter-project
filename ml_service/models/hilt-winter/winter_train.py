import pandas as pd
import joblib
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# ---------------- LOAD DATA ----------------
df = pd.read_csv(r"C:\firbase_tutorial\smart_meter\new_models\models\hilt-winter\holt_energy_dataset.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp")

# Use only the energy column as a time series
energy_series = df["energy"]

# ---------------- TRAIN MODEL ----------------
# Holt-Winters additive model (trend only, no seasonality for simplicity)
model = ExponentialSmoothing(
    energy_series,
    trend="add",
    seasonal=None,
    initialization_method="estimated"  # Automatically estimate initial level/trend
)

holt_model = model.fit(optimized=True)

# ---------------- SAVE MODEL ----------------
joblib.dump(holt_model, "holt_winters_energy_model.pkl")
print("Holt-Winters model trained & saved successfully!")

# ---------------- FORECAST NEXT 7 DAYS ----------------
# For 30-min intervals, 7 days = 7*24*2 = 336 steps
forecast_steps = 336
forecast = holt_model.forecast(forecast_steps)

# Save forecast for debugging
forecast.to_csv("forecast_next_7days.csv", index=False)
print("7-day forecast saved")
