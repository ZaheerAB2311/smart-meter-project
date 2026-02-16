from flask import Flask, request, jsonify
from pymongo import MongoClient
import datetime
import joblib
import pandas as pd
import os
import calendar
from bson import ObjectId


app = Flask(__name__)

# =====================================================
# CONSTANTS
# =====================================================
CO2_PER_KWH = 0.82
RATE_PER_KWH = 8

# =====================================================
# MONGO CONFIG
# =====================================================
MONGO_URI = "mongodb+srv://smartuser:Zaheerameera%4018@cluster0.qfhxskz.mongodb.net/smart_meter"

client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=30000)

db_smart_meter = client.smart_meter
db_smart_energy = client.smart_energy

readings = db_smart_meter.meter_readings
alerts_db = db_smart_meter.alerts
adminmeters = db_smart_energy.adminmeters

# =====================================================
# ML MODELS
# =====================================================
MODEL_PATH = r"C:\firbase_tutorial\final_prject\ml_service\pkl"

iso_model = joblib.load(os.path.join(MODEL_PATH, "isolation_forest.pkl"))
zscore_model = joblib.load(os.path.join(MODEL_PATH, "zscore.pkl"))
stacked_model = joblib.load(os.path.join(MODEL_PATH, "stacked_model.pkl"))
holt_model = joblib.load(os.path.join(MODEL_PATH, "holt_winters_energy_model.pkl"))

print("--- ML Models Loaded ----")

# =====================================================
# HELPERS
# =====================================================
def voltage_limits(device):
    return (7, 15) if device == "BATTERY" else (180, 260)

def get_meter_by_phone(phone):
    return adminmeters.find_one({
        "phone": phone,
        "status": "Active"
    })


# =====================================================
# ML DETECTION
# =====================================================
def detect_abnormal(voltage, current, power, energy, device):
    vmin, vmax = voltage_limits(device)

    result = {
        "isolation_forest": "NORMAL",
        "zscore": "NORMAL",
        "stacked_regression": "NORMAL",
        "holt_winters": "NORMAL",
        "final_status": "NORMAL"
    }

    votes = 0

    if voltage < vmin or voltage > vmax:
        result["final_status"] = "ABNORMAL"
        return result

    try:
        X_if = pd.DataFrame([{
            "voltage": voltage,
            "current": current,
            "power": power,
            "energy": energy
        }])
        if iso_model.predict(X_if)[0] == -1:
            votes += 1
            result["isolation_forest"] = "ABNORMAL"
    except:
        pass

    try:
        mean_e = zscore_model["mean"]["energy"]
        std_e = zscore_model["std"]["energy"]
        if abs((energy - mean_e) / std_e) > zscore_model["threshold"]:
            votes += 1
            result["zscore"] = "ABNORMAL"
    except:
        pass

    try:
        pred = stacked_model.predict([[voltage, current, power]])[0]
        if abs(pred - energy) > 0.02:
            votes += 1
            result["stacked_regression"] = "ABNORMAL"
    except:
        pass

    try:
        forecast = holt_model.forecast(1)[0]
        if abs(forecast - energy) > 0.03:
            votes += 1
            result["holt_winters"] = "ABNORMAL"
    except:
        pass

    if votes >= 2:
        result["final_status"] = "ABNORMAL"

    return result

# =====================================================
# METER UPLOAD
# =====================================================
@app.route("/meter/upload", methods=["POST"])
def upload():
    data = request.get_json(force=True)

    phone = data.get("phone")
    meter = get_meter_by_phone(phone)
    if not meter:
        return jsonify({"error": "Phone not registered"}), 401

    meterId = meter["meterId"]
    data["meterId"] = meterId
    data["place"] = meter.get("address", "")

    data["time"] = datetime.datetime.fromisoformat(data["time"]) if "time" in data else datetime.datetime.now()
    

    ml = detect_abnormal(
        data["voltage"],
        data["current"],
        data["power"],
        data["energy"],
        data.get("device_type", "GRID")
    )

    data["ml"] = ml
    data["status"] = ml["final_status"]

    if data["voltage"] > 260:
        alert_type = "HIGH_VOLTAGE"
    elif data["voltage"] < 180:
        alert_type = "LOW_VOLTAGE"
    else:
        alert_type = "NORMAL"

    data["alert_type"] = alert_type
    readings.insert_one(data)

    if alert_type != "NORMAL":
        alerts_db.insert_one({
            "meterId": meterId,
            "alert_type": alert_type,
            "voltage": data["voltage"],
            "ml": ml,
            "time": data["time"],
            "active": True
        })

    return jsonify({"stored": True})

# =====================================================
# LATEST DATA
# =====================================================
@app.route("/meter/latest")
def latest():
    phone = request.args.get("phone")
    meter = get_meter_by_phone(phone)
    if not meter:
        return jsonify({"error": "Unauthorized"}), 403

    doc = readings.find_one(
        {"meterId": meter["meterId"]},
        sort=[("time", -1)],
        projection={"_id": 0}
    )
    return jsonify(doc or {})

# =====================================================
# TODAY USAGE
# =====================================================
@app.route("/meter/today")
def meter_today():
    phone = request.args.get("phone")
    meter = get_meter_by_phone(phone)
    if not meter:
        return jsonify([])

    meterId = meter["meterId"]
    now = datetime.datetime.now()
    start_today = datetime.datetime(now.year, now.month, now.day)

    docs = list(readings.find(
        {"meterId": meterId, "time": {"$gte": start_today}},
        {"energy": 1, "time": 1}
    ).sort("time", 1))

   

    slots = {0: [], 1: [], 2: [], 3: [], 4: []}

    for d in docs:
        slot = min(d["time"].hour // 5, 4)
        slots[slot].append(d)

    result = []
    for i in range(5):
        values = slots[i]
        if len(values) >= 2:
            energy = max(0, values[-1]["energy"] - values[0]["energy"])
        elif len(values) == 1:
            energy = values[0]["energy"]  # single reading handled
        else:
            energy = 0
        result.append({"hour": i * 5, "energy": round(energy, 3)})

    return jsonify(result)

# =====================================================
# LAST 7 DAYS
# =====================================================
@app.route("/meter/last7days")
def meter_last7days():
    phone = request.args.get("phone")
    meter = get_meter_by_phone(phone)

    if not meter:
        return jsonify([])

    meterId = meter["meterId"]

    now = datetime.datetime.now()
    today_start = datetime.datetime(now.year, now.month, now.day)

    result = []

    for i in range(6, -1, -1):
        start_day = today_start - datetime.timedelta(days=i)
        end_day = start_day + datetime.timedelta(days=1)

        docs = list(readings.find(
            {
                "meterId": meterId,
                "time": {"$gte": start_day, "$lt": end_day}
            }
        ).sort("time", 1))

        print(f"DEBUG {start_day.date()} -> docs found:", len(docs))

        if len(docs) >= 2:
            first_energy = docs[0].get("energy", 0)
            last_energy = docs[-1].get("energy", 0)

            # If energy resets, prevent negative
            energy = last_energy - first_energy
            if energy < 0:
                energy = last_energy
        else:
            energy = 0

        result.append({
            "date": start_day.date().isoformat(),
            "energy": round(energy, 3)
        })

    return jsonify(result)



# =====================================================
# LAST MONTH (5 Day Slots)
# =====================================================
import calendar

@app.route("/meter/lastmonth")
def meter_lastmonth():
    phone = request.args.get("phone")
    meter = get_meter_by_phone(phone)
    if not meter:
        return jsonify([])

    meterId = meter["meterId"]
    now = datetime.datetime.now()

    year = now.year
    month = now.month

    # Get correct number of days in this month
    days_in_month = calendar.monthrange(year, month)[1]

    result = []

    for start_day in range(1, days_in_month + 1, 5):

        start_date = datetime.datetime(year, month, start_day)

        # Calculate end date safely
        end_day = start_day + 5

        if end_day > days_in_month:
            # Move to first day of next month safely
            if month == 12:
                end_date = datetime.datetime(year + 1, 1, 1)
            else:
                end_date = datetime.datetime(year, month + 1, 1)
        else:
            end_date = datetime.datetime(year, month, end_day)

        docs = list(readings.find(
            {
                "meterId": meterId,
                "time": {"$gte": start_date, "$lt": end_date}
            },
            {"energy": 1, "time": 1}
        ).sort("time", 1))

        energy = max(0, docs[-1]["energy"] - docs[0]["energy"]) if len(docs) >= 2 else 0

        result.append({
            "day": start_day,
            "energy": round(energy, 3)
        })

    return jsonify(result)


# =====================================================
# LAST 6 MONTHS
# =====================================================
@app.route("/meter/last6months")
def meter_last6months():
    phone = request.args.get("phone")
    meter = get_meter_by_phone(phone)
    if not meter:
        return jsonify([])

    meterId = meter["meterId"]
    now = datetime.datetime.now()

    result = []

    for i in range(6):
        month_date = datetime.datetime(now.year, now.month, 1) - datetime.timedelta(days=30 * i)

        year = month_date.year
        month = month_date.month

        start_month = datetime.datetime(year, month, 1)
        end_month = datetime.datetime(year + (month // 12), ((month % 12) + 1), 1)

        docs = list(readings.find(
            {"meterId": meterId, "time": {"$gte": start_month, "$lt": end_month}},
            {"energy": 1, "time": 1}
        ).sort("time", 1))

        energy = max(0, docs[-1]["energy"] - docs[0]["energy"]) if len(docs) >= 2 else 0

        result.append({
            "year": year,
            "month": month,
            "energy": round(energy, 3),
            "amount": round(energy * RATE_PER_KWH)
        })

    return jsonify(result)

# =====================================================
# ALERTS
# =====================================================
@app.route("/alerts")
def get_alerts():
    phone = request.args.get("phone")
    meter = get_meter_by_phone(phone)
    if not meter:
        return jsonify({"error": "Unauthorized"}), 403

    docs = alerts_db.find(
        {"meterId": meter["meterId"], "active": True},
        sort=[("time", -1)]
    )

    critical, warning = [], []

    for d in docs:
        alert = {
            "_id": str(d["_id"]),
            "alert_type": d["alert_type"],
            "voltage": d["voltage"],
            "ml": d["ml"],
            "time": d["time"].isoformat()
        }

        if d["alert_type"] in ["HIGH_VOLTAGE", "LOW_VOLTAGE"]:
            critical.append(alert)
        else:
            warning.append(alert)

    return jsonify({"critical": critical, "warning": warning})


@app.route("/alerts/delete", methods=["POST"])
def delete_alert():
    data = request.get_json(force=True)
    alert_id = data.get("_id")
    if not alert_id:
        return jsonify({"status": False, "msg": "Alert ID required"}), 400

    result = alerts_db.delete_one({"_id": ObjectId(alert_id)})
    if result.deleted_count:
        return jsonify({"status": True, "msg": "Alert deleted"})
    return jsonify({"status": False, "msg": "Alert not found"}), 404


# =====================================================
# ANALYTICS
# =====================================================
# =====================================================
# ANALYTICS
# =====================================================
import pandas as pd
import datetime
from flask import jsonify, request

@app.route("/analytics")
def analytics():
    phone = request.args.get("phone")

    # Fetch meter info for this user
    meter = get_meter_by_phone(phone)
    if not meter:
        return jsonify({
            "yesterday_change": 0,
            "last_week_change": 0,
            "expected_increase": 0,
            "amount": 0,
            "estimated_bill_week": 0,
            "carbon_score": 0
        }), 200

    meterId = meter["meterId"]

    # Define date ranges
    now = datetime.datetime.now()
    today_start = datetime.datetime(now.year, now.month, now.day)
    yesterday_start = today_start - datetime.timedelta(days=1)
    last_week_start = today_start - datetime.timedelta(days=7)

    # Fetch last 7 days of readings
    readings_list = list(readings.find(
        {"meterId": meterId, "time": {"$gte": last_week_start}},
        {"_id": 0, "energy": 1, "time": 1}
    ))

    # If no readings found, return defaults
    if not readings_list:
        return jsonify({
            "yesterday_change": 0,
            "last_week_change": 0,
            "expected_increase": 0,
            "amount": 0,
            "estimated_bill_week": 0,
            "carbon_score": 0
        }), 200

    # Convert to DataFrame
    df = pd.DataFrame(readings_list)
    df['time'] = pd.to_datetime(df['time'], errors='coerce')
    df = df.dropna(subset=['time'])

    # ================= TODAY & YESTERDAY ENERGY =================
    df_today = df[df['time'] >= today_start]
    df_yesterday = df[(df['time'] >= yesterday_start) & (df['time'] < today_start)]

    # Calculate today's energy
    if len(df_today) >= 2:
        today_energy = df_today['energy'].max() - df_today['energy'].min()
    elif len(df_today) == 1:
        today_energy = df_today['energy'].iloc[0]
    else:
        today_energy = 0.0  # fallback

    # Calculate yesterday's energy
    if len(df_yesterday) >= 2:
        yesterday_energy = df_yesterday['energy'].max() - df_yesterday['energy'].min()
    elif len(df_yesterday) == 1:
        yesterday_energy = df_yesterday['energy'].iloc[0]
    else:
        yesterday_energy = 0.0

    # ================= PERCENT CHANGE =================
    yesterday_change = round(((today_energy - yesterday_energy) / yesterday_energy) * 100, 2) if yesterday_energy else 0
    yesterday_change = max(min(yesterday_change, 100), -100)

    # Last 6 days average
    last6days = []
    for i in range(1, 7):
        day_start = today_start - datetime.timedelta(days=i)
        day_end = day_start + datetime.timedelta(days=1)
        day_df = df[(df['time'] >= day_start) & (df['time'] < day_end)]
        if len(day_df) >= 2:
            last6days.append(day_df['energy'].max() - day_df['energy'].min())
        elif len(day_df) == 1:
            last6days.append(day_df['energy'].iloc[0])
        else:
            last6days.append(0.0)

    last6_avg = sum(last6days) / 6 if len(last6days) else 0
    last_week_change = round(((today_energy - last6_avg) / last6_avg) * 100, 2) if last6_avg else 0
    last_week_change = max(min(last_week_change, 100), -100)

    # ================= NEXT 7 DAYS FORECAST =================
    try:
        # Avoid zero division
        base_energy = today_energy if today_energy > 0 else 0.1

        # Forecast steps (7 days, assuming 30-min intervals)
        forecast_steps = 7 * 24 * 2
        forecast_next7 = holt_model.forecast(forecast_steps)  # your ML model
        forecast_mean = forecast_next7.mean()

        # Calculate expected increase in %
        expected_increase = round(((forecast_mean - base_energy) / base_energy) * 100, 2)
        expected_increase = max(min(expected_increase, 100), -100)
    except Exception as e:
        print("Forecast error:", e)
        expected_increase = 0.0

    # ================= BILL & CARBON SCORE =================
    RATE_PER_KWH = 8.0  # ₹ per kWh
    amount = int(today_energy * RATE_PER_KWH)
    estimated_bill_week = int(amount * 7)
    carbon_score = min(int(df_today['energy'].mean() * 10), 100)

    # ================= RETURN JSON =================
    return jsonify({
        "yesterday_change": yesterday_change,
        "last_week_change": last_week_change,
        "expected_increase": expected_increase,
        "amount": amount,
        "estimated_bill_week": estimated_bill_week,
        "carbon_score": carbon_score
    })



# =====================================================
# DASHBOARD
# =====================================================
@app.route("/dashboard")
def dashboard():
    phone = request.args.get("phone")
    meter = get_meter_by_phone(phone)
    if not meter:
        return jsonify({"error": "Unauthorized"}), 403

    latest_doc = readings.find_one(
        {"meterId": meter["meterId"]},
        sort=[("time", -1)],
        projection={"_id": 0}
    )

    if not latest_doc:
        return jsonify({"ready": False})

    alert_count = alerts_db.count_documents({
        "meterId": meter["meterId"],
        "active": True
    })

    energy = latest_doc.get("energy", 0)
    bill_today = round(energy * RATE_PER_KWH)
    bill_week = round(energy * 7 * RATE_PER_KWH)

    return jsonify({
        "ready": True,
        "meterId": meter["meterId"],
        "status": latest_doc.get("status", "NORMAL"),
        "voltage": latest_doc.get("voltage"),
        "current": latest_doc.get("current"),
        "power": latest_doc.get("power"),
        "energy": energy,
        "alerts": alert_count,
        "bill_estimate": f"₹{bill_today} – ₹{bill_week}",
        "time": latest_doc.get("time").isoformat()
    })


# =====================================
# DASHBOARD CO2
# =====================================
@app.route("/dashboard/co2")
def dashboard_co2():
    phone = request.args.get("phone")
    meter = get_meter_by_phone(phone)
    if not meter:
        return jsonify({"today_co2": 0, "month_co2": 0})

    meterId = meter["meterId"]
    now = datetime.datetime.now()
    start_today = datetime.datetime(now.year, now.month, now.day)
    start_month = datetime.datetime(now.year, now.month, 1)

    today_docs = list(readings.find({"meterId": meterId, "time": {"$gte": start_today}}, {"energy": 1}))
    month_docs = list(readings.find({"meterId": meterId, "time": {"$gte": start_month}}, {"energy": 1}))

    today_energy = max(0, today_docs[-1]["energy"] - today_docs[0]["energy"]) if len(today_docs) >= 2 else 0
    month_energy = max(0, month_docs[-1]["energy"] - month_docs[0]["energy"]) if len(month_docs) >= 2 else 0

    return jsonify({
        "today_co2": round(today_energy * CO2_PER_KWH, 2),
        "month_co2": round(month_energy * CO2_PER_KWH, 2)
    })


# =====================================================
# HEALTH
# =====================================================
@app.route("/health")
def health():
    return jsonify({"status": "OK"})

@app.route("/auth/login", methods=["POST"])
def login():
    data = request.get_json(force=True)
    phone = data.get("phone")

    meter = get_meter_by_phone(phone)
    if not meter:
        return jsonify({"status": False, "msg": "Phone not registered"}), 401

    # Automatically fetch meterId and address
    return jsonify({
        "status": True,
        "phone": phone,
        "meterId": meter["meterId"],
        "place": meter.get("address", ""),  # fallback to empty string
        "userName": meter.get("userName", "Smart User")
    })

#=============
@app.route("/user/<phone>")
def get_user(phone):
    meter = get_meter_by_phone(phone)
    if not meter:
        return jsonify({}), 403
    return jsonify({
        "userName": meter.get("userName", "Smart User"),
        "phone": phone,
        "meterId": meter["meterId"],
        "location": meter.get("address", ""),
        "budget": meter.get("budget", 0),
        "avatarUrl": meter.get("avatarUrl", "")
    })

#==================
@app.route("/user/<phone>/budget", methods=["POST"])
def update_budget(phone):
    data = request.get_json(force=True)
    budget = data.get("budget")
    if budget is None:
        return jsonify({"status": False, "msg": "Budget missing"}), 400
    adminmeters.update_one({"phone": phone}, {"$set": {"budget": budget}})
    return jsonify({"status": True, "budget": budget})

#===============

@app.route("/")
def home():
    return "Smart Meter Server Running (Phone-based API)"

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT",5001))
    app.run(host="0.0.0.0",port=port)
