"""Make features from raw_history.csv and upload both tables to Hopsworks"""
import os

import hopsworks
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

raw = pd.read_csv(os.path.join(HERE, "raw_history.csv"))
raw["time"] = pd.to_datetime(raw["time"], utc=True)
raw = raw.rename(columns={
    "temperature_2m": "temperature", "relative_humidity_2m": "humidity",
    "wind_speed_10m": "wind_speed", "wind_direction_10m": "wind_direction",
    "us_aqi": "aqi"})
raw = raw.drop(columns=[c for c in raw.columns if c.startswith("owm_")])
raw = raw.sort_values("time").reset_index(drop=True)

numbers = ["temperature", "humidity", "precipitation", "wind_speed",
           "wind_direction", "aqi", "uv_index", "pm2_5", "pm10"]
raw[numbers] = raw[numbers].astype("float64")
raw.insert(0, "city", "lahore")
raw.insert(1, "ts", [int(t.timestamp()) for t in raw["time"]])

df = raw.copy()
# calendar features (Lahore local time)
local = df["time"].dt.tz_convert("Asia/Karachi")
df["hour_sin"] = np.sin(2 * np.pi * local.dt.hour / 24)
df["hour_cos"] = np.cos(2 * np.pi * local.dt.hour / 24)
df["day_of_week"] = local.dt.dayofweek.astype("int64")
df["month"] = local.dt.month.astype("int64")

angle = np.radians(df["wind_direction"])
df["wind_dir_sin"] = np.sin(angle)
df["wind_dir_cos"] = np.cos(angle)

# past values only, so there is no data leakage
for col in ["temperature", "humidity", "precipitation", "wind_speed",
            "aqi", "uv_index"]:
    for lag in [1, 3, 24]:
        df[f"{col}_lag{lag}"] = df[col].shift(lag)
    for window in [6, 24]:
        df[f"{col}_mean{window}"] = df[col].rolling(window).mean()
        df[f"{col}_std{window}"] = df[col].rolling(window).std()
    df[f"{col}_change"] = df[col].diff()

df = df.dropna().reset_index(drop=True)
print("Raw rows:", len(raw), "| Feature rows:", len(df))

key = ""
with open(os.path.join(HERE, ".env"), encoding="utf-8-sig") as f:
    for line in f:
        if line.startswith("HOPSWORKS_API_KEY="):
            key = line.split("=", 1)[1].strip()

project = hopsworks.login(host="eu-west.cloud.hopsworks.ai",
                          api_key_value=key, engine="python")
fs = project.get_feature_store()

for name, table in [("lahore_raw", raw), ("lahore_features", df)]:
    group = fs.get_or_create_feature_group(
        name=name, version=2, primary_key=["city", "ts"],
        time_travel_format="HUDI", stream=True,
        event_time="time", online_enabled=False,
        description="Hourly Lahore weather and air quality")
    group.insert(table, write_options={"wait_for_job": True})
    print("Uploaded:", name)

print("\nDONE!")
