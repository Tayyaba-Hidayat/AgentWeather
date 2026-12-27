"""Download 1 year of hourly Lahore data and save it to raw_history.csv"""
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

LAT, LON = 31.5204, 74.3587
HERE = os.path.dirname(os.path.abspath(__file__))

key = ""
with open(os.path.join(HERE, ".env"), encoding="utf-8-sig") as f:
    for line in f:
        if line.startswith("OPENWEATHER_API_KEY="):
            key = line.split("=", 1)[1].strip()

today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
start = today - timedelta(days=365)
end = today - timedelta(hours=1)


def get_json(url, params):
    r = requests.get(url, params=params, timeout=120)
    if r.status_code != 200:
        # do not print the URL, because it can contain the key
        raise SystemExit(f"Error {r.status_code}: {r.text[:200]}")
    return r.json()


def open_meteo(url, columns, extra=None):
    params = {"latitude": LAT, "longitude": LON, "timezone": "UTC",
              "start_date": start.date().isoformat(),
              "end_date": end.date().isoformat(), "hourly": ",".join(columns)}
    params.update(extra or {})
    df = pd.DataFrame(get_json(url, params)["hourly"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time")


print("1/3 Weather (Open-Meteo)...")
weather = open_meteo(
    "https://historical-forecast-api.open-meteo.com/v1/forecast",
    ["temperature_2m", "relative_humidity_2m", "precipitation",
     "wind_speed_10m", "wind_direction_10m"],
    {"wind_speed_unit": "ms"})

print("2/3 AQI and UV (Open-Meteo)...")
air = open_meteo("https://air-quality-api.open-meteo.com/v1/air-quality",
                 ["us_aqi", "uv_index", "pm2_5", "pm10"])

# Save the Open-Meteo data first, so it is never lost
hours = pd.date_range(start, end, freq="h", name="time")
data = pd.DataFrame(index=hours).join([weather, air])
out = os.path.join(HERE, "raw_history.csv")
data.to_csv(out)
print("Saved Open-Meteo data. Rows:", len(data))

print("3/3 Pollution (OpenWeather), one week at a time...")
items, fails, chunk_end = [], 0, end
while chunk_end > start and fails < 3:  # newest first
    chunk_start = max(chunk_end - timedelta(days=7), start)
    try:
        r = requests.get(
            "https://api.openweathermap.org/data/2.5/air_pollution/history",
            params={"lat": LAT, "lon": LON, "appid": key,
                    "start": int(chunk_start.timestamp()),
                    "end": int(chunk_end.timestamp())}, timeout=60)
        status = r.status_code
    except requests.RequestException:
        status = "no connection"
    if status == 200:
        items += r.json()["list"]
        fails = 0
        print("   got", chunk_start.date(), "to", chunk_end.date())
    else:
        fails += 1
        print("   failed", chunk_start.date(), "-", status)
        time.sleep(5)
    chunk_end = chunk_start

if items:
    owm = pd.DataFrame([{"time": i["dt"], "owm_pm2_5": i["components"]["pm2_5"],
                         "owm_pm10": i["components"]["pm10"]} for i in items])
    owm["time"] = pd.to_datetime(owm["time"], unit="s", utc=True).dt.floor("h")
    data = data.join(owm.drop_duplicates("time").set_index("time"))
    data.to_csv(out)
else:
    print("OpenWeather history is not available now. Continuing without it.")

print("\nRows:", len(data))
print("Missing values in each column:")
print(data.isna().sum().to_string())
print("\nSaved: raw_history.csv")
