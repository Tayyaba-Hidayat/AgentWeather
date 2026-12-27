"""Hourly feature pipeline: fetch newest data, make features, save to Hopsworks"""
import os
import time

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
LAT, LON = 31.5204, 74.3587


def env(name):
    """Read a key from .env (your computer) or from the environment (GitHub)"""
    path = os.path.join(HERE, ".env")
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                if line.startswith(name + "="):
                    return line.split("=", 1)[1].strip()
    return os.environ.get(name, "")


def connect():
    import hopsworks
    return hopsworks.login(host="eu-west.cloud.hopsworks.ai",
                           api_key_value=env("HOPSWORKS_API_KEY"), engine="python")


def save(fs, name, table, key, version=1, wait=False):
    group = fs.get_or_create_feature_group(
        name=name, version=version, primary_key=key, event_time="time",
        time_travel_format="HUDI", stream=True, online_enabled=False)
    group.insert(table, write_options={"wait_for_job": wait})


def get_json(url, params):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(5)
    return None


def open_meteo(url, columns, extra=None):
    params = {"latitude": LAT, "longitude": LON, "timezone": "UTC",
              "past_days": 7, "forecast_days": 1, "hourly": ",".join(columns)}
    params.update(extra or {})
    data = get_json(url, params)
    if data is None:
        raise SystemExit("Open-Meteo is not answering. Try again later.")
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time")


def make_features(raw):
    df = raw.copy()
    local = df["time"].dt.tz_convert("Asia/Karachi")
    df["hour_sin"] = np.sin(2 * np.pi * local.dt.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * local.dt.hour / 24)
    df["day_of_week"] = local.dt.dayofweek.astype("int64")
    df["month"] = local.dt.month.astype("int64")
    angle = np.radians(df["wind_direction"])
    df["wind_dir_sin"] = np.sin(angle)
    df["wind_dir_cos"] = np.cos(angle)
    for col in ["temperature", "humidity", "precipitation", "wind_speed",
                "aqi", "uv_index"]:
        for lag in [1, 3, 24]:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
        for window in [6, 24]:
            df[f"{col}_mean{window}"] = df[col].rolling(window).mean()
            df[f"{col}_std{window}"] = df[col].rolling(window).std()
        df[f"{col}_change"] = df[col].diff()
    return df.dropna().reset_index(drop=True)


def fetch_raw():
    weather = open_meteo(
        "https://api.open-meteo.com/v1/forecast",
        ["temperature_2m", "relative_humidity_2m", "precipitation",
         "wind_speed_10m", "wind_direction_10m"], {"wind_speed_unit": "ms"})
    air = open_meteo("https://air-quality-api.open-meteo.com/v1/air-quality",
                     ["us_aqi", "uv_index", "pm2_5", "pm10"])
    raw = weather.join(air).rename(columns={
        "temperature_2m": "temperature", "relative_humidity_2m": "humidity",
        "wind_speed_10m": "wind_speed", "wind_direction_10m": "wind_direction",
        "us_aqi": "aqi"})
    raw = raw[raw.index <= pd.Timestamp.now(tz="UTC").floor("h")]
    # short gaps only, filled with past values (no leakage)
    raw = raw.astype("float64").ffill(limit=3).dropna().reset_index()
    raw.insert(0, "city", "lahore")
    raw.insert(1, "ts", [int(t.timestamp()) for t in raw["time"]])
    return raw


def observations():
    """Current readings from OpenWeather and AQICN, kept as separate features"""
    hour = pd.Timestamp.now(tz="UTC").floor("h")
    row = {"city": "lahore", "ts": int(hour.timestamp()), "time": hour,
           "owm_temperature": np.nan, "owm_humidity": np.nan,
           "owm_wind_speed": np.nan, "owm_pm2_5": np.nan, "aqicn_aqi": np.nan}
    place = {"lat": LAT, "lon": LON, "appid": env("OPENWEATHER_API_KEY")}
    w = get_json("https://api.openweathermap.org/data/2.5/weather",
                 {**place, "units": "metric"})
    if w:
        row.update(owm_temperature=float(w["main"]["temp"]),
                   owm_humidity=float(w["main"]["humidity"]),
                   owm_wind_speed=float(w["wind"]["speed"]))
    p = get_json("https://api.openweathermap.org/data/2.5/air_pollution", place)
    if p:
        row["owm_pm2_5"] = float(p["list"][0]["components"]["pm2_5"])
    a = get_json("https://api.waqi.info/search/",
                 {"token": env("AQICN_TOKEN"), "keyword": "lahore"})
    if a and a.get("status") == "ok":
        fresh = [i for i in a["data"] if str(i.get("aqi")).isdigit()
                 and time.time() - i["time"].get("vtime", 0) < 24 * 3600]
        if fresh:
            row["aqicn_aqi"] = float(max(fresh, key=lambda i: i["time"]["vtime"])["aqi"])
    return pd.DataFrame([row])


if __name__ == "__main__":
    raw = fetch_raw()
    features = make_features(raw)
    fs = connect().get_feature_store()
    save(fs, "lahore_raw", raw, ["city", "ts"], version=2)
    save(fs, "lahore_observations", observations(), ["city", "ts"])
    save(fs, "lahore_features", features, ["city", "ts"], version=2, wait=True)
    print("DONE! Newest hour:", features["time"].iloc[-1])
