"""AgentWeather: a cute dashboard for Lahore"""
import html
import json
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RAW = "https://raw.githubusercontent.com/Tayyaba-Hidayat/AgentWeather/main/outputs/"

st.set_page_config(page_title="AgentWeather Lahore", page_icon="🌈", layout="wide")


@st.cache_data(ttl=300)
def read_text(name):
    try:
        r = requests.get(RAW + name, timeout=20)
        if r.status_code == 200:
            return r.text
    except requests.RequestException:
        pass
    path = ROOT / "outputs" / name
    return path.read_text(encoding="utf-8") if path.exists() else ""


text = read_text("latest.json")
if not text:
    st.info("No forecast yet. Run the Hourly forecast workflow first. 🌱")
    st.stop()
data = json.loads(text)
history = data.get("history", {})
f = pd.DataFrame(data["forecast"])
f["time"] = (pd.to_datetime(f["target_ts"], unit="s", utc=True)
             .dt.tz_convert("Asia/Karachi").dt.tz_localize(None))
now = pd.Timestamp.now(tz="Asia/Karachi")
night = now.hour < 6 or now.hour >= 18
rainy = f.rain_probability.max() >= 0.5

sky = ("linear-gradient(135deg,#1b1f4b,#4b3f8f,#8a5fbf)" if night else
       "linear-gradient(135deg,#8fa9c9,#b7c7de,#d9d2ea)" if rainy else
       "linear-gradient(135deg,#7ec8ff,#c9b6ff,#ffc8dd)")
sparkle = "✨ ⭐ 🌙 ✨ ⭐" if night else "☁️ 🌧️ ☁️ 💧 ☁️" if rainy else "☁️ 🦋 ☀️ 🌸 ☁️"

st.markdown(f"""<style>
.stApp {{background:linear-gradient(180deg,#fdf4ff,#eef7ff);}}
.stApp, .stApp p, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp label,
button[data-baseweb="tab"] p {{color:#35305c !important;}}
.hero {{background:{sky};border-radius:28px;padding:30px;text-align:center;
       box-shadow:0 10px 30px rgba(90,70,160,.25);}}
.hero h1, .hero p {{color:white !important;text-shadow:0 2px 8px rgba(0,0,0,.35);margin:0;}}
.float {{font-size:2rem;animation:float 4s ease-in-out infinite;}}
@keyframes float {{50% {{transform:translateY(-10px);}}}}
.card {{background:white;border-radius:22px;padding:16px;text-align:center;margin-bottom:12px;
       box-shadow:0 6px 18px rgba(120,90,200,.15);transition:.25s;}}
.card:hover {{transform:translateY(-5px) scale(1.02);}}
.big {{font-size:1.5rem;font-weight:800;}}
</style>""", unsafe_allow_html=True)


def card(column, icon, title, value, note):
    column.markdown(f'<div class="card"><div class="float">{icon}</div><b>{title}</b>'
                    f'<div class="big">{value}</div><small>{html.escape(note)}</small></div>',
                    unsafe_allow_html=True)


st.markdown(f'<div class="hero"><div class="float">{sparkle}</div><h1>AgentWeather Lahore</h1>'
            f'<p>Your magical 24-hour forecast 🌈</p></div>', unsafe_allow_html=True)
st.caption(f"Last agent run: {data['run_time'][:16]} UTC")
age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(data["run_time"])).total_seconds() / 3600
if age > 3:
    st.warning(f"This forecast is {age:.0f} hours old.")

today, agents, explore, why, health = st.tabs(
    ["🌤️ Forecast", "🤖 Agents", "🔍 Explore", "💡 Why", "🩺 Health"])

with today:
    worst = f.aqi.max()
    face, word = (("😄", "The air is fresh!") if worst <= 50 else
                  ("🙂", "The air is okay.") if worst <= 100 else
                  ("😐", "Sensitive people, take care.") if worst <= 150 else
                  ("😷", "Unhealthy air. Wear a mask.") if worst <= 200 else
                  ("🥺", "Very bad air. Stay indoors."))
    st.markdown(f'<div class="card"><div class="float" style="font-size:4rem">{face}</div>'
                f'<div class="big">{word}</div></div>', unsafe_allow_html=True)
    arrows = ["⬇️", "↙️", "⬅️", "↖️", "⬆️", "↗️", "➡️", "↘️"]
    direction = f.wind_direction.iloc[0]
    c = st.columns(3)
    card(c[0], "🌫️", "AQI", f"{f.aqi.min():.0f} – {f.aqi.max():.0f}", "US AQI")
    card(c[1], "🌡️", "Temperature", f"{f.temperature.min():.0f} – {f.temperature.max():.0f} °C", "next 24 hours")
    card(c[2], "🌧️", "Rain", f"{f.rain_probability.max():.0%}", f"highest chance, {f.precipitation.sum():.1f} mm in total")
    c = st.columns(3)
    card(c[0], "💧", "Humidity", f"{f.humidity.min():.0f} – {f.humidity.max():.0f} %", "next 24 hours")
    card(c[1], "🕶️", "UV Index", f"{f.uv_index.max():.0f}", "highest value")
    card(c[2], "🍃", "Wind", f"{f.wind_speed.max():.1f} m/s",
         f"first hour: {arrows[int((direction + 22.5) // 45) % 8]} from {direction:.0f}°")

    st.subheader("📖 Today's story")
    st.markdown(f'<div class="card">{html.escape(data.get("report", "No report yet.").replace("**", ""))}</div>',
                unsafe_allow_html=True)

    st.subheader("⏰ Hour by hour")
    names = {"AQI": "aqi", "Temperature (°C)": "temperature", "Rain (mm)": "precipitation",
             "Rain chance": "rain_probability", "Humidity (%)": "humidity", "UV Index": "uv_index",
             "Wind speed (m/s)": "wind_speed", "Wind direction (°)": "wind_direction"}
    pick = st.selectbox("Choose a metric", list(names))
    st.altair_chart(alt.Chart(f).mark_line(point=True, color="#8b5cf6", strokeWidth=3).encode(
        x=alt.X("time:T", title="Lahore time"), y=alt.Y(names[pick] + ":Q", title=pick),
        tooltip=["time:T", names[pick]]), width="stretch")

with agents:
    c = st.columns(4)
    card(c[0], "🔮", "Forecast Agent", f"{len(f)} hours", "forecast ready")
    card(c[1], "🚨", "Alert Agent", f"{len(data['alerts'])}", "active alerts")
    card(c[2], "📰", "Report Agent", "✍️", "story written")
    card(c[3], "🕵️", "Drift Agent", f"{len(data['drift'])}", "drift events now")
    st.subheader("Alerts")
    if not data["alerts"]:
        st.success("No alerts. Enjoy your day! 🌸")
    for a in data["alerts"]:
        st.warning(f"**{a['what']}**\n\n👨‍👩‍👧 Public: {a['public']}\n\n"
                   f"💗 Sensitive groups: {a['sensitive']}\n\n👷 Outdoor workers: {a['outdoor']}")
    st.subheader("Recent AI calls")
    if history.get("calls"):
        table = pd.DataFrame(history["calls"]).iloc[::-1]
        st.dataframe(table, width="stretch", hide_index=True)
    else:
        st.write("No calls saved yet.")

with explore:
    images = sorted((ROOT / "eda_charts").glob("*.png"))
    if images:
        chosen = st.selectbox("Choose a chart", images, format_func=lambda p: p.stem)
        st.image(str(chosen))
    else:
        st.info("Upload the eda_charts folder to GitHub to see the charts.")

with why:
    st.write("LIME shows which clues pushed the models' forecasts up or down.")
    names = ["aqi", "temperature", "precipitation", "humidity", "uv_index",
             "wind_speed", "wind_dir_sin", "wind_dir_cos"]
    chosen = st.selectbox("Choose a metric to explain", names)
    st.image("https://raw.githubusercontent.com/Tayyaba-Hidayat/AgentWeather/"
             f"main/lime_charts/lime_charts/{chosen}.png"))

with health:
    st.subheader("Drift now")
    if data["drift"]:
        st.dataframe(pd.DataFrame(data["drift"]), width="stretch", hide_index=True)
    else:
        st.success("No drift right now. 💚")
    st.subheader("Drift history")
    st.dataframe(pd.DataFrame(history.get("drift", [])).iloc[::-1],
                 width="stretch", hide_index=True)
    st.subheader("Failed AI calls")
    if history.get("failures"):
        st.dataframe(pd.DataFrame(history["failures"]).iloc[::-1],
                     width="stretch", hide_index=True)
    else:
        st.success("No failed calls saved. 🎀")
    st.subheader("Model scores")
    scores = read_text("results.csv")
    if scores:
        from io import StringIO
        table = pd.read_csv(StringIO(scores))
        split = st.radio("Data", ["validation", "test"], horizontal=True)
        metric = st.radio("Score", ["RMSE", "MAE", "R2"], horizontal=True)
        st.dataframe(table[table.split == split].pivot(index="target", columns="model", values=metric),
                     width="stretch")
    else:
        st.info("Scores appear after the Daily training workflow.")
