"""Four agents in one LangGraph graph: Forecast, Alert, Report, Drift"""
import json
import os
import time
from typing import TypedDict

import joblib
import numpy as np
import pandas as pd
import requests
from langgraph.graph import END, StateGraph

from ingest import HERE, connect, env, save

TARGETS = ["aqi", "temperature", "precipitation", "humidity", "uv_index",
           "wind_speed", "wind_dir_sin", "wind_dir_cos"]
NOW = pd.Timestamp.now(tz="UTC")
LOGS = {"calls": [], "failures": [], "drift": [], "alerts": [], "ledger": []}


class State(TypedDict):
    memory: dict
    forecast: list
    alerts: list
    new_alert: bool
    drift: list


def add_log(kind, **values):
    ms = int(time.time() * 1000) + len(LOGS[kind])
    LOGS[kind].append({"city": "lahore", "id": ms, "time": NOW, **values})


# ---------- data and models ----------
print("Loading data and models from Hopsworks...")
project = connect()
fs = project.get_feature_store()
registry = project.get_model_registry()
hist = (fs.get_feature_group("lahore_features", version=2).read()
        .sort_values("ts").drop_duplicates("ts").reset_index(drop=True))
cache = {}


def load_model(name, metric):
    if name not in cache:
        models = registry.get_models(name)
        best = min(models, key=lambda m: m.training_metrics[metric])
        folder = best.download()
        with open(os.path.join(folder, "info.json")) as f:
            info = json.load(f)
        info["version"] = best.version
        cache[name] = (info, os.path.join(folder, info["file"] or "info.json"))
    return cache[name]


def predict(target, positions):
    """Forecast 24 hours ahead, starting from each row number in positions"""
    info, path = load_model("lahore_" + target, "rmse")
    kind = info["algorithm"]
    if kind == "baseline":
        out = hist[target].to_numpy()[positions]
    elif kind in ("ridge", "random_forest"):
        model = joblib.load(path)
        out = model.predict(hist.iloc[positions][list(model.feature_names_in_)])
    elif kind == "sarimax":
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        start = max(0, int(min(positions)) - 2160)
        series = hist[target].to_numpy(dtype=float)[start:]
        res = SARIMAX(series, order=tuple(info["order"]),
                      seasonal_order=tuple(info["seasonal_order"])
                      ).filter(info["params"])
        T, Z = res.model.ssm["transition"], res.model.ssm["design"]
        if T.ndim == 3:
            T, Z = T[:, :, 0], Z[:, :, 0]
        all_rows = (Z @ np.linalg.matrix_power(T, 24) @ res.filtered_state)[0]
        out = all_rows[np.asarray(positions) - start]
    else:  # lstm
        import torch
        ck = torch.load(path, weights_only=False)
        lstm = torch.nn.LSTM(len(ck["inputs"]), 64, batch_first=True)
        head = torch.nn.Linear(64, len(ck["targets"]))
        part = lambda p: {k[len(p):]: v for k, v in ck["state"].items() if k.startswith(p)}
        lstm.load_state_dict(part("lstm."))
        head.load_state_dict(part("out."))
        X = ((hist[ck["inputs"]].to_numpy(dtype="float32") - ck["x_mean"]) / ck["x_std"])
        batch = torch.tensor(np.stack(
            [X[i - ck["window"] + 1:i + 1] for i in positions]), dtype=torch.float32)
        with torch.no_grad():
            pred = head(lstm(batch)[0][:, -1]).numpy() * ck["y_std"] + ck["y_mean"]
        out = pred[:, ck["targets"].index(target)]
    out = np.asarray(out, dtype=float)
    if target in ("aqi", "precipitation", "uv_index", "wind_speed"):
        out = np.clip(out, 0, None)
    if target == "humidity":
        out = np.clip(out, 0, 100)
    return out


# ---------- LLM with logging and fallback ----------
def ask_llm(agent, prompt, fallback):
    for attempt in (1, 2):
        started, model = time.time(), ""
        try:
            from groq import Groq
            client = Groq(api_key=env("GROQ_API_KEY"), timeout=30, max_retries=0)
            available = [m.id for m in client.models.list().data]
            wanted = [env("GROQ_MODEL"), "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
            wanted += [m for m in available if any(x in m for x in ("llama", "qwen", "gpt-oss"))
                       and "guard" not in m]
            model = next(m for m in wanted if m in available)
            reply = client.chat.completions.create(
                model=model, max_completion_tokens=2000,
                messages=[{"role": "user", "content": prompt}])
            text = (reply.choices[0].message.content or "").strip()
            if not text:
                raise ValueError("empty answer")
            add_log("calls", agent=agent, model=model, prompt=prompt, response=text,
                    latency=time.time() - started, status="ok")
            return text
        except Exception as error:
            for kind in ("calls", "failures"):
                add_log(kind, agent=agent, model=model or "none", prompt=prompt,
                        response=f"{type(error).__name__}: {error}"[:300],
                        latency=time.time() - started, status="failed")
            print(f"  LLM call failed ({type(error).__name__}), attempt {attempt}")
    return fallback


# ---------- agent 1: forecast ----------
def forecast_agent(state):
    print("Forecast Agent...")
    positions = np.arange(len(hist) - 24, len(hist))
    values = {t: predict(t, positions) for t in TARGETS}
    rain_info, rain_path = load_model("lahore_rain_probability", "brier")
    rain_model = joblib.load(rain_path)
    values["rain_probability"] = rain_model.predict_proba(
        hist.iloc[positions][list(rain_model.feature_names_in_)])[:, 1]
    degrees = np.degrees(np.arctan2(values.pop("wind_dir_sin"),
                                    values.pop("wind_dir_cos"))) % 360
    values["wind_direction"] = degrees
    rows = []
    for i, pos in enumerate(positions):
        target_ts = int(hist["ts"].iloc[pos]) + 86400
        row = {"target_ts": target_ts}
        for metric, series in values.items():
            row[metric] = round(float(series[i]), 2)
            add_log("ledger", metric=metric, target_ts=target_ts,
                    forecast=float(series[i]), state="")
        rows.append(row)
    return {"forecast": rows}


# ---------- agent 2: alerts (fixed rules decide, LLM only writes) ----------
def alert_agent(state):
    print("Alert Agent...")
    f = pd.DataFrame(state["forecast"])
    rules = [
        ("air", f.aqi.max() > 150, f"AQI up to {f.aqi.max():.0f}",
         "Limit long outdoor activity.", "Stay indoors and keep windows closed.",
         "Wear a well-fitted N95 mask and take indoor breaks."),
        ("heat", f.temperature.max() >= 40, f"heat up to {f.temperature.max():.0f} C",
         "Drink water and avoid the midday sun.", "Stay in a cool place; check on the elderly.",
         "Rest in shade often and drink water often."),
        ("cold", f.temperature.min() <= 5, f"cold down to {f.temperature.min():.0f} C",
         "Dress in warm layers.", "Keep warm indoors.", "Wear warm layers and gloves."),
        ("rain", f.precipitation.max() >= 7.6 or f.rain_probability.max() >= 0.6,
         f"rain chance up to {f.rain_probability.max():.0%}",
         "Carry an umbrella and avoid flooded roads.", "Avoid unnecessary travel.",
         "Watch for slippery ground and stop work near electricity."),
        ("humidity", (f.humidity.max() >= 85 and f.temperature.max() >= 30) or f.humidity.min() <= 20,
         f"humidity from {f.humidity.min():.0f}% to {f.humidity.max():.0f}%",
         "Stay hydrated.", "People with breathing problems should take care.",
         "Take more breaks and drink water."),
        ("uv", f.uv_index.max() >= 6, f"UV index up to {f.uv_index.max():.0f}",
         "Use sunscreen and a hat.", "Children should avoid the midday sun.",
         "Cover skin and use shade from 11 am to 3 pm."),
        ("wind", f.wind_speed.max() >= 10.8, f"strong wind up to {f.wind_speed.max():.0f} m/s",
         "Secure loose objects.", "Stay away from trees and signboards.",
         "Stop work at height."),
    ]
    alerts = [{"type": name, "what": what, "public": pub, "sensitive": sens, "outdoor": out}
              for name, active, what, pub, sens, out in rules if active]
    if alerts:
        template = "Warning for Lahore in the next 24 hours: " + "; ".join(a["what"] for a in alerts) + "."
        message = ask_llm("alert", "Write a 2-sentence public weather warning for Lahore. "
                          "Use only these facts, add no numbers: " + json.dumps(alerts), template)
        for a in alerts:
            add_log("alerts", type=a["type"], what=a["what"], public=a["public"],
                    sensitive=a["sensitive"], outdoor=a["outdoor"], message=message)
    old = set(state["memory"].get("alert_types", []))
    new = bool({a["type"] for a in alerts} - old)
    state["memory"]["alert_types"] = [a["type"] for a in alerts]
    return {"alerts": alerts, "new_alert": new, "memory": state["memory"]}


# ---------- agent 3: weather report ----------
def need_report(state):
    today = str(NOW.tz_convert("Asia/Karachi").date())
    due = state["new_alert"] or state["memory"].get("report_date") != today
    return "report" if due else "drift"


def report_agent(state):
    print("Weather Report Agent...")
    f = pd.DataFrame(state["forecast"])
    facts = {
        "temperature_C": [f.temperature.min().round(), f.temperature.max().round()],
        "humidity_percent": [f.humidity.min().round(), f.humidity.max().round()],
        "max_AQI": round(f.aqi.max()), "max_UV": round(f.uv_index.max()),
        "max_wind_m_s": round(f.wind_speed.max(), 1),
        "max_rain_chance_percent": round(f.rain_probability.max() * 100),
        "rain_mm_total": round(f.precipitation.sum(), 1),
        "alerts": [a["what"] for a in state["alerts"]]}
    template = (f"Lahore, next 24 hours: {facts['temperature_C'][0]:.0f} to "
                f"{facts['temperature_C'][1]:.0f} C, AQI up to {facts['max_AQI']}, rain chance "
                f"up to {facts['max_rain_chance_percent']}%. Alerts: "
                f"{', '.join(facts['alerts']) or 'none'}.")
    report = ask_llm("report", "Write a short news-style weather report (under 120 words) for "
                     "Lahore, next 24 hours. Use only these facts: " + json.dumps(facts), template)
    state["memory"]["report"] = report
    state["memory"]["report_date"] = str(NOW.tz_convert("Asia/Karachi").date())
    return {"memory": state["memory"]}


# ---------- agent 4: drift ----------
def psi(reference, live):
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(reference, edges)[0] / len(reference) + 1e-4
    b = np.histogram(live, edges)[0] / len(live) + 1e-4
    return float(np.sum((b - a) * np.log(b / a)))


def drift_agent(state):
    print("Drift Agent...")
    events = []
    train = hist.iloc[:int(len(hist) * 0.7)]
    day = pd.to_datetime(train["time"], utc=True).dt.dayofyear
    distance = (day - NOW.dayofyear).abs()
    reference = train[np.minimum(distance, 365 - distance) <= 30]
    live = hist.tail(168)
    if len(reference) >= 200:
        for col in ["temperature", "humidity", "aqi", "wind_speed"]:
            value = psi(reference[col], live[col])
            if value > 0.25:
                events.append((col, "data", value, 0.25))
    positions = np.arange(len(hist) - 192, len(hist) - 24)
    for t in TARGETS:
        info, _ = load_model("lahore_" + t, "rmse")
        later = hist["ts"].iloc[positions].to_numpy() + 86400
        actual = hist.set_index("ts")[t].reindex(later).to_numpy()
        ok = ~np.isnan(actual)
        error = float(np.sqrt(np.mean((predict(t, positions[ok]) - actual[ok]) ** 2)))
        limit = 1.3 * info["rmse"]
        if error > limit:
            events.append((t, "model", error, limit))
    action = "none"
    if events:
        action = "logged and team alerted; retrain needed"
        last = state["memory"].get("retrain_ts", 0)
        token, repo = env("GH_TOKEN"), env("GITHUB_REPOSITORY")
        if token and repo and time.time() - last > 86400:
            r = requests.post(
                f"https://api.github.com/repos/{repo}/actions/workflows/daily.yml/dispatches",
                headers={"Authorization": "Bearer " + token}, json={"ref": "main"}, timeout=30)
            if r.status_code in (200, 204):
                action = "retraining started"
                state["memory"]["retrain_ts"] = time.time()
        print(f"::warning::Drift detected in {len(events)} checks. {action}")
    for metric, kind, value, limit in events:
        add_log("drift", metric=metric, drift_type=kind, score=value,
                threshold=limit, action=action)
    return {"drift": [{"metric": m, "type": k, "score": round(v, 3), "threshold": round(l, 3),
                       "action": action} for m, k, v, l in events], "memory": state["memory"]}


graph = StateGraph(State)
graph.add_node("forecast_agent", forecast_agent)
graph.add_node("alert_agent", alert_agent)
graph.add_node("report_agent", report_agent)
graph.add_node("drift_agent", drift_agent)
graph.set_entry_point("forecast_agent")
graph.add_edge("forecast_agent", "alert_agent")
graph.add_conditional_edges("alert_agent", need_report,
                            {"report": "report_agent", "drift": "drift_agent"})
graph.add_edge("report_agent", "drift_agent")
graph.add_edge("drift_agent", END)

# state from the last run, saved in the Forecast Ledger
memory = {}
try:
    old = fs.get_feature_group("lahore_forecast_ledger", version=1).read()
    old = old[old.metric == "_state"].sort_values("id")
    if len(old):
        memory = json.loads(old["state"].iloc[-1])
except Exception:
    print("No earlier state found (normal on the first run).")

result = graph.compile().invoke(
    {"memory": memory, "forecast": [], "alerts": [], "new_alert": False, "drift": []})
add_log("ledger", metric="_state", target_ts=0, forecast=0.0,
        state=json.dumps(result["memory"]))

os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
try:  # keep the recent log history for the dashboard
    with open(os.path.join(HERE, "outputs", "latest.json"), encoding="utf-8") as f:
        history = json.load(f).get("history", {})
except (OSError, ValueError):
    history = {}
for kind in ("calls", "failures", "drift", "alerts"):
    rows = [{k: str(v)[:600] if k in ("time", "prompt", "response") else v
             for k, v in row.items() if k not in ("city", "id")} for row in LOGS[kind]]
    history[kind] = (history.get(kind, []) + rows)[-100:]
with open(os.path.join(HERE, "outputs", "latest.json"), "w", encoding="utf-8") as f:
    json.dump({"run_time": str(NOW), "forecast": result["forecast"],
               "alerts": result["alerts"], "report": result["memory"].get("report", ""),
               "drift": result["drift"], "failed_llm_calls": len(LOGS["failures"]),
               "history": history}, f, indent=1)

names = {"ledger": "lahore_forecast_ledger", "calls": "lahore_agent_calls",
         "failures": "lahore_failures", "drift": "lahore_drift_log",
         "alerts": "lahore_alerts"}
print("Saving logs...")
for kind, rows in LOGS.items():
    if rows:
        key = ["city", "id"]
        save(fs, names[kind], pd.DataFrame(rows), key)

print("\nALERTS:", [a["what"] for a in result["alerts"]] or "none")
print("REPORT:", result["memory"].get("report", ""))
print("DRIFT EVENTS:", len(result["drift"]), "| FAILED LLM CALLS:", len(LOGS["failures"]))
print("DONE!")
