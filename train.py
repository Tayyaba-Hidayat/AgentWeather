"""Train baseline, Ridge and Random Forest for a 24-hour-ahead forecast"""
import os

import hopsworks
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (brier_score_loss, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "models"), exist_ok=True)

key = ""
with open(os.path.join(HERE, ".env"), encoding="utf-8-sig") as f:
    for line in f:
        if line.startswith("HOPSWORKS_API_KEY="):
            key = line.split("=", 1)[1].strip()

project = hopsworks.login(host="eu-west.cloud.hopsworks.ai",
                          api_key_value=key, engine="python")
group = project.get_feature_store().get_feature_group("lahore_features", version=2)
df = group.read().sort_values("ts").reset_index(drop=True)
print("Rows from Hopsworks:", len(df))

features = [c for c in df.columns if c not in ("city", "ts", "time")]
targets = ["aqi", "temperature", "precipitation", "humidity", "uv_index",
           "wind_speed", "wind_dir_sin", "wind_dir_cos"]

# target = value 24 hours later, matched by timestamp
indexed = df.set_index("ts")
for t in targets:
    df["y_" + t] = df["ts"].add(86400).map(indexed[t])
df = df.dropna().reset_index(drop=True)

# time split 70/15/15, with a 24-row gap so targets do not overlap
n = len(df)
a, b = int(n * 0.70), int(n * 0.85)
train, val, test = df[:a - 24], df[a:b - 24], df[b:]

results = []


def score(target, model_name, split, y, p):
    results.append({"target": target, "model": model_name, "split": split,
                    "RMSE": mean_squared_error(y, p) ** 0.5,
                    "MAE": mean_absolute_error(y, p), "R2": r2_score(y, p)})


for t in targets:
    print("Training:", t)
    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, max_features=0.5,
            n_jobs=-1, random_state=42)}
    for split, part in [("validation", val), ("test", test)]:
        score(t, "baseline", split, part["y_" + t], part[t])
    for name, model in models.items():
        model.fit(train[features], train["y_" + t])
        for split, part in [("validation", val), ("test", test)]:
            score(t, name, split, part["y_" + t], model.predict(part[features]))
        joblib.dump(model, os.path.join(HERE, "models", f"{t}_{name}.joblib"),
                    compress=3)

table = pd.DataFrame(results).round(3)
table.to_csv(os.path.join(HERE, "results.csv"), index=False)
for split in ["validation", "test"]:
    print(f"\n{split.upper()} RMSE (lower is better)")
    print(table[table.split == split].pivot(
        index="target", columns="model", values="RMSE").to_string())

# rain probability (lower Brier score is better)
rain_train = (train["y_precipitation"] > 0).astype(int)
rain_models = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1)),
    "random_forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=42)}
print("\nRAIN PROBABILITY, Brier score")
for split, part in [("validation", val), ("test", test)]:
    y = (part["y_precipitation"] > 0).astype(int)
    print(split, "baseline:", round(brier_score_loss(y, (part["precipitation"] > 0).astype(int)), 4))
for name, model in rain_models.items():
    model.fit(train[features], rain_train)
    for split, part in [("validation", val), ("test", test)]:
        y = (part["y_precipitation"] > 0).astype(int)
        p = model.predict_proba(part[features])[:, 1]
        print(split, name + ":", round(brier_score_loss(y, p), 4))
    joblib.dump(model, os.path.join(HERE, "models", f"rain_{name}.joblib"), compress=3)
    if name == "random_forest":
        y = (val["y_precipitation"] > 0).astype(int)
        with open(os.path.join(HERE, "rain_brier.txt"), "w") as f:
            f.write(str(brier_score_loss(y, model.predict_proba(val[features])[:, 1])))

print("\nDONE! Saved results.csv and the models folder")
