"""LIME explanations for the Ridge / Random Forest models on your computer"""
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from ingest import HERE, make_features

raw = pd.read_csv(os.path.join(HERE, "raw_history.csv"))
raw["time"] = pd.to_datetime(raw["time"], utc=True)
raw = raw.rename(columns={
    "temperature_2m": "temperature", "relative_humidity_2m": "humidity",
    "wind_speed_10m": "wind_speed", "wind_direction_10m": "wind_direction", "us_aqi": "aqi"})
df = make_features(raw)
best = pd.read_csv(os.path.join(HERE, "best_models.csv")).set_index("target")["model"]
out = os.path.join(HERE, "lime_charts")
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(42)

for target in ["aqi", "temperature", "precipitation", "humidity", "uv_index",
               "wind_speed", "wind_dir_sin", "wind_dir_cos"]:
    kind = best.get(target) if best.get(target) in ("ridge", "random_forest") else "random_forest"
    model = joblib.load(os.path.join(HERE, "models", f"{target}_{kind}.joblib"))
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1
    names = list(model.feature_names_in_)
    X = df[names].to_numpy(dtype=float)
    explainer = LimeTabularExplainer(X[:int(len(X) * 0.7)], feature_names=names,
                                     mode="regression", discretize_continuous=False,
                                     random_state=42)
    total = np.zeros(len(names))
    for i in rng.choice(np.arange(int(len(X) * 0.7), len(X)), 40, replace=False):
        result = explainer.explain_instance(
            X[i], lambda a: model.predict(pd.DataFrame(a, columns=names)),
            num_features=len(names), num_samples=1000)
        for j, weight in list(result.as_map().values())[-1]:
            total[j] += abs(weight) / 40
    top = np.argsort(total)[-10:]
    plt.figure(figsize=(9, 5))
    plt.barh([names[j] for j in top], total[top], color="#a78bfa")
    plt.title(f"{target}: most important clues (LIME, {kind} model)")
    plt.xlabel("average strength of effect")
    plt.tight_layout()
    plt.savefig(os.path.join(out, target + ".png"), dpi=100)
    plt.close()
    print("Explained:", target)
print("DONE! See the lime_charts folder")
