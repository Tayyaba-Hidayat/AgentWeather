"""Save the best models to the Hopsworks Model Registry (only if better)"""
import json
import os
import shutil

import hopsworks
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")

key = ""
with open(os.path.join(HERE, ".env"), encoding="utf-8-sig") as f:
    for line in f:
        if line.startswith("HOPSWORKS_API_KEY="):
            key = line.split("=", 1)[1].strip()

project = hopsworks.login(host="eu-west.cloud.hopsworks.ai",
                          api_key_value=key, engine="python")
mr = project.get_model_registry()


def register(name, algorithm, metric, value, filename):
    try:
        old = mr.get_models(name) or []
    except Exception as error:
        if "not found" not in str(error).lower():
            raise
        old = []
    scores = [m.training_metrics[metric] for m in old
              if m.training_metrics and metric in m.training_metrics]
    if scores and value >= min(scores):
        print(f"KEPT old {name}: {min(scores):.4f} is not worse than {value:.4f}")
        return

    folder = os.path.join(HERE, "registry", name)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    info = {"algorithm": algorithm, metric: value, "file": filename}
    if filename:
        shutil.copy(os.path.join(MODELS, filename), folder)
    if algorithm == "sarimax":
        from statsmodels.iolib.smpickle import load_pickle
        fitted = load_pickle(os.path.join(MODELS, filename))
        info.update(order=[2, 0, 0], seasonal_order=[0, 1, 1, 24],
                    params=[float(p) for p in fitted.params])
    with open(os.path.join(folder, "info.json"), "w") as f:
        json.dump(info, f)

    model = mr.python.create_model(
        name=name, metrics={metric: float(value)},
        description=f"{algorithm}: 24-hour-ahead forecast for Lahore")
    model.save(folder)
    print("SAVED", name, algorithm, round(value, 4))


files = {"ridge": "{t}_ridge.joblib", "random_forest": "{t}_random_forest.joblib",
         "sarimax": "{t}_sarimax.pkl", "lstm": "lstm.pt", "baseline": None}

results = pd.read_csv(os.path.join(HERE, "results.csv"))
val = results[results.split == "validation"].reset_index(drop=True)
best = val.loc[val.groupby("target")["RMSE"].idxmin(), ["target", "model", "RMSE"]]
best.to_csv(os.path.join(HERE, "best_models.csv"), index=False)
for row in best.itertuples():
    pattern = files[row.model]
    register(f"lahore_{row.target}", row.model, "rmse", float(row.RMSE),
             pattern.format(t=row.target) if pattern else None)

# rain probability: Random Forest had the best validation Brier score
with open(os.path.join(HERE, "rain_brier.txt")) as f:
    rain_brier = float(f.read())
register("lahore_rain_probability", "random_forest", "brier", rain_brier,
         "rain_random_forest.joblib")
print("\nDONE!")
