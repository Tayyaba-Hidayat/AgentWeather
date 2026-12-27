"""Train SARIMAX and LSTM for a 24-hour-ahead forecast"""
import os

import hopsworks
import joblib
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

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
full = df.copy()
indexed = df.set_index("ts")
for t in targets:
    df["y_" + t] = df["ts"].add(86400).map(indexed[t])
df = df.dropna().reset_index(drop=True)

# time split 70/15/15, with a 24-row gap so targets do not overlap
n = len(df)
a, b = int(n * 0.70), int(n * 0.85)
train, val, test = df[:a - 24], df[a:b - 24], df[b:]

results = []
positions = {"validation": np.arange(a, b - 24), "test": np.arange(b, n)}


def score(target, model_name, split, y, p):
    results.append({"target": target, "model": model_name, "split": split,
                    "RMSE": mean_squared_error(y, p) ** 0.5,
                    "MAE": mean_absolute_error(y, p), "R2": r2_score(y, p)})


def sarimax_24h(train_series, full_series):
    """Fit on training data, then forecast 24 hours ahead from every hour"""
    fitted = SARIMAX(train_series, order=(2, 0, 0),
                     seasonal_order=(0, 1, 1, 24)).fit(disp=False, maxiter=50)
    res = fitted.apply(full_series)
    T = res.model.ssm["transition"]
    Z = res.model.ssm["design"]
    if T.ndim == 3:
        T, Z = T[:, :, 0], Z[:, :, 0]
    return fitted, (Z @ np.linalg.matrix_power(T, 24) @ res.filtered_state)[0]


for t in targets:
    print("SARIMAX:", t)
    series = full[t].to_numpy(dtype=float)
    fitted, pred = sarimax_24h(series[max(0, a - 24 - 2160):a - 24], series)
    for split, pos in positions.items():
        score(t, "sarimax", split, df["y_" + t].to_numpy()[pos], pred[pos])
    fitted.save(os.path.join(HERE, "models", f"{t}_sarimax.pkl"), remove_data=True)

# ---------- LSTM: reads the past 48 hours, predicts all targets ----------
print("LSTM training...")
torch.manual_seed(42)
inputs = ["temperature", "humidity", "precipitation", "wind_speed", "aqi",
          "uv_index", "wind_dir_sin", "wind_dir_cos", "pm2_5", "pm10",
          "hour_sin", "hour_cos"]
WINDOW = 48
X = df[inputs].to_numpy(dtype="float32")
Y = df[["y_" + t for t in targets]].to_numpy(dtype="float32")
x_mean, x_std = X[:a - 24].mean(0), X[:a - 24].std(0) + 1e-6
y_mean, y_std = Y[:a - 24].mean(0), Y[:a - 24].std(0) + 1e-6
Xs = torch.from_numpy((X - x_mean) / x_std)
Ys = torch.from_numpy((Y - y_mean) / y_std)


def windows(pos):
    return torch.stack([Xs[i - WINDOW + 1:i + 1] for i in pos])


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(len(inputs), 64, batch_first=True)
        self.drop = torch.nn.Dropout(0.2)
        self.out = torch.nn.Linear(64, len(targets))

    def forward(self, x):
        return self.out(self.drop(self.lstm(x)[0][:, -1]))


net = Net()
opt = torch.optim.Adam(net.parameters(), lr=0.001)
loss_fn = torch.nn.MSELoss()
train_pos = np.arange(WINDOW - 1, a - 24)
X_train, Y_train = windows(train_pos), Ys[train_pos]
X_val, Y_val = windows(positions["validation"]), Ys[positions["validation"]]
best, best_state, wait = float("inf"), None, 0
for epoch in range(30):
    net.train()
    for batch in torch.randperm(len(train_pos)).split(64):
        opt.zero_grad()
        loss_fn(net(X_train[batch]), Y_train[batch]).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        val_loss = loss_fn(net(X_val), Y_val).item()
    print("  epoch", epoch + 1, "validation loss", round(val_loss, 4))
    if val_loss < best:
        best, wait = val_loss, 0
        best_state = {k: v.clone() for k, v in net.state_dict().items()}
    else:
        wait += 1
        if wait == 5:
            break
net.load_state_dict(best_state)
net.eval()
for split, pos in positions.items():
    with torch.no_grad():
        pred = net(windows(pos)).numpy() * y_std + y_mean
    for j, t in enumerate(targets):
        score(t, "lstm", split, Y[pos, j], pred[:, j])
torch.save({"state": best_state, "inputs": inputs, "targets": targets,
            "window": WINDOW, "x_mean": x_mean, "x_std": x_std,
            "y_mean": y_mean, "y_std": y_std},
           os.path.join(HERE, "models", "lstm.pt"))

# ---------- compare all models ----------
old = pd.read_csv(os.path.join(HERE, "results.csv"))
old = old[~old.model.isin(["sarimax", "lstm"])]
table = pd.concat([old, pd.DataFrame(results)]).round(3)
table.to_csv(os.path.join(HERE, "results.csv"), index=False)
for split in ["validation", "test"]:
    print(f"\n{split.upper()} RMSE (lower is better)")
    print(table[table.split == split].pivot(
        index="target", columns="model", values="RMSE").to_string())
val_table = table[table.split == "validation"]
winners = val_table.loc[val_table.groupby("target")["RMSE"].idxmin(), ["target", "model", "RMSE"]]
winners.to_csv(os.path.join(HERE, "best_models.csv"), index=False)
print("\nBEST MODEL for each target (chosen on validation)")
print(winners.to_string(index=False))
