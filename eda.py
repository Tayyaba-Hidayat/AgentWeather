"""Make EDA charts for the six metrics from raw_history.csv"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eda_charts")
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(os.path.join(HERE, "raw_history.csv"))
df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert("Asia/Karachi")
df = df.set_index("time")

metrics = {
    "aqi": "us_aqi", "temperature": "temperature_2m",
    "precipitation": "precipitation", "humidity": "relative_humidity_2m",
    "uv_index": "uv_index", "wind_speed": "wind_speed_10m",
    "wind_direction": "wind_direction_10m"}

for name, col in metrics.items():
    s = df[col]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    ax[0, 0].plot(s.resample("D").mean())
    ax[0, 0].set_title("Daily average")
    ax[0, 0].tick_params(axis="x", rotation=30)
    s.hist(bins=40, ax=ax[0, 1])
    ax[0, 1].set_title("How often each value happens")
    s.groupby(s.index.hour).mean().plot(kind="bar", ax=ax[1, 0])
    ax[1, 0].set_title("Average by hour")
    s.groupby(s.index.month).mean().plot(kind="bar", ax=ax[1, 1])
    ax[1, 1].set_title("Average by month")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=100)
    plt.close(fig)

# which metrics move together
data = df[list(metrics.values())]
data.columns = list(metrics.keys())
corr = data.drop(columns="wind_direction").corr()
fig, ax = plt.subplots(figsize=(8, 7))
image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
fig.colorbar(image)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "correlation.png"), dpi=100)

summary = data.describe().round(2)
summary.to_csv(os.path.join(OUT, "summary.csv"))
print(summary.T.to_string())
print("\nHours with rain:", int((data["precipitation"] > 0).sum()), "of", len(data))
print("Charts saved in the eda_charts folder")
