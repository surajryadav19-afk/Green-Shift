"""Evidence for the report: three serious errors in the source data.

A) One of the two German weather files is shifted by a full day.
B) From 29 June 2021, the grid values labelled 00:00 are wrong.
C) The grid file labels each hour by its END, not by its start.
"""
import numpy as np
import pandas as pd

from src import config
from src.data import BAD_MIDNIGHT_FROM, WEATHER_NAMES, carbon_intensity, load_grid, load_weather
from src.features import FEATURES, build_table, split
from src.models import make_boosting, scores

print("A) Weather file")
good = load_weather()
shifted = pd.read_csv(config.RAW / "de_weather_forecasts_SHIFTED.csv")
a = good["wind_speed"].values.reshape(-1, 96)
b = shifted.iloc[:, 1].values.reshape(-1, 96)
print("Rows labelled with the same day agree:   ", f"{np.isclose(a, b).mean():.1%}")
print("Shifted file vs the NEXT day's forecast: ", f"{np.isclose(a[1:], b[:-1]).mean():.1%}")

grid = load_grid()
for name, block in {"correct": a, "shifted": b}.items():
    first_day = pd.Series(block[:-1, :24].ravel(),
                          pd.date_range("2019-01-01", periods=1095 * 24, freq="h", tz="UTC"))
    r = first_day.corr(grid["wind"])
    print(f"Correlation of forecast wind with wind power, {name} file: {r:.2f}")

ci = carbon_intensity(grid)
bad = good.copy()
bad[WEATHER_NAMES] = shifted.iloc[:, 1:].values
for name, weather in {"correct": good, "shifted": bad}.items():
    train, valid, test = split(build_table(grid, ci, weather, last_day="2021-12-29"))
    history = pd.concat([train, valid])
    model = make_boosting(learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0)
    model.fit(history[FEATURES], history["actual"])
    print(f"Test MAE with the {name} file: {scores(test['actual'], model.predict(test[FEATURES]))['MAE']:.1f}")

print("\nB) Midnight values: average distance to the mean of 23:00 and 01:00 (gCO2eq/kWh)")
raw = carbon_intensity(load_grid(repair=False))
gap = (raw - (raw.shift(1) + raw.shift(-1)) / 2).abs()
gap = gap[gap.index.hour == 0]
print(f"Before 29 June 2021: {gap[gap.index < BAD_MIDNIGHT_FROM].mean():.1f}")
print(f"From 29 June 2021:   {gap[gap.index >= BAD_MIDNIGHT_FROM].mean():.1f}")

print("\nC) Hour labels: hours with the sun well above the horizon but no solar power")


def sun_height(time, lat, lon):
    """Approximate height of the sun above the horizon in degrees."""
    year = 2 * np.pi * (time.dayofyear - 81) / 365
    tilt = np.radians(23.44) * np.sin(year)
    clock_error = 9.87 * np.sin(2 * year) - 7.53 * np.cos(year) - 1.5 * np.sin(year)  # minutes
    solar_hour = time.hour + time.minute / 60 + lon / 15 + clock_error / 60
    turn, lat = np.radians(15 * (solar_hour - 12)), np.radians(lat)
    return np.degrees(np.arcsin(np.sin(lat) * np.sin(tilt)
                                + np.cos(lat) * np.cos(tilt) * np.cos(turn)))


labels = load_grid(repair=False)
for name, shift in {"START": 0, "END": -1}.items():
    start = labels.index + pd.Timedelta(hours=shift)
    stop = start + pd.Timedelta(hours=1)
    highest = np.max([sun_height(t, 51, lon) for t in (start, stop) for lon in (6, 15)], axis=0)
    print(f"If labels mean the {name} of the hour: {((highest > 8) & (labels['solar'] < 40)).sum()}")
