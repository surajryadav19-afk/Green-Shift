"""Robustness check: does the result hold if electricity imports are included?

Our carbon intensity covers electricity generated in Germany. Wiesner et al.
(2021) published a series for 2020 that also includes imports. This script
plans with our series and scores with theirs. It uses actual values, not
forecasts, because 2020 belongs to the training period.
Needs an internet connection. The file is not copied into this repository.
"""
import pandas as pd

from src import config
from src.data import carbon_intensity, load_grid
from src.evaluate import replay, saving_percent
from src.features import planning_times

URL = "https://raw.githubusercontent.com/dos-group/lets-wait-awhile/master/data/ger_ci.csv"

ours = carbon_intensity(load_grid())
theirs = pd.read_csv(URL, index_col=0, parse_dates=True)["Carbon Intensity"]
theirs = theirs.tz_localize("UTC").resample("h").mean()

rows = []
for plan_time in planning_times("2020-01-01", "2020-12-30"):
    time = pd.date_range(plan_time, periods=24, freq="h")
    rows.append(pd.DataFrame({"plan_time": plan_time, "ours": ours.loc[time].values,
                              "actual": theirs.loc[time].values,
                              "local_hour": time.tz_convert(config.TIMEZONE).hour}))
table = pd.concat(rows, ignore_index=True)

print(f"Days: {table['plan_time'].nunique()}")
print(f"Correlation of the two series: {table['ours'].corr(table['actual']):.2f}")
print(f"Average: ours {table['ours'].mean():.0f}, with imports {table['actual'].mean():.0f} g/kWh")
for label, hours in {"any hour": range(24), "night only": config.NIGHT_HOURS}.items():
    daily = replay(table, {"Plan without imports": table["ours"]}, hours)
    print(f"{label}: planned without imports {saving_percent(daily, 'Plan without imports'):.1f}%, "
          f"best possible with imports {saving_percent(daily, 'Perfect forecast'):.1f}%")
