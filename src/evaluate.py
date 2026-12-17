"""Replay the test period and measure how much CO2 each strategy causes."""
import numpy as np
import pandas as pd

from src import config
from src.scheduler import emissions_kg, greenest_plan, plug_in_plan


def replay(test, forecasts, allowed_hours=range(24), energy=config.DAILY_ENERGY_KWH,
           power=config.MAX_POWER_KW):
    """One row per day, one column per strategy, values in kg CO2eq.

    Plans are made with the forecast, but are always scored with the ACTUAL
    carbon intensity. "Perfect forecast" plans with the actual values and is
    the best result that any forecast could reach.
    """
    days = []
    for plan_time, day in test.groupby("plan_time"):
        actual = day["actual"].values
        allowed = day["local_hour"].isin(list(allowed_hours)).values
        usual = plug_in_plan(day["local_hour"], config.SHIFT_END_HOUR, energy, power)
        row = {"plan_time": plan_time, "Plug in at 22:00": emissions_kg(usual, actual)}
        for name, forecast in forecasts.items():
            plan = greenest_plan(forecast.loc[day.index], allowed, energy, power)
            row[name] = emissions_kg(plan, actual)
        best = greenest_plan(actual, allowed, energy, power)
        row["Perfect forecast"] = emissions_kg(best, actual)
        days.append(row)
    return pd.DataFrame(days).set_index("plan_time")


def saving_percent(daily, strategy, baseline="Plug in at 22:00"):
    return 100 * (1 - daily[strategy].sum() / daily[baseline].sum())


def resample_days(n_days, block=7, n=5000):
    """Circular block bootstrap: n resampled versions of the test period.

    Weather lasts for several days, so neighbouring days are not independent.
    Drawing blocks of consecutive days keeps this link. Blocks may start on any
    day and wrap around at the end, so every day is equally likely to be drawn
    and every version has exactly n_days days.
    """
    rng = np.random.default_rng(config.RANDOM_STATE)
    n_blocks = int(np.ceil(n_days / block))
    starts = rng.integers(0, n_days, size=(n, n_blocks, 1))
    days = (starts + np.arange(block)) % n_days
    return days.reshape(n, -1)[:, :n_days]


def interval(samples):
    """95% percentile interval."""
    return np.percentile(samples, [2.5, 97.5])


def bootstrap_saving(daily, strategy, baseline="Plug in at 22:00", block=7):
    """Resampled savings in percent. Both strategies use the same days."""
    days = resample_days(len(daily), block)
    new = daily[strategy].values[days].sum(axis=1)
    old = daily[baseline].values[days].sum(axis=1)
    return 100 * (1 - new / old)


def check_hypotheses(test, forecasts, flexible, night, winner):
    """Estimate and 95% interval for H1 to H3. Supported if above zero."""
    errors = pd.DataFrame({name: (values - test["actual"]).abs().groupby(test["plan_time"]).mean()
                           for name, values in forecasts.items()})
    days = resample_days(len(errors))
    gain = (errors["Same hour yesterday"] - errors[winner]).values
    rule = "Monthly average"
    points = bootstrap_saving(flexible, winner) - bootstrap_saving(flexible, rule)
    flexibility = bootstrap_saving(flexible, winner) - bootstrap_saving(night, winner)
    rows = [
        ("H1", "Error reduction vs same hour yesterday (g/kWh)", gain.mean(), gain[days].mean(axis=1)),
        ("H2", "Relative CO2 reduction vs monthly timetable (%)",
         saving_percent(flexible, winner, rule), bootstrap_saving(flexible, winner, rule)),
        ("H2", "Extra saving vs monthly timetable (percentage points)",
         saving_percent(flexible, winner) - saving_percent(flexible, rule), points),
        ("H3", "Extra saving of any-hour vs night-only charging (percentage points)",
         saving_percent(flexible, winner) - saving_percent(night, winner), flexibility),
    ]
    return pd.DataFrame([{"hypothesis": h, "measure": m, "estimate": e,
                          "low": interval(s)[0], "high": interval(s)[1]} for h, m, e, s in rows])


def summary(daily):
    rows = []
    for name in daily.columns:
        low, high = interval(bootstrap_saving(daily, name))
        rows.append({"strategy": name, "kg_per_day": daily[name].mean(),
                     "saving_%": saving_percent(daily, name), "low": low, "high": high,
                     "days_worse_than_usual": int((daily[name] > daily["Plug in at 22:00"] + 1e-9).sum())})
    return pd.DataFrame(rows)
