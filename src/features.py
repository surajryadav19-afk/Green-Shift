"""Turn raw data into one row per (planning time, target hour)."""
import holidays
import numpy as np
import pandas as pd

from src import config

FEATURES = [
    "wind_speed", "temperature", "dewpoint", "solar_radiation", "rain",
    "wind_day_mean", "solar_day_mean",
    "ci_same_hour", "ci_week_ago", "ci_last_3h", "ci_last_24h",
    "wind_share_24h", "coal_share_24h", "nuclear_share_24h",
    "hour_sin", "hour_cos", "year_sin", "year_cos",
    "weekday", "is_free_day", "lead",
]


def planning_times(first_day, last_day):
    """12:00 Berlin time on every day, converted to UTC."""
    days = pd.date_range(first_day, last_day, freq="D")
    local = (days + pd.Timedelta(hours=config.PLAN_HOUR)).tz_localize(config.TIMEZONE)
    return local.tz_convert("UTC")


def build_day(plan_time, grid, ci, weather, free_days):
    """Features for the 24 hours that follow one planning time.

    Only information available at `plan_time` may be used here.
    """
    hour = pd.Timedelta(hours=1)
    target = pd.date_range(plan_time, periods=config.HORIZON, freq="h")
    local = target.tz_convert(config.TIMEZONE)
    last_known = plan_time - config.DATA_DELAY_HOURS * hour
    past = ci.loc[:last_known]
    past_mix = grid.loc[:last_known].iloc[-24:]
    total = past_mix[list(config.EMISSION_FACTORS)].sum().sum()

    # Forecast issued at 00:00 UTC today, published several hours before noon.
    day = weather.loc[plan_time.normalize()].loc[target].copy()
    day["wind_day_mean"] = day["wind_speed"].mean()
    day["solar_day_mean"] = day["solar_radiation"].mean()

    # Same clock hour yesterday, or two days ago if not published yet.
    yesterday = target - 24 * hour
    usable = yesterday.where(yesterday <= last_known, target - 48 * hour)
    day["ci_same_hour"] = ci.loc[usable].values
    day["ci_week_ago"] = ci.loc[target - 168 * hour].values
    day["ci_last_3h"] = past.iloc[-3:].mean()
    day["ci_last_24h"] = past.iloc[-24:].mean()
    for source in ["wind", "coal", "nuclear"]:
        day[f"{source}_share_24h"] = past_mix[source].sum() / total

    day["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    day["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    day["year_sin"] = np.sin(2 * np.pi * local.dayofyear / 365.25)
    day["year_cos"] = np.cos(2 * np.pi * local.dayofyear / 365.25)
    day["weekday"] = local.dayofweek
    day["is_free_day"] = [int(t.dayofweek >= 5 or t.date() in free_days) for t in local]
    day["lead"] = range(config.HORIZON)

    day["plan_time"] = plan_time
    day["local_hour"] = local.hour
    day["actual"] = ci.reindex(target).values
    return day.rename_axis("time").reset_index()


def build_table(grid, ci, weather, first_day="2019-01-09", last_day=config.TEST_END):
    free_days = holidays.Germany(years=range(2019, 2023))
    rows = [build_day(t, grid, ci, weather, free_days)
            for t in planning_times(first_day, last_day)]
    return pd.concat(rows, ignore_index=True)


def split(table):
    """Chronological train / validation / test split by planning day."""
    day = table["plan_time"].dt.tz_convert(config.TIMEZONE).dt.strftime("%Y-%m-%d")
    # The last day of train and validation is dropped, because its 24-hour
    # window reaches into the next period.
    train = table[day < config.TRAIN_END]
    valid = table[(day > config.TRAIN_END) & (day < config.VALID_END)]
    test = table[(day > config.VALID_END) & (day <= config.TEST_END)]
    return train, valid, test
