"""Load and check the raw data."""
import pandas as pd

from src import config

WEATHER_NAMES = ["wind_speed", "temperature", "dewpoint", "solar_radiation", "rain"]


# From this day on, the row labelled 00:00 in the source file has a wrong value.
# It fits the following midnight, not its own neighbours.
BAD_MIDNIGHT_FROM = pd.Timestamp("2021-06-29", tz="UTC")


def repair_midnight(grid, start=BAD_MIDNIGHT_FROM):
    """Replace wrong 00:00 rows by the mean of 23:00 and 01:00 (source labels)."""
    fixed = grid.astype(float)
    neighbours = (fixed.shift(1) + fixed.shift(-1)) / 2
    wrong = (fixed.index.hour == 0) & (fixed.index >= start)
    fixed.loc[wrong] = neighbours.loc[wrong]
    return fixed


def load_grid(path=config.RAW / "de_generation_2019_2021.csv", repair=True):
    """Hourly German electricity generation by source.

    The index is the START of each hour in UTC. The source file labels hours by
    their END: only then does solar power match sunrise and sunset (see
    check_data_errors.py). So all labels are moved back by one hour at the end.
    """
    grid = pd.read_csv(path, index_col=0)
    grid["time"] = pd.to_datetime(grid.pop("UTC time"), utc=True)
    grid = grid.set_index("time")

    if not grid.index.is_monotonic_increasing or grid.index.has_duplicates:
        raise ValueError("Grid data has unsorted or duplicate hours")
    if (grid.index.to_series().diff().dropna() != pd.Timedelta(hours=1)).any():
        raise ValueError("Grid data has missing hours")
    if grid.isna().any().any():
        raise ValueError("Grid data has missing values")
    if repair:
        grid = repair_midnight(grid)
        grid.index = grid.index - pd.Timedelta(hours=1)
    return grid


def carbon_intensity(grid):
    """Average emissions of the electricity mix, in gCO2eq per kWh.

    Each source is weighted by how much it generates. The raw values are sums
    of four 15-minute readings, but that factor of 4 cancels out here.
    """
    factors = pd.Series(config.EMISSION_FACTORS)
    generation = grid[factors.index]
    return (generation * factors).sum(axis=1) / generation.sum(axis=1)


def load_weather(path=config.RAW / "de_weather_forecasts_96h.csv"):
    """Weather forecasts, indexed by (issue time, target time).

    The file holds one block of 96 hourly rows per day. Each block is the
    forecast issued at 00:00 UTC, so the same target hour appears in up to
    four blocks. Keeping the issue time is what prevents data leakage.
    """
    raw = pd.read_csv(path)
    raw.columns = ["time"] + WEATHER_NAMES
    raw["time"] = pd.to_datetime(raw["time"], utc=True)
    if len(raw) % 96:
        raise ValueError("Weather file is not made of 96-hour blocks")
    # Every day has one block, in order. Build the labels from the position and
    # compare: exactly one block (5 Dec 2021) is wrongly labelled 4 Dec.
    block, lead = raw.index // 96, raw.index % 96
    issued = raw["time"].iloc[0] + pd.to_timedelta(block, unit="D")
    expected = issued + pd.to_timedelta(lead, unit="h")
    wrong_days = set(issued[raw["time"].values != expected.values].strftime("%Y-%m-%d"))
    if not wrong_days <= {"2021-12-05"}:
        raise ValueError(f"Unexpected weather labels for {sorted(wrong_days)}")
    raw["issued"], raw["time"] = issued, expected
    return raw.set_index(["issued", "time"])
