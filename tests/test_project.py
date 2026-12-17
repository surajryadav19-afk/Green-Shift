"""Run with:  pytest"""
from itertools import permutations

import holidays
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import carbon_intensity, load_grid, load_weather, repair_midnight
from src.evaluate import replay, resample_days, saving_percent
from src.features import FEATURES, build_day, build_table, planning_times, split
from src.scheduler import emissions_kg, fill_in_order, greenest_plan, plug_in_plan


@pytest.fixture(scope="module")
def raw():
    grid = load_grid()
    return grid, carbon_intensity(grid), load_weather()


def test_carbon_intensity_matches_published_values():
    grid = load_grid(repair=False)
    assert (carbon_intensity(grid) - grid["carbon_intensity"]).abs().max() < 0.01


def test_midnight_error_exists_and_is_repaired():
    def jump(grid):
        ci = carbon_intensity(grid)
        size = (ci - (ci.shift(1) + ci.shift(-1)) / 2).abs()
        return size[ci.index.hour == 0]
    original = load_grid(repair=False)
    before, after = jump(original), jump(repair_midnight(original))
    assert before[:"2021-06-28"].mean() < 5 < 40 < before["2021-06-29":].mean()
    assert after["2021-06-29":].max() < 5


def test_hours_are_labelled_by_their_start(raw):
    """In June the sun is down everywhere in Germany from 20:00 to 02:00 UTC."""
    solar = raw[0]["solar"]
    june = solar[solar.index.month == 6]
    by_hour = june.groupby(june.index.hour).mean()
    assert by_hour.loc[[20, 21, 22, 23, 0, 1]].max() < 5
    assert by_hour.idxmax() in (10, 11)


def test_bootstrap_uses_every_day_equally_and_keeps_blocks():
    days = resample_days(183, block=7, n=4000)
    assert days.shape == (4000, 183)
    counts = np.bincount(days.ravel(), minlength=183)
    assert counts.min() > 0.9 * counts.mean() and counts.max() < 1.1 * counts.mean()
    assert ((days[:, 1:7] - days[:, :6]) % 183 == 1).all()


def test_mislabelled_weather_day_is_repaired(raw):
    weather = raw[2]
    issued = weather.index.get_level_values("issued").unique()
    assert pd.Timestamp("2021-12-05", tz="UTC") in issued
    assert not weather.index.has_duplicates


def test_features_do_not_use_the_future(raw):
    """Change everything after the planning time: features must stay the same."""
    grid, ci, weather = raw
    plan_time = planning_times("2021-08-10", "2021-08-10")[0]
    free = holidays.Germany(years=2021)
    before = build_day(plan_time, grid, ci, weather, free)[FEATURES]

    cutoff = plan_time - pd.Timedelta(hours=config.DATA_DELAY_HOURS)
    grid2, ci2, weather2 = grid.astype(float), ci.copy(), weather.copy()
    grid2.loc[grid2.index > cutoff] = 999.0
    ci2[ci2.index > cutoff] = 999.0
    weather2.loc[weather2.index.get_level_values("issued") > plan_time] = 999.0
    after = build_day(plan_time, grid2, ci2, weather2, free)[FEATURES]
    pd.testing.assert_frame_equal(before, after)


def test_split_is_chronological(raw):
    table = build_table(*raw, first_day="2020-12-25", last_day="2021-07-05")
    train, valid, test = split(table)
    assert train["time"].max() < valid["plan_time"].min()
    assert valid["time"].max() < test["plan_time"].min()


def test_clock_change_days_still_have_24_hours(raw):
    for day in ["2021-03-27", "2021-10-30"]:
        table = build_table(*raw, first_day=day, last_day=day)
        assert len(table) == 24 and table["time"].is_unique


def test_plan_respects_energy_power_and_allowed_hours():
    allowed = np.array([True, False, True, True])
    plan = greenest_plan([300, 100, 200, 400], allowed, energy_kwh=150, max_power_kw=100)
    assert plan.tolist() == [50, 0, 100, 0]


def test_greedy_plan_is_optimal():
    """Compare with trying every possible order of hours."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        ci = rng.uniform(100, 500, 6)
        plan = greenest_plan(ci, np.ones(6, bool), 250, 100)
        best = min(emissions_kg(fill_in_order(order, 250, 100, 6), ci)
                   for order in permutations(range(6)))
        assert emissions_kg(plan, ci) == pytest.approx(best)


def test_impossible_plan_raises_an_error():
    with pytest.raises(ValueError):
        greenest_plan([300, 200], [True, False], energy_kwh=150, max_power_kw=100)


def test_usual_practice_starts_at_22():
    hours = [(12 + i) % 24 for i in range(24)]
    plan = plug_in_plan(hours, 22, 600, 120)
    assert [hours[i] for i in np.flatnonzero(plan)] == [22, 23, 0, 1, 2]


def test_perfect_forecast_is_never_beaten(raw):
    table = build_table(*raw, first_day="2021-07-01", last_day="2021-07-14")
    daily = replay(table, {"Yesterday": table["ci_same_hour"]})
    assert (daily["Perfect forecast"] <= daily.min(axis=1) + 1e-9).all()
    assert saving_percent(daily, "Perfect forecast") > 0
