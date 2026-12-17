"""Run the whole project: data -> features -> models -> results -> figures."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src import config, evaluate, plots
from src.data import carbon_intensity, load_grid, load_weather
from src.features import FEATURES, build_table, split
from src.models import hourly_profile, predict_profile, refit_best, scores, tune


GROUPS = {
    "Weather forecast": ["wind_speed", "temperature", "dewpoint", "solar_radiation", "rain",
                         "wind_day_mean", "solar_day_mean"],
    "Recent carbon intensity": ["ci_same_hour", "ci_week_ago", "ci_last_3h", "ci_last_24h"],
    "Recent energy mix": ["wind_share_24h", "coal_share_24h", "nuclear_share_24h"],
    "Calendar and lead time": ["hour_sin", "hour_cos", "year_sin", "year_cos", "weekday",
                               "is_free_day", "lead"],
}


def group_importance(model, test, repeats=10):
    """Shuffle all features of one group together.

    Related features can replace each other, so shuffling them one by one
    makes each of them look less important than the group really is.
    """
    rng = np.random.default_rng(config.RANDOM_STATE)
    base = scores(test["actual"], model.predict(test[FEATURES]))["MAE"]
    result = {}
    for name, columns in GROUPS.items():
        increases = []
        for _ in range(repeats):
            shuffled = test[FEATURES].copy()
            shuffled[columns] = shuffled[columns].values[rng.permutation(len(test))]
            increases.append(scores(test["actual"], model.predict(shuffled))["MAE"] - base)
        result[name] = np.mean(increases)
    return pd.Series(result).sort_values(ascending=False)


def main():
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    config.MODEL_FILE.parent.mkdir(exist_ok=True)

    print("1/5 Loading data")
    grid = load_grid()
    ci = carbon_intensity(grid)
    weather = load_weather()

    print("2/5 Building features")
    table = build_table(grid, ci, weather)
    train, valid, test = split(table)
    test = test.copy()
    print(f"    planning days: train {len(train)//24}, validation {len(valid)//24}, test {len(test)//24}")

    print("3/5 Tuning on the validation period")
    tuning = tune(train, valid)
    tuning.to_csv(config.RESULTS / "tuning.csv", index=False)
    winner = tuning.iloc[0]["model"]
    print(f"    best on validation: {winner} {tuning.iloc[0]['params']}")

    print("4/5 Testing")
    history = pd.concat([train, valid])
    fitted = refit_best(tuning, train, valid)
    forecasts = {"Same hour yesterday": test["ci_same_hour"],
                 "Monthly average": predict_profile(hourly_profile(history), test)}
    for name, model in fitted.items():
        forecasts[name] = pd.Series(model.predict(test[FEATURES]), index=test.index)
    accuracy = pd.DataFrame({k: scores(test["actual"], v) for k, v in forecasts.items()}).T
    accuracy.to_csv(config.RESULTS / "forecast_accuracy.csv", index_label="model")
    print(accuracy.round(2).to_string())

    results = {}
    for label, hours in {"flexible": range(24), "night_only": config.NIGHT_HOURS}.items():
        daily = evaluate.replay(test, forecasts, hours)
        table_out = evaluate.summary(daily)
        daily.to_csv(config.RESULTS / f"daily_{label}.csv")
        table_out.to_csv(config.RESULTS / f"co2_{label}.csv", index=False)
        results[label] = (daily, table_out)
        print(f"\n{label}\n{table_out.round(2).to_string(index=False)}")

    print("5/5 Figures and saved model")
    importance = permutation_importance(
        fitted[winner], test[FEATURES], test["actual"], n_repeats=10,
        scoring="neg_mean_absolute_error", random_state=config.RANDOM_STATE)
    importance = pd.Series(importance.importances_mean, FEATURES).sort_values(ascending=False)
    importance.to_csv(config.RESULTS / "feature_importance.csv", header=["MAE_increase"])

    joblib.dump(fitted[winner], config.MODEL_FILE, compress=3)
    test["forecast"] = forecasts[winner]
    test[["plan_time", "time", "local_hour", "actual", "forecast"]].to_csv(
        config.RESULTS / "test_predictions.csv", index=False)
    flexible, night = results["flexible"][0], results["night_only"][0]
    hypotheses = evaluate.check_hypotheses(test, forecasts, flexible, night, winner)
    hypotheses.to_csv(config.RESULTS / "hypotheses.csv", index=False)
    print(hypotheses.round(2).to_string(index=False))

    groups = group_importance(fitted[winner], test)
    groups.to_csv(config.RESULTS / "group_importance.csv", header=["MAE_increase"])
    print(groups.round(1).to_string())

    blocks = {}
    for block in [1, 7, 14, 28]:
        samples = evaluate.bootstrap_saving(flexible, winner, block=block)
        blocks[f"{block} days"] = evaluate.interval(samples).round(1).tolist()
    chargers = {}
    for kw in [4, 6, 12]:
        daily = evaluate.replay(test, {winner: forecasts[winner]}, power=20 * kw)
        chargers[f"{kw} kW"] = round(evaluate.saving_percent(daily, winner), 1)
    month = test["time"].dt.tz_convert(config.TIMEZONE).dt.strftime("%Y-%m")
    error = test["forecast"] - test["actual"]
    (config.RESULTS / "summary.json").write_text(json.dumps({
        "winner": winner,
        "test_days": len(test) // 24,
        "interval_by_bootstrap_block_length": blocks,
        "saving_by_charger_power_%": chargers,
        "mae_by_month": error.abs().groupby(month).mean().round(1).to_dict(),
        "bias_by_month": error.groupby(month).mean().round(1).to_dict(),
    }, indent=2))
    plots.make_all(ci, test, winner, results, importance)
    print("Done. See the results/ folder.")


if __name__ == "__main__":
    main()
