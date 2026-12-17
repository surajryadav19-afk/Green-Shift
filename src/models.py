"""Forecast models, from simple to more complex."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.features import FEATURES


def make_ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def make_forest(**params):
    return RandomForestRegressor(n_estimators=150, n_jobs=-1,
                                 random_state=config.RANDOM_STATE, **params)


def make_boosting(**params):
    return HistGradientBoostingRegressor(max_iter=300, early_stopping=False,
                                         random_state=config.RANDOM_STATE, **params)


CANDIDATES = {
    "Ridge regression": (make_ridge, {"alpha": [1, 10, 100]}),
    "Random forest": (make_forest, {"min_samples_leaf": [3, 10], "max_features": [0.4, 0.8]}),
    "Gradient boosting": (make_boosting, {"learning_rate": [0.03, 0.08],
                                          "max_leaf_nodes": [15, 31],
                                          "l2_regularization": [1.0]}),
}


def scores(actual, predicted):
    return {"MAE": mean_absolute_error(actual, predicted),
            "RMSE": root_mean_squared_error(actual, predicted),
            "MAPE_%": float(((actual - predicted).abs() / actual).mean() * 100)}


def tune(train, valid):
    """Try every setting on the validation period. The test set is not used."""
    rows = []
    for name, (make, grid) in CANDIDATES.items():
        for params in ParameterGrid(grid):
            model = make(**params).fit(train[FEATURES], train["actual"])
            error = scores(valid["actual"], model.predict(valid[FEATURES]))
            rows.append({"model": name, "params": params, **error})
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)


def refit_best(tuning, train, valid):
    """Refit the best setting of each model on train + validation."""
    both = pd.concat([train, valid])
    fitted = {}
    for name, (make, _) in CANDIDATES.items():
        params = tuning[tuning["model"] == name].iloc[0]["params"]
        fitted[name] = make(**params).fit(both[FEATURES], both["actual"])
    return fitted


def hourly_profile(history):
    """Baseline: average carbon intensity for each month and clock hour."""
    month = history["time"].dt.tz_convert(config.TIMEZONE).dt.month
    return history.groupby([month.rename("month"), "local_hour"])["actual"].mean()


def predict_profile(profile, table):
    month = table["time"].dt.tz_convert(config.TIMEZONE).dt.month
    keys = pd.MultiIndex.from_arrays([month, table["local_hour"]])
    return pd.Series(profile.reindex(keys).values, index=table.index)
