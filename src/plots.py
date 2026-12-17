"""Charts for the report. Called at the end of run_pipeline.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.scheduler import greenest_plan, plug_in_plan

BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#b5b4ad", "#191919"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c3c2b7", "text.color": INK, "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.titlelocation": "left",
    "axes.titleweight": "bold", "axes.axisbelow": True, "grid.color": "#e1e0d9",
})

LABELS = {
    "wind_speed": "Wind speed forecast", "solar_radiation": "Solar radiation forecast",
    "ci_same_hour": "Carbon intensity, same hour yesterday", "ci_last_3h": "Carbon intensity, last 3 h",
    "ci_last_24h": "Carbon intensity, last 24 h", "ci_week_ago": "Carbon intensity, a week ago",
    "wind_day_mean": "Average wind, whole horizon", "solar_day_mean": "Average solar, whole horizon",
    "temperature": "Temperature forecast", "dewpoint": "Dew point forecast", "rain": "Rain forecast",
    "hour_sin": "Hour of day (sine)", "hour_cos": "Hour of day (cosine)", "year_sin": "Time of year (sine)",
    "year_cos": "Time of year (cosine)", "weekday": "Weekday", "is_free_day": "Weekend or holiday",
    "wind_share_24h": "Wind share, last 24 h", "coal_share_24h": "Coal share, last 24 h",
    "nuclear_share_24h": "Nuclear share, last 24 h", "lead": "Hours ahead",
}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(config.FIGURES / name, dpi=200, facecolor="white")
    plt.close(fig)


def daily_profile(ci):
    """Average carbon intensity per clock hour, all years."""
    local_hour = ci.index.tz_convert(config.TIMEZONE).hour
    profile = ci.groupby(local_hour).mean()
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    ax.axvspan(22, 23.5, color="#f0efec"); ax.axvspan(-0.5, 5.5, color="#f0efec")
    ax.plot(profile.index, profile.values, color=BLUE, lw=2)
    for hour, offset in ((int(profile.idxmin()), -17), (int(profile.idxmax()), 9)):
        ax.plot(hour, profile[hour], "o", color=BLUE, ms=7)
        ax.annotate(f"{hour}:00: {profile[hour]:.0f} g", (hour, profile[hour]),
                    xytext=(0, offset), textcoords="offset points", ha="center")
    ax.set(xlim=(-0.5, 23.5), ylim=(250, 400), xticks=range(0, 24, 3),
           xlabel="Hour of day, Berlin time (grey = usual night charging)", ylabel="gCO2eq per kWh")
    ax.grid(axis="y")
    save(fig, "daily_profile.png")


def example_day(test):
    """The test day whose saving is closest to the middle of all days."""
    savings = {}
    for plan_time, day in test.groupby("plan_time"):
        usual, green = plans_for(day)
        savings[plan_time] = 1 - (green * day["actual"]).sum() / (usual * day["actual"]).sum()
    ordered = sorted(savings, key=savings.get)
    day = test[test["plan_time"] == ordered[len(ordered) // 2]]
    usual, green = plans_for(day)

    x = np.arange(len(day))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.3, 4.2), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 2]})
    top.plot(x, day["actual"], color=BLUE, lw=2, label="Actual")
    top.plot(x, day["forecast"], color=ORANGE, lw=2, ls="--", label="Forecast made at 12:00")
    top.set(ylabel="gCO2eq per kWh", title=day["plan_time"].iloc[0].strftime("Plan made on %d %B %Y"))
    top.set_ylim(0); top.legend(frameon=False, loc="lower right", ncol=2); top.grid(axis="y")
    bottom.bar(x - 0.2, usual, 0.38, color=GREY, label="Plug in at 22:00")
    bottom.bar(x + 0.2, green, 0.38, color=AQUA, label="GreenShift plan")
    bottom.set(ylabel="kWh charged", xlabel="Hour of day, Berlin time", ylim=(0, 175))
    bottom.set_xticks(x[::2], day["local_hour"].iloc[::2])
    bottom.legend(frameon=False, loc="upper right", ncol=2); bottom.grid(axis="y")
    save(fig, "example_day.png")


def plans_for(day):
    energy, power = config.DAILY_ENERGY_KWH, config.MAX_POWER_KW
    usual = plug_in_plan(day["local_hour"], config.SHIFT_END_HOUR, energy, power)
    green = greenest_plan(day["forecast"], np.ones(len(day), bool), energy, power)
    return usual, green


def savings_chart(results, winner):
    """CO2 saving against usual practice, for both charging situations."""
    keep = ["Same hour yesterday", "Monthly average", winner, "Perfect forecast"]
    titles = {"night_only": "Charging only 22:00-06:00", "flexible": "Charging at any hour"}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True, sharex=True)
    for ax, (key, title) in zip(axes, titles.items()):
        data = results[key][1].set_index("strategy").loc[keep[::-1]]
        colors = [BLUE if name == winner else GREY for name in data.index]
        ax.barh(range(len(data)), data["saving_%"], 0.55, color=colors)
        errors = [data["saving_%"] - data["low"], data["high"] - data["saving_%"]]
        ax.errorbar(data["saving_%"], range(len(data)), xerr=errors, fmt="none", ecolor=INK, lw=1, capsize=3)
        for i, (value, high) in enumerate(zip(data["saving_%"], data["high"])):
            ax.text(max(high, 0) + 0.8, i, f"{value:.1f}%", va="center")
        ax.set_yticks(range(len(data)), data.index); ax.set_title(title, fontsize=10)
        ax.set_xlabel("CO$_2$ saved (%)"); ax.grid(axis="x")
    axes[0].set_xlim(min(0, axes[0].get_xlim()[0]), max(r[1]["high"].max() for r in results.values()) + 10)
    save(fig, "co2_savings.png")


def importance_chart(importance):
    top = importance.head(8)[::-1]
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    ax.barh([LABELS[name] for name in top.index], top.values, 0.6, color=BLUE)
    for i, value in enumerate(top.values):
        ax.text(value + 0.2, i, f"{value:.1f}", va="center")
    ax.set_xlim(0, top.max() * 1.1)
    ax.set_xlabel("Error increase when shuffled (gCO2eq per kWh)"); ax.grid(axis="x")
    save(fig, "feature_importance.png")


def make_all(ci, test, winner, results, importance):
    daily_profile(ci[:config.VALID_END])
    example_day(test)
    savings_chart(results, winner)
    importance_chart(importance)
