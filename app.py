"""GreenShift app.  Start with:  streamlit run app.py"""
import altair as alt
import holidays
import joblib
import pandas as pd
import streamlit as st

from src import config
from src.data import carbon_intensity, load_grid, load_weather
from src.features import FEATURES, build_day, planning_times
from src.scheduler import emissions_kg, greenest_plan, plug_in_plan

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b5b4ad"

st.set_page_config(page_title="GreenShift", page_icon="🔋", layout="wide")


@st.cache_data
def load_data():
    grid = load_grid()
    return grid, carbon_intensity(grid), load_weather()


@st.cache_resource
def load_model():
    return joblib.load(config.MODEL_FILE)


if not config.MODEL_FILE.exists():
    st.error("No trained model found. Run `python run_pipeline.py` first.")
    st.stop()

grid, ci, weather = load_data()
model = load_model()

# ---------- Inputs ----------
st.sidebar.header("Your warehouse")
trucks = st.sidebar.number_input("Electric forklifts", 1, 200, 20)
kwh_each = st.sidebar.number_input("Energy per forklift and day (kWh)", 1, 100, 30)
charger_kw = st.sidebar.number_input("Power per charger (kW)", 1, 50, 6)
mode = st.sidebar.radio("When can batteries charge?",
                        ["Any hour (spare batteries)", "Only 22:00-06:00"])
day = st.sidebar.date_input("Planning day", pd.Timestamp("2021-08-10"),
                            min_value=pd.Timestamp("2021-07-01"),
                            max_value=pd.Timestamp(config.TEST_END))
st.sidebar.caption("Demo days come from July to December 2021. "
                   "The model never saw this period during training.")

# ---------- Forecast and plan ----------
plan_time = planning_times(day, day)[0]
table = build_day(plan_time, grid, ci, weather, holidays.Germany(years=[2021, 2022]))
table["forecast"] = model.predict(table[FEATURES])

energy, power = trucks * kwh_each, trucks * charger_kw
allowed = (table["local_hour"].isin(config.NIGHT_HOURS) if mode.startswith("Only")
           else pd.Series(True, index=table.index))

st.title("🔋 GreenShift")
st.write("Charge electric forklifts when German electricity is cleanest.")

try:
    table["plan"] = greenest_plan(table["forecast"], allowed, energy, power)
    table["usual"] = plug_in_plan(table["local_hour"], config.SHIFT_END_HOUR, energy, power)
except ValueError:
    st.error("The chargers are too weak to deliver this much energy in the allowed "
             "hours. Add charger power or allow more hours.")
    st.stop()

expected_usual = emissions_kg(table["usual"], table["forecast"])
expected_plan = emissions_kg(table["plan"], table["forecast"])
chosen = table[table["plan"] > 0].sort_values("time")
hours = [f"{h:02d}:00" + (" tomorrow" if lead + config.PLAN_HOUR >= 24 else "")
         for h, lead in zip(chosen["local_hour"], chosen["lead"])]

one, two, three = st.columns(3)
one.metric("Energy to charge", f"{energy:,.0f} kWh")
two.metric("CO₂ with plan", f"{expected_plan:,.0f} kg")
three.metric("Saving vs 22:00",
             f"{expected_usual - expected_plan:,.0f} kg",
             f"{100 * (1 - expected_plan / expected_usual):.0f}% less CO₂")
st.success("**Charge at:** " + ", ".join(hours))

# ---------- Charts ----------
show_actual = st.toggle("Show what really happened")
table["clock"] = table["time"].dt.tz_convert(config.TIMEZONE).dt.strftime("%H:%M")
# When summer time ends, 02:00 exists twice. Mark the second one.
table.loc[table["clock"].duplicated(), "clock"] += " (2nd)"
order = table["clock"].tolist()
axis = alt.X("clock:N", sort=order, title="Berlin time", axis=alt.Axis(labelAngle=0))


def long(columns, value):
    renamed = table.rename(columns=columns)
    return renamed.melt("clock", list(columns.values()), "Series", value)


lines = {"forecast": "Forecast"} | ({"actual": "Actual"} if show_actual else {})
st.subheader("How clean will the electricity be?")
st.altair_chart(alt.Chart(long(lines, "gCO2eq per kWh")).mark_line(point=True, strokeWidth=2).encode(
    axis, alt.Y("gCO2eq per kWh:Q"),
    alt.Color("Series:N", scale=alt.Scale(domain=["Forecast", "Actual"], range=[ORANGE, BLUE]),
              legend=alt.Legend(orient="top", title=None)),
    tooltip=["clock", "Series", alt.Tooltip("gCO2eq per kWh:Q", format=".0f")],
).properties(height=300), width="stretch")

bars = {"plan": "GreenShift plan", "usual": "Plug in at 22:00"}
st.subheader("When to charge")
st.altair_chart(alt.Chart(long(bars, "kWh")).mark_bar().encode(
    axis, alt.Y("kWh:Q"), xOffset=alt.XOffset("Series:N", sort=list(bars.values())),
    color=alt.Color("Series:N", scale=alt.Scale(domain=list(bars.values()), range=[AQUA, GREY]),
                    legend=alt.Legend(orient="top", title=None)),
    tooltip=["clock", "Series", alt.Tooltip("kWh:Q", format=".0f")],
).properties(height=260), width="stretch")

if show_actual:
    real_usual = emissions_kg(table["usual"], table["actual"])
    real_plan = emissions_kg(table["plan"], table["actual"])
    perfect = emissions_kg(greenest_plan(table["actual"], allowed, energy, power), table["actual"])
    st.info(f"**Real result:** {real_plan:,.0f} kg with the plan, {real_usual:,.0f} kg when plugging "
            f"in at 22:00. Saving: **{100 * (1 - real_plan / real_usual):.0f}%**. "
            f"A perfect forecast would have reached {100 * (1 - perfect / real_usual):.0f}%.")

# ---------- Export ----------
export = table[["clock", "forecast", "plan"]].round(1)
export.columns = ["Berlin time", "Forecast gCO2eq/kWh", "Charge kWh"]
with st.expander("Plan as a table"):
    st.dataframe(export, hide_index=True, width="stretch")
st.download_button("Download the plan (CSV)", export.to_csv(index=False), f"plan_{day}.csv", "text/csv")
