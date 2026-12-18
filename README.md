# 🔋 GreenShift

**Charge electric forklifts when German electricity is cleanest.**

Warehouses often plug their forklifts in when the late shift ends at 22:00. That is close to the
dirtiest time of day on the German grid. GreenShift forecasts the carbon intensity of electricity for
the next 24 hours and picks the cleanest hours for charging.

Individual project for *M516 Business Project in Big Data & AI*, Gisma University of Applied Sciences.

![The app](docs/images/app.png)

## Main results

Tested on 183 days (July to December 2021) that were not used for training or tuning:

| Charging strategy | CO₂ saved, any hour | CO₂ saved, night only |
|---|---|---|
| Copy yesterday's values | 12.8% | 0.3% |
| Monthly timetable (no machine learning) | 14.7% | 1.1% |
| **Gradient boosting (this project)** | **19.7%** (95% interval 15.4 to 24.0) | **1.9%** (1.3 to 2.5) |
| Perfect forecast (upper limit) | 21.2% | 2.4% |

Savings are compared with plugging in at 22:00. The forecast has an average error of 25.1 gCO₂eq/kWh (7.6%).

## How to run it

You need Python 3.11, 3.12, 3.13 or 3.14.

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows
source .venv/bin/activate        # Mac and Linux

pip install -r requirements.txt
python run_pipeline.py           # trains the models, about 1 minute
streamlit run app.py             # opens the app in your browser
```

Optional:

```bash
python -m pytest                 # 13 tests, results in docs/test_report.md
python check_data_errors.py      # shows the errors found in the source data
python check_imports.py          # effect of electricity imports (needs internet)
```

Run `run_pipeline.py` before the app, so that the saved model fits your scikit-learn version.

## Project structure

```
app.py                  Streamlit app
run_pipeline.py         data -> features -> models -> results -> charts
check_data_errors.py    evidence for the three main data errors
check_imports.py        robustness check with electricity imports
src/config.py           all settings and assumptions
src/data.py             loads, checks and repairs the raw data
src/features.py         one row per planning day and target hour
src/models.py           baselines, tuning, final models
src/scheduler.py        chooses the charging hours
src/evaluate.py         CO2 replay and uncertainty
src/plots.py            charts
tests/                  automatic tests
docs/                   images and test report
data/raw/               source data
results/                tables and charts written by the pipeline
```

## Data

Source: [CarbonCast repository](https://github.com/carbonfirst/CarbonCast) (Maji, Shenoy and Sitaraman, 2022),
Apache 2.0 licence, copy in `data/raw/LICENSE_CarbonCast.md`. Original sources are ENTSO-E (electricity
generation) and the GFS weather forecast archive. The files were renamed but not changed:

| File here | File in CarbonCast |
|---|---|
| `de_generation_2019_2021.csv` | `data/DE/fuel_forecast/DE_2019_clean.csv` |
| `de_weather_forecasts_96h.csv` | `data/DE/weather_data/DE_aggregated_weather_data.csv` |
| `de_weather_forecasts_SHIFTED.csv` | `data/DE/DE_weather_forecast.csv` (wrong dates, only used as evidence) |

**Errors found and handled**

1. One of the two weather files is shifted by one day. It is not used.
2. In the other file, 5 December 2021 is labelled 4 December. Repaired.
3. From 29 June 2021, the generation values labelled 00:00 are wrong. Replaced by the mean of 23:00 and 01:00.
4. The generation file labels each hour by its end. All labels are moved back by one hour.

## Video demonstration

Link: (https://youtu.be/S6Ko0bGzWGM)

## Limits

- The data ends in 2021. The grid has changed since, so retrain with new data before real use.
- The fleet size, battery use and charger power are assumptions. Change them in the app.
- Savings use the *average* electricity mix, not the power plant that reacts to extra demand.
- Imports are not part of the main calculation. `check_imports.py` shows that this changes little.
- Charging at any hour needs spare batteries or enough idle time during the day.
