"""All settings in one place, so nothing important is hidden in the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
MODEL_FILE = ROOT / "models" / "best_model.joblib"

TIMEZONE = "Europe/Berlin"

# Lifecycle emission factors in gCO2eq per kWh (same values as CarbonCast).
EMISSION_FACTORS = {
    "coal": 820, "nat_gas": 490, "oil": 650, "unknown": 700, "biomass": 230,
    "solar": 45, "geothermal": 38, "hydro": 24, "nuclear": 12, "wind": 11,
}

# Planning set-up: every day at 12:00 local time we plan the next 24 hours.
PLAN_HOUR = 12
HORIZON = 24
DATA_DELAY_HOURS = 2  # newest grid reading we may use starts 2 h before planning

# Time-based split (by planning day). Never shuffled.
TRAIN_END = "2020-12-31"
VALID_END = "2021-06-30"
TEST_END = "2021-12-30"

# Example warehouse (ASSUMPTIONS - change them in the app).
DAILY_ENERGY_KWH = 600.0   # 20 forklifts x 30 kWh
MAX_POWER_KW = 120.0       # 20 chargers x 6 kW
SHIFT_END_HOUR = 22        # "plug in after the late shift" baseline
NIGHT_HOURS = [22, 23, 0, 1, 2, 3, 4, 5]

RANDOM_STATE = 42
