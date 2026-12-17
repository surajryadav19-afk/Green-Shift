# Test report

Run on 16 December 2026 in two new, empty virtual environments with `requirements.txt`, on Linux.

| Environment | `python run_pipeline.py` | `python -m pytest` | App opened in a browser |
|---|---|---|---|
| Python 3.11 | finished without errors | 13 passed, 0 failed | no errors |
| Python 3.14 | finished without errors, identical results | 13 passed, 0 failed | no errors |

| Test | What it proves | Result |
|---|---|---|
| `test_carbon_intensity_matches_published_values` | Own carbon intensity equals the published values | passed |
| `test_midnight_error_exists_and_is_repaired` | The midnight error exists in the source and is removed | passed |
| `test_hours_are_labelled_by_their_start` | Solar power fits sunrise and sunset after the label fix | passed |
| `test_bootstrap_uses_every_day_equally_and_keeps_blocks` | Every day is drawn equally often, blocks stay together | passed |
| `test_mislabelled_weather_day_is_repaired` | The wrong weather date is repaired | passed |
| `test_features_do_not_use_the_future` | Changing the future does not change the features | passed |
| `test_split_is_chronological` | Training, validation and test do not overlap | passed |
| `test_clock_change_days_still_have_24_hours` | Days with clock changes still give 24 hours | passed |
| `test_plan_respects_energy_power_and_allowed_hours` | Plans keep to energy, power and allowed hours | passed |
| `test_greedy_plan_is_optimal` | The plan equals the best of all possible orders | passed |
| `test_impossible_plan_raises_an_error` | An impossible plan raises an error | passed |
| `test_usual_practice_starts_at_22` | The baseline starts at 22:00 | passed |
| `test_perfect_forecast_is_never_beaten` | No strategy beats the perfect forecast | passed |

Note: altair 5.5.0 does not start on Python 3.14. `requirements.txt` therefore uses altair 6.0.0.
