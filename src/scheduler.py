"""Decide in which hours the forklift batteries are charged."""
import numpy as np


def fill_in_order(order, energy_kwh, max_power_kw, n_hours):
    """Charge at full power in the given order of hours until enough energy is in."""
    plan = np.zeros(n_hours)
    left = energy_kwh
    for hour in order:
        plan[hour] = min(max_power_kw, left)
        left -= plan[hour]
        if left <= 1e-9:
            return plan
    raise ValueError("Not enough allowed hours to charge this much energy")


def greenest_plan(forecast, allowed, energy_kwh, max_power_kw):
    """Use the allowed hours with the lowest forecast carbon intensity first.

    Every hour has the same power limit and emissions add up linearly, so
    this greedy choice is already optimal. No solver is needed.
    """
    forecast = np.asarray(forecast, dtype=float)
    allowed = np.flatnonzero(allowed)
    order = allowed[np.argsort(forecast[allowed], kind="stable")]
    return fill_in_order(order, energy_kwh, max_power_kw, len(forecast))


def plug_in_plan(local_hours, start_hour, energy_kwh, max_power_kw):
    """Usual practice: start at the end of the shift and charge until full."""
    start = list(local_hours).index(start_hour)
    return fill_in_order(range(start, len(local_hours)), energy_kwh, max_power_kw,
                         len(local_hours))


def emissions_kg(plan_kwh, carbon_intensity):
    """kWh x g/kWh = g, divided by 1000 = kg."""
    return float(np.dot(plan_kwh, carbon_intensity) / 1000)
