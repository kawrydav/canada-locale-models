"""The hubs' main score: the weighted interval score (lower is better), in the target's own units."""
import numpy as np


def wis(quantiles, values, outcome):
    """values: one row per forecast, one column per quantile; outcome: one number per row."""
    q, v = np.asarray(quantiles, float), np.asarray(values, float)
    y = np.asarray(outcome, float)[:, None]
    return (2 * np.where(y >= v, q * (y - v), (1 - q) * (v - y))).mean(axis=1)
