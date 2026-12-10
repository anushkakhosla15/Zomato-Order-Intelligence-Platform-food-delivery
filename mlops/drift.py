import numpy as np
from scipy.stats import ks_2samp

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER = ["clear", "rain", "heavy_rain", "missing"]

def psi(reference_counts, actual_counts):
    expected = reference_counts / reference_counts.sum()
    actual = actual_counts / actual_counts.sum()
    expected[expected == 0] = 1e-4
    actual[actual == 0] = 1e-4
    expected /= expected.sum()
    actual /= actual.sum()
    return float(np.sum((actual-expected)*np.log(actual/expected)))

def label(value):
    return "significant drift" if value > .2 else ("monitor" if value >= .1 else "no drift")

def compare(reference, actual):
    rows = []
    for column in NUMERIC:
        a, b = reference[column].dropna(), actual[column].dropna()
        edges = np.unique(a.quantile(np.linspace(0, 1, 11)))
        edges = np.r_[-np.inf, edges[1:-1], np.inf]
        value = psi(np.histogram(a, edges)[0], np.histogram(b, edges)[0])
        ks = ks_2samp(a, b)
        rows.append((column, len(edges)-1, ks.statistic, ks.pvalue, value, label(value)))
    counts = [frame.weather.fillna("missing").value_counts().reindex(WEATHER, fill_value=0).to_numpy() for frame in (reference, actual)]
    value = psi(*counts)
    rows.append(("weather (including missing)", 4, "n/a", "n/a", value, label(value)))
    return rows

def shifted(test):
    result = test.copy()
    result["distance_km"] += 4
    candidates = result.index[~result.weather.eq("heavy_rain")]
    needed = round(.25*len(result)) - result.weather.eq("heavy_rain").sum()
    selected = np.random.default_rng(42).choice(candidates, size=needed, replace=False)
    result.loc[selected, "weather"] = "heavy_rain"
    return result
