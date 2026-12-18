import argparse
import sys

import joblib
import numpy as np
from src.modeling import cancellation_flags
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from app.support import read_json
from src.features import build_features

RAW_COLUMNS = (
    "order_id", "customer_id", "restaurant_id", "order_ts", "city", "items",
    "order_value_inr", "distance_km", "prep_time_min", "rider_load", "weather",
    "payment_mode", "promo_used", "delivery_time_min", "cancelled",
    "refund_issued", "is_value_outlier",
)
EXPECTED_ENGINEERED_FEATURES = 19
EXPECTED_CANCEL_FEATURES = 30

def check(train, test, eta, cancel, threshold, minority):
    schema_failures = []
    expected = set(RAW_COLUMNS)
    for name, frame in (("Train", train), ("Test", test)):
        actual = set(frame.columns)
        if actual != expected or frame.columns.has_duplicates:
            schema_failures.append(
                f"{name} schema mismatch (missing={sorted(expected - actual)}, "
                f"unexpected={sorted(actual - expected)}, "
                f"duplicates={frame.columns[frame.columns.duplicated()].tolist()})"
            )
    if schema_failures:
        return {"data-quality": schema_failures}

    counts = train.restaurant_id.value_counts().to_dict()
    engineered = build_features(train, counts)
    transformed = cancel[:2].transform(train)
    labels = set(train.cancelled)
    data_failures = []
    if transformed.shape[1] != EXPECTED_CANCEL_FEATURES:
        data_failures.append("Unexpected preprocessed feature count")
    if engineered.shape[1] != EXPECTED_ENGINEERED_FEATURES:
        data_failures.append("Unexpected engineered feature count")
    if not np.isfinite(transformed).all():
        data_failures.append("Missing or non-finite values after imputation")
    if labels != {0, 1}:
        data_failures.append("Cancelled target must contain both binary classes")
    elif train.cancelled.value_counts(normalize=True).min() < minority:
        data_failures.append("Minority share below configured minimum")
    constant = engineered.columns[engineered.nunique(dropna=True) <= 1].tolist()
    if constant:
        data_failures.append(f"Constant features {constant}")
    eta_values = eta.predict(test)
    probabilities = cancel.predict_proba(test)[:,1]
    baseline = root_mean_squared_error(test.delivery_time_min, np.full(len(test), train.delivery_time_min.mean()))
    model_failures = []
    if root_mean_squared_error(test.delivery_time_min, eta_values) > .7*baseline:
        model_failures.append("ETA improvement is below 30%")
    if not (np.isfinite(probabilities).all() and ((0 <= probabilities) & (probabilities <= 1)).all()):
        model_failures.append("Cancellation probabilities must be finite and in [0, 1]")
    elif average_precision_score(test.cancelled, probabilities) < 2*test.cancelled.mean():
        model_failures.append("Cancellation PR-AUC below twice prevalence")
    output_failures = []
    if type(threshold) not in (int, float) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        output_failures.append("Saved cancellation threshold must be finite and in [0, 1]")
    elif not np.isin(cancellation_flags(probabilities, threshold), [0, 1]).all():
        output_failures.append("Non-binary flags at the serving threshold")
    if not (eta_values > 0).all():
        output_failures.append("ETA must be positive")
    return {"data-quality": data_failures, "model": model_failures, "output": output_failures}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-failure", action="store_true")
    parser.add_argument("--minority-min", type=float, default=.05)
    args = parser.parse_args()
    train, test = (pd.read_csv(f"data/{name}.csv") for name in ("train", "test"))
    if args.simulate_failure:
        train["items"] = 1
    result = check(train, test, joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib"),
                   read_json("models/cancel_threshold.json")["threshold"], args.minority_min)
    for gate, failures in result.items():
        print(f"{gate}: {'FAIL ' + '; '.join(failures) if failures else 'PASS'}")
    return int(any(result.values()))

if __name__ == "__main__":
    sys.exit(main())
