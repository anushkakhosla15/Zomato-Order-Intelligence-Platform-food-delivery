import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUM = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used",
       "rating", "avg_prep_min", "price_tier", "restaurant_frequency", "peak", "hour_sin", "hour_cos", "rain_distance"]
CAT = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
INPUTS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km", "prep_time_min",
          "rider_load", "weather", "payment_mode", "promo_used"]

def build_features(df, freq_counts):
    restaurants = pd.read_csv("data/restaurants.csv").set_index("restaurant_id")
    out = df[INPUTS].copy().join(restaurants, on="restaurant_id")
    hour = pd.to_datetime(out["order_ts"]).dt.hour
    out["peak"] = hour.between(19, 21).astype(int)
    out["hour_sin"] = np.sin(hour * np.pi / 12)
    out["hour_cos"] = np.cos(hour * np.pi / 12)
    out["restaurant_frequency"] = out["restaurant_id"].map(freq_counts).fillna(0)
    out["rain_distance"] = out["distance_km"] * out["weather"].isin(["rain", "heavy_rain"])
    out["distance_band"] = pd.cut(out["distance_km"], [-np.inf, 3, 7, np.inf], labels=["short", "medium", "long"]).astype(object)
    return out[NUM + CAT]

def preprocessing(train, linear=False):
    counts = train["restaurant_id"].value_counts().to_dict()
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categories = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                           ("encode", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False))])
    return [
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": counts})),
        ("preprocess", ColumnTransformer([("num", numeric, NUM), ("cat", categories, CAT)])),
    ]

LEAKAGE = [
    ("order_id", "Transaction identifier"),
    ("customer_id", "Customer identifier"),
    ("delivery_time_min", "ETA target and future information for cancellation"),
    ("cancelled", "Cancellation target and future information for ETA"),
    ("refund_issued", "Observed after the outcome"),
    ("is_value_outlier", "Derived audit field; numerical order value is already supplied"),
    ("prep_time_min", "Use the kitchen estimate available at scoring. Actual preparation duration is only known later."),
    ("rider_load", "Use the current active-order count for the assigned rider or dispatch candidate at scoring. Later assignments and completions are future information."),
]
