import numpy as np
import pandas as pd

MEASURED = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER = ["clear", "rain", "heavy_rain"]

def snapshot(name, frame):
    return name, len(frame), int(frame[MEASURED].isna().sum().sum())

def clean_orders(df):
    df = df.copy()
    audit = [snapshot("Raw", df)]
    df = df.drop_duplicates().copy()
    audit.append(snapshot("Exact duplicates removed", df))
    df["city"] = df["city"].str.strip().str.title().replace("Bangalore", "Bengaluru")
    df["weather"] = df["weather"].str.strip().replace("NA", np.nan)
    audit.append(snapshot("Strings standardised", df))
    df["order_value_inr"] = df["order_value_inr"].astype(str).str.replace(r"INR\s*|,", "", regex=True).astype(float)
    timestamps = df["order_ts"]
    year_first = timestamps.str.match(r"^\d{4}-")
    df["order_ts"] = pd.to_datetime(timestamps.where(year_first), format="%Y-%m-%d %H:%M").fillna(
        pd.to_datetime(timestamps.where(~year_first), format="%d/%m/%Y %H:%M")
    )
    audit.append(snapshot("Types corrected", df))
    df = df.loc[df["items"].gt(0) & ~df["distance_km"].lt(0)].copy()
    audit.append(snapshot("Impossible records removed", df))
    assert not df.duplicated().any()
    assert set(df["city"]) == set(CITIES)
    assert df["items"].ge(1).all() and df["distance_km"].dropna().gt(0).all()
    assert df["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59").all()
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"])
    return df, audit

def flag_outliers(train, test):
    q1, q3 = train["order_value_inr"].quantile([.25, .75])
    width = 1.5 * (q3 - q1)
    return tuple(frame.assign(is_value_outlier=(~frame["order_value_inr"].between(q1-width, q3+width)).astype(int)) for frame in (train, test))

def impute_train_test(train, test):
    values = train[MEASURED[:-1]].median().to_dict()
    values["weather"] = train["weather"].mode().iat[0]
    result = tuple(frame.fillna(values) for frame in (train, test))
    assert all(not frame.isna().any().any() for frame in result)
    return result
