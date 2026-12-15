import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import CITIES, WEATHER, clean_orders, flag_outliers, impute_train_test, snapshot
from src.reporting import report, table

def main():
    raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    clean, audit = clean_orders(raw)
    train, test = flag_outliers(*train_test_split(clean, test_size=.2, random_state=42, stratify=clean["cancelled"]))
    train_i, test_i = impute_train_test(train, test)
    for name, frame in zip(("train", "test", "train_imputed", "test_imputed"), (train, test, train_i, test_i)):
        frame.to_csv(f"data/{name}.csv", index=False, lineterminator="\n")
        audit.append(snapshot(name, frame))
    merged = train_i.merge(pd.read_csv("data/restaurants.csv"), how="left", on="restaurant_id", indicator="_merge_restaurant")
    merged = merged.merge(pd.read_csv("data/customers.csv").drop(columns="city"), how="left", on="customer_id", indicator="_merge_customer")
    assert merged["_merge_restaurant"].eq("both").all() and merged["_merge_customer"].eq("both").all()
    assert len(merged) == len(train_i)
    grouped = merged.groupby(["city", "weather"]).agg(mean=("delivery_time_min", "mean"), orders=("order_id", "size"), cancel=("cancelled", "mean"))
    late = merged.assign(late=merged["delivery_time_min"].gt(60)).groupby("city")["late"].mean() * 100
    eta = merged["delivery_time_min"].to_numpy()
    city_mask = merged["city"].to_numpy()[:, None] == np.array(CITIES)
    weather_mask = merged["weather"].to_numpy()[:, None] == np.array(WEATHER)
    masks = city_mask[:, :, None] & weather_mask[:, None, :]
    numpy_means = (eta[:, None, None] * masks).sum(axis=0) / masks.sum(axis=0)
    numpy_late = (city_mask & (eta > 60)[:, None]).sum(axis=0) / city_mask.sum(axis=0) * 100
    delta = max(np.max(np.abs(numpy_late - late.loc[CITIES])), np.max(np.abs(numpy_means - grouped["mean"].unstack().loc[CITIES, WEATHER].to_numpy())))
    assert delta < 1e-6
    skew = [(col, stats.skew(train_i[col]), stats.skew(np.log(train_i[col]))) for col in ("delivery_time_min", "order_value_inr")]
    candidates = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
    corr = train_i[candidates].corrwith(train_i["delivery_time_min"]).sort_values(key=abs, ascending=False).head(3)
    samples = [train_i.loc[train_i["weather"].eq(w), "delivery_time_min"].sample(500, random_state=42) for w in ("clear", "rain")]
    normal = [stats.shapiro(sample) for sample in samples]
    gaussian = all(result.pvalue >= .05 for result in normal)
    weather_test = stats.ttest_ind(*samples, equal_var=False) if gaussian else stats.mannwhitneyu(*samples)
    cities = [eta[city_mask[:, i]] for i in range(len(CITIES))]
    city_test = stats.f_oneway(*cities) if gaussian else stats.kruskal(*cities)
    observed = pd.crosstab(train_i["payment_mode"], train_i["cancelled"])
    chi = stats.chi2_contingency(observed)
    radius = 1.96 * eta.std(ddof=1) / np.sqrt(len(eta))
    tests = [("Shapiro " + w, "Normal", "Non-normal", r.statistic, r.pvalue, "Normality rejected" if r.pvalue < .05 else "Insufficient evidence of non-normality") for w, r in zip(("clear", "rain"), normal)]
    tests += [
        ("Welch t" if gaussian else "Mann–Whitney U", "Same means" if gaussian else "Same distributions", "Different means" if gaussian else "Different distributions", weather_test.statistic, weather_test.pvalue, "Delivery times differ between rainy and clear orders" if weather_test.pvalue < .05 else "Insufficient evidence of a weather difference"),
        ("ANOVA" if gaussian else "Kruskal–Wallis", "Cities share the same mean" if gaussian else "Cities share the same distribution", "At least one differs", city_test.statistic, city_test.pvalue, "Investigate city-level delivery differences" if city_test.pvalue < .05 else "No clear evidence of delivery-time differences among these cities"),
        ("Chi-square", "Payment and cancellation independent", "Payment and cancellation associated", chi.statistic, chi.pvalue, "Cancellation rates vary by payment method" if chi.pvalue < .05 else "Insufficient evidence of association"),
    ]
    quality = [
        ("Accuracy", int((raw["items"].eq(0) | raw["distance_km"].lt(0)).sum()), "Step 4: remove impossible items and distances"),
        ("Completeness", int((raw[["distance_km","prep_time_min","rider_load","weather"]].isna().any(axis=1) | raw["weather"].eq("NA")).sum()), "Step 2: standardise NA weather. After splitting: impute from training values."),
        ("Consistency", int((raw["order_ts"].str.contains("/") | raw["order_value_inr"].str.startswith("INR") | ~raw["city"].isin(CITIES)).sum()), "Steps 2–3: standardise city and parse dates and currency"),
        ("Timeliness", 0, "Step 3 and final checks: parse timestamps and validate the time window"),
    ]
    report("reports/partA_data_audit.md", "Data foundation and statistical audit", [
        ("Cleaning and split", table(["Step", "Rows", "Missing cells"], audit) + f"\n\nTraining outliers {train.is_value_outlier.sum()}, test outliers {test.is_value_outlier.sum()}. Fences and imputation learned from train. Both joins matched every order. Pandas–NumPy maximum difference {delta:.3g}."),
        ("Data quality", table(["Dimension", "Raw rows affected", "Cleaning step and treatment"], quality)),
        ("City and weather", table(["City", "Weather", "Mean minutes", "Orders", "Cancellation rate"], [(*idx, *row) for idx, row in zip(grouped.index, grouped.to_numpy())]) + "\n\n" + table(["City", "Percent above 60 minutes"], list(late.items()))),
        ("Training exploration", table(["Target or feature", "Skew", "Log skew"], skew) + "\n\n" + table(["Feature", "ETA correlation"], list(corr.items()))),
        ("Statistical tests at α = 0.05", table(["Test", "H0", "H1", "Statistic", "p-value", "Decision"], tests) + f"\n\nThe Shapiro results select {'parametric' if gaussian else 'rank-based'} comparisons. A payment association alone cannot establish causation. Type I error is concluding there is a weather difference when there is none. Type II error is missing a real weather difference."),
        ("Payment counts", table(["Mode", "Observed 0", "Observed 1", "Expected 0", "Expected 1"], [(mode, *obs, *exp) for mode, obs, exp in zip(observed.index, observed.to_numpy(), chi.expected_freq)])),
        ("Mean delivery confidence interval", f"The mean is {eta.mean():.2f} minutes and the 95% interval is [{eta.mean()-radius:.2f}, {eta.mean()+radius:.2f}]. Under repeated sampling, approximately 95% of intervals produced by this procedure would cover the population mean."),
    ])
    print(f"Cleaned {len(clean):,} orders, train {len(train):,}, test {len(test):,}, pandas–NumPy maximum difference {delta:.3g}")

if __name__ == "__main__":
    main()
