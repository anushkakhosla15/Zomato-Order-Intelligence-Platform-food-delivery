import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import skew, zscore
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.modeling import load_split
from src.reporting import report, table
from src.recommendations import rating_model, top_restaurants

def main():
    customers = pd.read_csv("data/customers.csv")
    columns = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    x = StandardScaler().fit_transform(customers[columns])
    distances = cdist(x, x)
    fits, k_rows = {}, []
    for k in range(2, 8):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(x)
        same = model.labels_[:, None] == model.labels_[None, :]
        dunn = distances[~same].min() / distances[same].max()
        k_rows.append((k, model.inertia_, dunn))
        fits[k] = model
    wcss = np.array([row[1] for row in k_rows])
    dunn = np.array([row[2] for row in k_rows])
    line = np.linspace(wcss[0], wcss[-1], len(wcss))
    elbow = (line - wcss) / (wcss[0] - wcss[-1])
    normalized_dunn = (dunn - dunn.min()) / max(np.ptp(dunn), 1e-12)
    k = int(np.argmax(elbow + .10 * normalized_dunn)) + 2
    model = fits[k]
    profile = customers.assign(segment=model.labels_).groupby("segment")
    pca = PCA().fit(x)
    coordinates = pca.transform(model.cluster_centers_)
    segment_rows = []
    segment_means = profile[columns].mean()
    remaining = segment_means.copy()
    themes = {}
    for feature, label, action, above_average in [
        ("promo_share", "Promotion seekers", "Offer a targeted basket discount", False),
        ("avg_order_value_inr", "High-value late-night diners", "Highlight premium restaurants with late-night availability", True),
        ("monthly_orders", "Frequent diners", "Test an order-frequency loyalty reward", True),
    ]:
        if remaining.empty:
            break
        idx = remaining[feature].idxmax()
        if above_average and remaining.loc[idx, feature] <= customers[feature].mean():
            continue
        if label == "High-value late-night diners" and remaining.loc[idx, "late_night_share"] <= customers["late_night_share"].mean():
            label, action = "High-value diners", "Highlight premium restaurants"
        themes[idx] = label, action
        remaining = remaining.drop(idx)
    for idx in remaining.index:
        label = "Occasional low-spenders" if len(remaining) == 1 else f"Occasional diners {idx}"
        themes[idx] = label, "Test a low-minimum reactivation offer"
    assert len({label for label, _ in themes.values()}) == k
    for idx, means in segment_means.iterrows():
        label, action = themes[idx]
        segment_rows.append((idx, label, profile.size()[idx], *means, *coordinates[idx, :2], action))
    clean = pd.concat(load_split(), ignore_index=True)
    truth = clean.order_id.isin(pd.read_csv("data/anomaly_truth.csv").order_id)
    cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    features = clean[cols].fillna(clean[cols].median())
    value = features.order_value_inr
    q1, q3 = value.quantile([.25, .75])
    def measure(name, flags):
        tp = int((flags & truth).sum())
        count = int(flags.sum())
        return name, count, tp, tp/max(count,1), tp/truth.sum(), 2*tp/max(count+truth.sum(),1)
    zrow = measure("Z-score", np.abs(zscore(value)) > 3)
    iqr = measure("IQR", ~value.between(q1-1.5*(q3-q1), q3+1.5*(q3-q1)))
    isolation = [measure(f"Isolation Forest {f}", IsolationForest(contamination=f, random_state=42).fit_predict(features) == -1) for f in (.005, .01, .02)]
    headers = ["Method", "Flagged", "TP", "Precision", "Recall", "F1"]
    preferred = max([zrow, iqr, *isolation], key=lambda row: row[-1])
    ratings = pd.read_csv("data/interactions.csv")
    fit, test = train_test_split(ratings, test_size=.2, random_state=42)
    predict = rating_model(fit)
    estimates = [predict(row.user_id, row.restaurant_id) for row in test.itertuples()]
    baseline = root_mean_squared_error(test.rating, np.full(len(test), fit.rating.mean()))
    rmse = root_mean_squared_error(test.rating, estimates)
    predict = rating_model(ratings)
    recommendations = []
    for user in (1, 2, 3):
        recommendations.extend((user, item, f"{score:.6f}")
                               for item, score in top_restaurants(ratings, predict, user))
    sparsity = 1-len(ratings)/(3000*80)
    report("reports/partC_customer_intelligence.md", "Customer and restaurant intelligence", [
      ("Selecting K", table(["K", "Within-cluster sum of squares", "Dunn index"], k_rows) + f"\n\nSelected K={k} by the distance from the first-to-last WCSS line, with a smaller contribution from scaled Dunn to favour separation."),
      ("Profiles and PCA", table(["Segment", "Profile", "Size", *columns, "PC1", "PC2", "Action"], segment_rows) + f"\n\nExplained variance by component {pca.explained_variance_ratio_.round(5).tolist()}; components reaching 95%: {np.searchsorted(pca.explained_variance_ratio_.cumsum(), .95)+1}. PCA captures linear directions. A high-variance direction may be irrelevant to a marketing decision."),
      ("Abnormal baskets", table(headers, [zrow, iqr, isolation[1]]) + "\n\n" + table(headers, isolation) + f"\n\nDeploy {preferred[0]} for this dataset. It achieved the highest F1 ({preferred[-1]:.3f}) on the labelled abnormal baskets. Training order value is strongly right-skewed (skewness {skew(load_split()[0].order_value_inr):.2f}). Numerous extreme orders can pull the mean up and widen the standard deviation, hiding moderately unusual baskets. Here the z-score rule caught {zrow[2]} labelled cases at {zrow[4]:.1%} recall. Strong right-skew is present, but the perfect recall shows no observed masking of the labelled extremes at this cutoff. Evaluate less extreme baskets before using the rule beyond this dataset."),
      ("Recommendations", f"Panel sparsity {sparsity:.2%}. Global-mean RMSE {baseline:.4f} versus item-based RMSE {rmse:.4f}. With mostly empty entries, sufficiently similar rated neighbours provide personalised information, while thin histories frequently fall back to the user mean. For each prediction, use at most ten restaurants already rated by the user with positive cosine similarity. Rank neighbors by decreasing similarity, breaking ties by smaller restaurant ID. Add the similarity-weighted mean-centered ratings (divided by total absolute similarity) to the user mean. With no positive neighbor, use the user mean. With no training ratings for the user, use the global training mean.\n\n" + table(["User", "Restaurant", "Predicted rating"], recommendations)),
    ])
    analytics = {
        "Selecting K": {"tables": [{"columns": ["K", "Within-cluster sum of squares", "Dunn index"],
                                    "rows": k_rows}], "summary": f"Selected K={k}."},
        "Profiles and PCA": {"tables": [{"columns": ["Segment", "Profile", "Size", *columns, "PC1", "PC2", "Action"],
                                         "rows": segment_rows}],
                             "summary": f"PCA explained variance by component: {pca.explained_variance_ratio_.round(5).tolist()}."},
        "Abnormal baskets": {"tables": [{"columns": headers, "rows": [zrow, iqr, isolation[1]]},
                                        {"columns": headers, "rows": isolation}],
                             "summary": f"{preferred[0]} led the labelled comparison with F1 {preferred[-1]:.3f}."},
        "Recommendations": {"summary": f"Item-based RMSE {rmse:.4f}, global-mean RMSE {baseline:.4f}. Enter a user ID from the ratings panel.",
                            "example_users": [1, 2, 3]},
    }
    Path("models/customer_analytics.json").write_text(
        json.dumps(analytics, default=lambda value: value.item(), allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Customer intelligence: K={k}, anomaly winner {preferred[0]}, collaborative RMSE {rmse:.4f}")

if __name__ == "__main__":
    main()
