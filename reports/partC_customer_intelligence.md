# Customer and restaurant intelligence

## Selecting K

| K | Within-cluster sum of squares | Dunn index |
| --- | --- | --- |
| 2 | 3587.04 | 0.174048 |
| 3 | 900.643 | 0.334182 |
| 4 | 811.791 | 0.0108421 |
| 5 | 741.751 | 0.0137697 |
| 6 | 702.149 | 0.0281654 |
| 7 | 667.213 | 0.0281654 |

Selected K=3 by the distance from the first-to-last WCSS line, with a smaller contribution from scaled Dunn to favour separation.

## Profiles and PCA

| Segment | Profile | Size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | PC1 | PC2 | Action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | High-value late-night diners | 338 | 5.07598 | 647.268 | 0.150118 | 0.401598 | 1.43396 | 2.23046 | Highlight premium restaurants with late-night availability |
| 1 | Occasional low-spenders | 842 | 3.06304 | 280.618 | 0.100843 | 0.0544537 | -1.51058 | 0.0398072 | Test a low-minimum reactivation offer |
| 2 | Promotion seekers | 620 | 9.00789 | 421.314 | 0.45079 | 0.0974194 | 1.26972 | -1.27002 | Offer a targeted basket discount |

Explained variance by component [0.53411, 0.40457, 0.0337, 0.02762]; components reaching 95%: 3. PCA captures linear directions. A high-variance direction may be irrelevant to a marketing decision.

## Abnormal baskets

| Method | Flagged | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z-score | 120 | 120 | 1 | 1 | 1 |
| IQR | 156 | 120 | 0.769231 | 1 | 0.869565 |
| Isolation Forest 0.01 | 120 | 117 | 0.975 | 0.975 | 0.975 |

| Method | Flagged | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Isolation Forest 0.005 | 60 | 60 | 1 | 0.5 | 0.666667 |
| Isolation Forest 0.01 | 120 | 117 | 0.975 | 0.975 | 0.975 |
| Isolation Forest 0.02 | 240 | 120 | 0.5 | 1 | 0.666667 |

Deploy Z-score for this dataset. It achieved the highest F1 (1.000) on the labelled abnormal baskets. Training order value is strongly right-skewed (skewness 10.58). Numerous extreme orders can pull the mean up and widen the standard deviation, hiding moderately unusual baskets. Here the z-score rule caught 120 labelled cases at 100.0% recall. Strong right-skew is present, but the perfect recall shows no observed masking of the labelled extremes at this cutoff. Evaluate less extreme baskets before using the rule beyond this dataset.

## Recommendations

Panel sparsity 91.79%. Global-mean RMSE 1.1751 versus item-based RMSE 1.0055. With mostly empty entries, sufficiently similar rated neighbours provide personalised information, while thin histories frequently fall back to the user mean. For each prediction, use at most ten restaurants already rated by the user with positive cosine similarity. Rank neighbors by decreasing similarity, breaking ties by smaller restaurant ID. Add the similarity-weighted mean-centered ratings (divided by total absolute similarity) to the user mean. With no positive neighbor, use the user mean. With no training ratings for the user, use the global training mean.

| User | Restaurant | Predicted rating |
| --- | --- | --- |
| 1 | 71 | 2.469076 |
| 1 | 58 | 2.343936 |
| 1 | 56 | 2.288605 |
| 1 | 46 | 2.282392 |
| 1 | 6 | 2.278685 |
| 2 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 2 | 10 | 4.698831 |
| 2 | 8 | 4.680101 |
| 2 | 59 | 4.644614 |
| 3 | 1 | 4.000000 |
| 3 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 3 | 13 | 4.000000 |
| 3 | 14 | 4.000000 |
