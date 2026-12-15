# Data foundation and statistical audit

## Cleaning and split

| Step | Rows | Missing cells |
| --- | --- | --- |
| Raw | 12400 | 1245 |
| Exact duplicates removed | 12000 | 1200 |
| Strings standardised | 12000 | 1440 |
| Types corrected | 12000 | 1440 |
| Impossible records removed | 11960 | 1437 |
| train | 9568 | 1148 |
| test | 2392 | 289 |
| train_imputed | 9568 | 0 |
| test_imputed | 2392 | 0 |

Training outliers 124, test outliers 30. Fences and imputation learned from train. Both joins matched every order. Pandas–NumPy maximum difference 1.07e-13.

## Data quality

| Dimension | Raw rows affected | Cleaning step and treatment |
| --- | --- | --- |
| Accuracy | 40 | Step 4: remove impossible items and distances |
| Completeness | 1432 | Step 2: standardise NA weather. After splitting: impute from training values. |
| Consistency | 4574 | Steps 2–3: standardise city and parse dates and currency |
| Timeliness | 0 | Step 3 and final checks: parse timestamps and validate the time window |

## City and weather

| City | Weather | Mean minutes | Orders | Cancellation rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683 | 1332 | 0.0593093 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.164286 |
| Bengaluru | rain | 57.9879 | 420 | 0.052381 |
| Delhi | clear | 51.3877 | 1304 | 0.0521472 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.134228 |
| Delhi | rain | 57.2132 | 409 | 0.0464548 |
| Hyderabad | clear | 51.418 | 1249 | 0.0568455 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.117647 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630137 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732357 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.134409 |
| Mumbai | rain | 58.1499 | 431 | 0.0742459 |
| Pune | clear | 51.6214 | 1372 | 0.0510204 |
| Pune | heavy_rain | 67.6938 | 162 | 0.160494 |
| Pune | rain | 57.2152 | 428 | 0.0560748 |

| City | Percent above 60 minutes |
| --- | --- |
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## Training exploration

| Target or feature | Skew | Log skew |
| --- | --- | --- |
| delivery_time_min | 0.717148 | -0.0891898 |
| order_value_inr | 10.5761 | 0.667089 |

| Feature | ETA correlation |
| --- | --- |
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.19145 |

## Statistical tests at α = 0.05

| Test | H0 | H1 | Statistic | p-value | Decision |
| --- | --- | --- | --- | --- | --- |
| Shapiro clear | Normal | Non-normal | 0.965823 | 2.17467e-09 | Normality rejected |
| Shapiro rain | Normal | Non-normal | 0.982344 | 9.23174e-06 | Normality rejected |
| Mann–Whitney U | Same distributions | Different distributions | 89128.5 | 3.99596e-15 | Delivery times differ between rainy and clear orders |
| Kruskal–Wallis | Cities share the same distribution | At least one differs | 2.99359 | 0.558898 | No clear evidence of delivery-time differences among these cities |
| Chi-square | Payment and cancellation independent | Payment and cancellation associated | 182.225 | 2.91723e-39 | Cancellation rates vary by payment method |

The Shapiro results select rank-based comparisons. A payment association alone cannot establish causation. Type I error is concluding there is a weather difference when there is none. Type II error is missing a real weather difference.

## Payment counts

| Mode | Observed 0 | Observed 1 | Expected 0 | Expected 1 |
| --- | --- | --- | --- | --- |
| card | 1841 | 96 | 1810.27 | 126.731 |
| cod | 1574 | 247 | 1701.86 | 119.142 |
| upi | 4653 | 245 | 4577.54 | 320.459 |
| wallet | 874 | 38 | 852.331 | 59.6689 |

## Mean delivery confidence interval

The mean is 53.92 minutes and the 95% interval is [53.62, 54.21]. Under repeated sampling, approximately 95% of intervals produced by this procedure would cover the population mean.
