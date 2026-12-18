# Cancellation risk

## Framing

Positive class is cancellation. Training positives 626 of 9568 and test positives 157 of 2392. Never-cancelled accuracy 93.44%, no-skill precision-recall AUC 0.0656. Accuracy rewards predicting the majority and ROC-AUC can hide false-alert burden with many negatives. Precision-recall AUC measures how well positive orders are surfaced. Clean logistic test ROC-AUC 0.8092. Adding refund_issued and delivery_time_min to the same order-time features changes test ROC-AUC to 0.9980. Both fields are observed after order placement and excluded from model selection and serving.

## Feature register

| Column | Decision |
| --- | --- |
| order_id | Transaction identifier |
| customer_id | Customer identifier |
| delivery_time_min | ETA target and future information for cancellation |
| cancelled | Cancellation target and future information for ETA |
| refund_issued | Observed after the outcome |
| is_value_outlier | Derived audit field; numerical order value is already supplied |
| prep_time_min | Use the kitchen estimate available at scoring. Actual preparation duration is only known later. |
| rider_load | Use the current active-order count for the assigned rider or dispatch candidate at scoring. Later assignments and completions are future information. |

## Diagnostics

| Logistic | TN | FP | FN | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 2228 | 7 | 143 | 14 | 0.666667 | 0.089172 | 0.157303 |
| Weighted logistic | 1657 | 578 | 40 | 117 | 0.168345 | 0.745223 | 0.274648 |

| Model | Order | Probability | Label |
| --- | --- | --- | --- |
| Logistic | 100376 | 0.021159 | 0 |
| Logistic | 105045 | 0.222195 | 0 |
| Logistic | 105272 | 0.00965131 | 0 |
| Logistic | 104708 | 0.00739348 | 0 |
| Logistic | 101619 | 0.53549 | 1 |
| Weighted logistic | 100376 | 0.202929 | 0 |
| Weighted logistic | 105045 | 0.800402 | 1 |
| Weighted logistic | 105272 | 0.118499 | 0 |
| Weighted logistic | 104708 | 0.0931335 | 0 |
| Weighted logistic | 101619 | 0.94024 | 1 |

## Stratified five-fold comparison

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | PR-AUC SD |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic | 0.521008 | 0.0526857 | 0.095127 | 0.259342 | 0.77905 | 0.0340884 |
| Weighted logistic | 0.149845 | 0.677397 | 0.245323 | 0.247387 | 0.77665 | 0.0299535 |
| SMOTE logistic | 0.151605 | 0.685397 | 0.248207 | 0.248769 | 0.774677 | 0.028156 |
| Weighted forest | 0.216314 | 0.5 | 0.301423 | 0.250411 | 0.771328 | 0.0323538 |
| Weighted XGBoost | 0.181964 | 0.517651 | 0.269093 | 0.2204 | 0.74067 | 0.0177333 |

Selected Logistic. The mean PR-AUC lead was 0.0089, versus a winner fold SD of 0.0341. This is a near-tie. Final test PR-AUC 0.3330.

## Tree

| Maximum depth | Train PR-AUC | Test PR-AUC |
| --- | --- | --- |
| None | 1 | 0.0780382 |
| 4 | 0.223544 | 0.19858 |

The train–test gap changed from 0.922 to 0.025. Root Gini 0.12229161.

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__prep_time_min <= -1.15
|   |   |   |   |--- class: 1
|   |   |   |--- num__prep_time_min >  -1.15
|   |   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__restaurant_frequency <= -1.10
|   |   |   |   |--- class: 1
|   |   |   |--- num__restaurant_frequency >  -1.10
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |--- num__order_value_inr <= -0.27
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.27
|   |   |   |   |--- class: 0
|   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |--- num__rating <= -0.66
|   |   |   |   |--- class: 0
|   |   |   |--- num__rating >  -0.66
|   |   |   |   |--- class: 1
```

## Out-of-fold cost and held-out comparison

| Threshold | INR per 1,000 | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 6844.69 | 5728 | 3214 | 144 | 482 |
| 0.06 | 6466.87 | 6257 | 2685 | 180 | 446 |
| 0.07 | 6076.51 | 6722 | 2220 | 207 | 419 |
| 0.08 | 5930.71 | 7031 | 1911 | 234 | 392 |
| 0.09 | 5736.31 | 7323 | 1619 | 255 | 371 |
| 0.1 | 5668.9 | 7542 | 1400 | 277 | 349 |
| 0.11 | 5761.39 | 7723 | 1219 | 307 | 319 |
| 0.12 | 5697.12 | 7876 | 1066 | 321 | 305 |
| 0.13 | 5759.82 | 7996 | 946 | 341 | 285 |
| 0.14 | 5833.51 | 8117 | 825 | 362 | 264 |
| 0.15 | 5926 | 8202 | 740 | 380 | 246 |
| 0.16 | 5905.62 | 8287 | 655 | 389 | 237 |
| 0.17 | 5990.28 | 8345 | 597 | 403 | 223 |
| 0.18 | 6067.1 | 8408 | 534 | 417 | 209 |
| 0.19 | 6145.48 | 8470 | 472 | 431 | 195 |
| 0.2 | 6220.74 | 8518 | 424 | 443 | 183 |
| 0.21 | 6294.42 | 8559 | 383 | 454 | 172 |
| 0.22 | 6353.99 | 8593 | 349 | 463 | 163 |
| 0.23 | 6353.99 | 8633 | 309 | 468 | 158 |
| 0.24 | 6435.51 | 8669 | 273 | 479 | 147 |
| 0.25 | 6473.14 | 8685 | 257 | 484 | 142 |
| 0.26 | 6506.06 | 8728 | 214 | 492 | 134 |
| 0.27 | 6560.93 | 8749 | 193 | 499 | 127 |
| 0.28 | 6584.45 | 8766 | 176 | 503 | 123 |
| 0.29 | 6670.67 | 8783 | 159 | 512 | 114 |
| 0.3 | 6672.24 | 8798 | 144 | 514 | 112 |
| 0.31 | 6745.92 | 8807 | 135 | 521 | 105 |
| 0.32 | 6794.52 | 8816 | 126 | 526 | 100 |
| 0.33 | 6838.42 | 8828 | 114 | 531 | 95 |
| 0.34 | 6902.7 | 8835 | 107 | 537 | 89 |
| 0.35 | 6973.24 | 8846 | 96 | 544 | 82 |
| 0.36 | 7024.98 | 8853 | 89 | 549 | 77 |
| 0.37 | 7068.88 | 8857 | 85 | 553 | 73 |
| 0.38 | 7134.72 | 8863 | 79 | 559 | 67 |
| 0.39 | 7211.54 | 8870 | 72 | 566 | 60 |
| 0.4 | 7227.22 | 8876 | 66 | 568 | 58 |
| 0.41 | 7219.38 | 8881 | 61 | 568 | 58 |
| 0.42 | 7250.73 | 8885 | 57 | 571 | 55 |
| 0.43 | 7267.98 | 8890 | 52 | 573 | 53 |
| 0.44 | 7291.49 | 8891 | 51 | 575 | 51 |
| 0.45 | 7300.9 | 8893 | 49 | 576 | 50 |
| 0.46 | 7347.93 | 8895 | 47 | 580 | 46 |
| 0.47 | 7405.94 | 8898 | 44 | 585 | 41 |
| 0.48 | 7423.18 | 8903 | 39 | 587 | 39 |
| 0.49 | 7468.65 | 8906 | 36 | 591 | 35 |
| 0.5 | 7490.59 | 8908 | 34 | 593 | 33 |
| 0.51 | 7498.43 | 8911 | 31 | 594 | 32 |
| 0.52 | 7559.57 | 8912 | 30 | 599 | 27 |
| 0.53 | 7592.5 | 8915 | 27 | 602 | 24 |
| 0.54 | 7605.04 | 8915 | 27 | 603 | 23 |
| 0.55 | 7650.5 | 8918 | 24 | 607 | 19 |
| 0.56 | 7648.93 | 8919 | 23 | 607 | 19 |
| 0.57 | 7666.18 | 8924 | 18 | 609 | 17 |
| 0.58 | 7677.15 | 8925 | 17 | 610 | 16 |
| 0.59 | 7689.69 | 8925 | 17 | 611 | 15 |
| 0.6 | 7695.97 | 8929 | 13 | 612 | 14 |
| 0.61 | 7706.94 | 8930 | 12 | 613 | 13 |
| 0.62 | 7728.89 | 8932 | 10 | 615 | 11 |
| 0.63 | 7736.73 | 8935 | 7 | 616 | 10 |
| 0.64 | 7761.81 | 8935 | 7 | 618 | 8 |
| 0.65 | 7786.89 | 8935 | 7 | 620 | 6 |
| 0.66 | 7799.44 | 8935 | 7 | 621 | 5 |
| 0.67 | 7799.44 | 8935 | 7 | 621 | 5 |
| 0.68 | 7799.44 | 8935 | 7 | 621 | 5 |
| 0.69 | 7799.44 | 8935 | 7 | 621 | 5 |
| 0.7 | 7796.3 | 8937 | 5 | 621 | 5 |
| 0.71 | 7794.73 | 8938 | 4 | 621 | 5 |
| 0.72 | 7794.73 | 8938 | 4 | 621 | 5 |
| 0.73 | 7807.27 | 8938 | 4 | 622 | 4 |
| 0.74 | 7805.71 | 8939 | 3 | 622 | 4 |
| 0.75 | 7805.71 | 8939 | 3 | 622 | 4 |
| 0.76 | 7805.71 | 8939 | 3 | 622 | 4 |
| 0.77 | 7805.71 | 8939 | 3 | 622 | 4 |
| 0.78 | 7805.71 | 8939 | 3 | 622 | 4 |
| 0.79 | 7802.57 | 8941 | 1 | 622 | 4 |
| 0.8 | 7815.11 | 8941 | 1 | 623 | 3 |
| 0.81 | 7815.11 | 8941 | 1 | 623 | 3 |
| 0.82 | 7815.11 | 8941 | 1 | 623 | 3 |
| 0.83 | 7815.11 | 8941 | 1 | 623 | 3 |
| 0.84 | 7813.55 | 8942 | 0 | 623 | 3 |
| 0.85 | 7813.55 | 8942 | 0 | 623 | 3 |
| 0.86 | 7813.55 | 8942 | 0 | 623 | 3 |
| 0.87 | 7826.09 | 8942 | 0 | 624 | 2 |
| 0.88 | 7826.09 | 8942 | 0 | 624 | 2 |
| 0.89 | 7838.63 | 8942 | 0 | 625 | 1 |
| 0.9 | 7838.63 | 8942 | 0 | 625 | 1 |
| 0.91 | 7851.17 | 8942 | 0 | 626 | 0 |
| 0.92 | 7851.17 | 8942 | 0 | 626 | 0 |
| 0.93 | 7851.17 | 8942 | 0 | 626 | 0 |
| 0.94 | 7851.17 | 8942 | 0 | 626 | 0 |
| 0.95 | 7851.17 | 8942 | 0 | 626 | 0 |

| Threshold | INR per 1,000 | TN | FP | FN | TP | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 5443.14 | 1895 | 340 | 66 | 91 | 0.211137 | 0.579618 |
| 0.5 | 7217.81 | 2228 | 7 | 143 | 14 | 0.666667 | 0.089172 |

The 0.10 cutoff flags 431 of 2392 test orders (180 per 1,000). Of these, 340 did not cancel (78.9% of flagged orders). The estimated saving versus 0.50 is INR 1,775 per 1,000 orders. Use confirmation messages for the lower intervention band and reserve human calls for the higher band.

## SHAP and artefacts

| Feature | Mean absolute SHAP |
| --- | --- |
| num__distance_km | 0.56810683 |
| num__order_value_inr | 0.56536317 |
| num__rider_load | 0.5393057 |
| cat__payment_mode_cod | 0.4539236 |
| num__promo_used | 0.27421808 |

| Order | Base | Raw log-odds | Contributions | Interpretation |
| --- | --- | --- | --- | --- |
| 107570 | -0.009076548 | 3.5950985 | cat__weather_heavy_rain +1.153, num__distance_km +0.887, cat__payment_mode_cod +0.650 | Heavy rain raises the model’s estimated cancellation risk the most for this order. |
| 110839 | -0.009076548 | -1.4254397 | num__rider_load -0.549, num__rain_distance -0.388, cat__payment_mode_cod -0.346 | The rider's active-order count lowers the model’s estimated cancellation risk the most for this order. |
| 108288 | -0.009076548 | -7.656802 | num__order_value_inr -2.604, num__prep_time_min -1.348, num__rating -1.100 | The order value lowers the model’s estimated cancellation risk the most for this order. |

All additivity checks passed. Pipeline 3521 bytes, SHA-256 58856d5b9d1a4425f44b7304fcb454e833664b0b0a7d4eb1a6e8e7d4ff671168.
