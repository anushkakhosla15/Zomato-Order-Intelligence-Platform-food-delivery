# Delivery-time regression

## Result

Target delivery_time_min. Baseline RMSE 14.75 min. Final Lasso RMSE 4.92 min, MAE 3.53 min, improvement 66.7% against a 30% goal. A typical absolute miss is approximately 3.5 minutes.

## Availability and leakage

| Column | Decision or prediction-time assumption |
| --- | --- |
| order_id | Transaction identifier |
| customer_id | Customer identifier |
| delivery_time_min | ETA target and future information for cancellation |
| cancelled | Cancellation target and future information for ETA |
| refund_issued | Observed after the outcome |
| is_value_outlier | Derived audit field; numerical order value is already supplied |
| prep_time_min | Use the kitchen estimate available at scoring. Actual preparation duration is only known later. |
| rider_load | Use the current active-order count for the assigned rider or dispatch candidate at scoring. Later assignments and completions are future information. |

Training-only restaurant frequencies use no outcomes. Numeric and categorical transforms refit inside each training fold.

## Linear checks

Rank 31/31. Numeric coefficients measure minutes per standard deviation. Categorical reference levels: city = Bengaluru, weather = clear, payment_mode = card, cuisine = Biryani, distance_band = long.

| Feature | Minutes | Interpretation |
| --- | --- | --- |
| cat__weather_heavy_rain | 14.0821 | weather: heavy_rain versus clear predicts 14.08 minutes longer, holding other model inputs fixed. |
| num__distance_km | 10.9924 | One standard deviation higher in distance_km predicts 10.99 minutes longer, holding other model inputs fixed. |
| cat__weather_rain | 6.01361 | weather: rain versus clear predicts 6.01 minutes longer, holding other model inputs fixed. |

Lasso zeroed 7 features: num__items, num__price_tier, num__hour_sin, cat__city_Mumbai, cat__payment_mode_cod, cat__payment_mode_wallet, cat__cuisine_Pizza. A zeroed dummy has no fitted difference from its reference category. L1 can put coefficients at exactly zero due to the corner in its penalty, while L2 shrinks them smoothly.

## Training cross-validation

| Model | Parameters | CV RMSE | SD | Validation RMSE |
| --- | --- | --- | --- | --- |
| Linear | {} | 4.79299 | 0.147198 | 4.78713 |
| KNN | {"model__n_neighbors": 3} | 7.65421 | 0.157675 | 7.72522 |
| KNN | {"model__n_neighbors": 5} | 7.18269 | 0.189557 | 7.24121 |
| KNN | {"model__n_neighbors": 7} | 7.02453 | 0.213096 | 7.03987 |
| KNN | {"model__n_neighbors": 9} | 6.95079 | 0.218602 | 6.93867 |
| KNN | {"model__n_neighbors": 11} | 6.91011 | 0.220077 | 6.90889 |
| KNN | {"model__n_neighbors": 13} | 6.90431 | 0.231035 | 6.88769 |
| KNN | {"model__n_neighbors": 15} | 6.89054 | 0.222638 | 6.851 |
| KNN | {"model__n_neighbors": 17} | 6.90237 | 0.23504 | 6.83353 |
| KNN | {"model__n_neighbors": 19} | 6.91511 | 0.222201 | 6.84909 |
| KNN | {"model__n_neighbors": 21} | 6.91363 | 0.232565 | 6.81886 |
| KNN | {"model__n_neighbors": 23} | 6.9211 | 0.243006 | 6.81462 |
| KNN | {"model__n_neighbors": 25} | 6.94489 | 0.234068 | 6.84717 |
| KNN | {"model__n_neighbors": 27} | 6.96204 | 0.233588 | 6.85807 |
| KNN | {"model__n_neighbors": 29} | 6.98576 | 0.228735 | 6.87013 |
| KNN | {"model__n_neighbors": 31} | 7.00328 | 0.223413 | 6.88882 |
| Ridge | {"model__alpha": 0.0001} | 4.79299 | 0.147198 | 4.78713 |
| Ridge | {"model__alpha": 0.001} | 4.79299 | 0.147198 | 4.78713 |
| Ridge | {"model__alpha": 0.01} | 4.79299 | 0.147199 | 4.78712 |
| Ridge | {"model__alpha": 0.1} | 4.79299 | 0.147212 | 4.78709 |
| Ridge | {"model__alpha": 1.0} | 4.79297 | 0.147343 | 4.78673 |
| Ridge | {"model__alpha": 10.0} | 4.79408 | 0.148638 | 4.78446 |
| Ridge | {"model__alpha": 100.0} | 4.86446 | 0.158663 | 4.83014 |
| Ridge | {"model__alpha": 1000.0} | 5.4677 | 0.169486 | 5.37069 |
| Lasso | {"model__alpha": 0.0001} | 4.79295 | 0.1472 | 4.787 |
| Lasso | {"model__alpha": 0.001} | 4.79263 | 0.14729 | 4.78589 |
| Lasso | {"model__alpha": 0.01} | 4.79175 | 0.148123 | 4.77893 |
| Lasso | {"model__alpha": 0.1} | 4.84436 | 0.159088 | 4.81129 |
| Lasso | {"model__alpha": 1.0} | 5.98994 | 0.165084 | 5.97799 |
| Lasso | {"model__alpha": 10.0} | 13.5031 | 0.313048 | 13.2688 |
| Lasso | {"model__alpha": 100.0} | 14.5551 | 0.291251 | 14.3093 |
| Lasso | {"model__alpha": 1000.0} | 14.5551 | 0.291251 | 14.3093 |
| ElasticNet | {"model__alpha": 0.0001} | 4.79296 | 0.147254 | 4.78691 |
| ElasticNet | {"model__alpha": 0.001} | 4.79294 | 0.147798 | 4.78523 |
| ElasticNet | {"model__alpha": 0.01} | 4.80939 | 0.153115 | 4.78787 |
| ElasticNet | {"model__alpha": 0.1} | 5.16781 | 0.170867 | 5.09549 |
| ElasticNet | {"model__alpha": 1.0} | 7.11554 | 0.188482 | 6.98344 |
| ElasticNet | {"model__alpha": 10.0} | 13.6224 | 0.279799 | 13.419 |
| ElasticNet | {"model__alpha": 100.0} | 14.5551 | 0.291251 | 14.3093 |
| ElasticNet | {"model__alpha": 1000.0} | 14.5551 | 0.291251 | 14.3093 |
| Random forest | {} | 5.36635 | 0.123209 | 5.3139 |
| XGBoost | {"model__n_estimators": 180, "model__max_depth": 5, "model__learning_rate": 0.12} | 5.06703 | 0.133857 | 5.102 |
| XGBoost | {"model__n_estimators": 120, "model__max_depth": 2, "model__learning_rate": 0.08} | 5.0681 | 0.173856 | 5.0272 |
| XGBoost | {"model__n_estimators": 180, "model__max_depth": 2, "model__learning_rate": 0.12} | 4.90903 | 0.147837 | 4.88884 |
| XGBoost | {"model__n_estimators": 80, "model__max_depth": 4, "model__learning_rate": 0.12} | 4.96914 | 0.132518 | 4.98916 |
| XGBoost | {"model__n_estimators": 120, "model__max_depth": 3, "model__learning_rate": 0.08} | 4.94495 | 0.145321 | 4.92894 |
| XGBoost | {"model__n_estimators": 120, "model__max_depth": 4, "model__learning_rate": 0.12} | 4.96788 | 0.137552 | 5.01051 |
| XGBoost | {"model__n_estimators": 80, "model__max_depth": 5, "model__learning_rate": 0.08} | 5.00059 | 0.127164 | 4.99086 |
| XGBoost | {"model__n_estimators": 80, "model__max_depth": 2, "model__learning_rate": 0.08} | 5.45926 | 0.203023 | 5.37197 |
| XGBoost | {"model__n_estimators": 180, "model__max_depth": 4, "model__learning_rate": 0.04} | 4.97057 | 0.128964 | 4.97996 |
| XGBoost | {"model__n_estimators": 180, "model__max_depth": 3, "model__learning_rate": 0.08} | 4.91854 | 0.135616 | 4.92942 |
| XGBoost | {"model__n_estimators": 80, "model__max_depth": 5, "model__learning_rate": 0.04} | 5.26307 | 0.149102 | 5.21223 |
| XGBoost | {"model__n_estimators": 120, "model__max_depth": 5, "model__learning_rate": 0.12} | 5.0356 | 0.12035 | 5.06212 |
| XGBoost | {"model__n_estimators": 80, "model__max_depth": 2, "model__learning_rate": 0.04} | 6.85909 | 0.221314 | 6.71151 |
| XGBoost | {"model__n_estimators": 120, "model__max_depth": 3, "model__learning_rate": 0.04} | 5.32155 | 0.170793 | 5.25364 |
| XGBoost | {"model__n_estimators": 180, "model__max_depth": 3, "model__learning_rate": 0.12} | 4.92353 | 0.135251 | 4.94127 |
| XGBoost | {"model__n_estimators": 80, "model__max_depth": 3, "model__learning_rate": 0.08} | 5.07542 | 0.16425 | 5.02582 |
| XGBoost | {"model__n_estimators": 120, "model__max_depth": 4, "model__learning_rate": 0.08} | 4.94953 | 0.11723 | 4.97402 |
| XGBoost | {"model__n_estimators": 180, "model__max_depth": 3, "model__learning_rate": 0.04} | 5.01817 | 0.149118 | 4.99125 |
| XGBoost | {"model__n_estimators": 180, "model__max_depth": 5, "model__learning_rate": 0.04} | 4.98759 | 0.132809 | 4.99086 |
| XGBoost | {"model__n_estimators": 120, "model__max_depth": 2, "model__learning_rate": 0.04} | 5.96109 | 0.209334 | 5.83169 |

## Ensembles

Forest OOB R² 0.8652, validation R² 0.8621, test R² 0.8613. XGBoost early-stopped validation best iteration 16.

Impurity reduction

| Feature | Importance |
| --- | --- |
| num__distance_km | 0.679675 |
| num__prep_time_min | 0.150472 |
| num__rain_distance | 0.0591461 |
| num__rider_load | 0.0245018 |
| num__peak | 0.0233204 |

Permutation

| Feature | Importance |
| --- | --- |
| num__distance_km | 10.1858 |
| num__prep_time_min | 3.35798 |
| num__rain_distance | 1.5397 |
| num__peak | 0.716888 |
| num__rider_load | 0.670742 |

Impurity credits training splits, while permutation tests dependence on each feature on held-out rows.

## Residuals and artefact

Mean -0.05, standard deviation 4.92 minutes.

| Segment | Rows | RMSE | Residual SD |
| --- | --- | --- | --- |
| Bengaluru | 518 | 4.6192 | 4.62344 |
| Delhi | 450 | 4.7389 | 4.74298 |
| Hyderabad | 426 | 4.92756 | 4.9332 |
| Mumbai | 525 | 4.82141 | 4.82595 |
| Pune | 473 | 5.46685 | 5.46003 |
| Distance missing | 91 | 13.7893 | 13.8369 |
| Long >7 | 330 | 5.58566 | 5.58757 |
| Medium 3–7 | 1021 | 4.19898 | 4.19312 |
| Short ≤3 | 950 | 3.58969 | 3.59155 |

Distance missing has the highest segment RMSE, so estimates there warrant a wider time range. The model relies on prediction-time prep and load estimates and was evaluated on synthetic orders. Artefact size 3428 bytes, SHA-256 f96f30541e6f8cf422b4b291b39ac1d238ed2d533ce50f47b789b4a9c6641b45. Load joblib files only from trusted sources.

Use a wider estimated arrival window for longer trips and validate coverage before presenting the window as a probability.

Residual spread is higher for long trips than for short trips. The API logs ETA confidence as the aggregate validation share within ten minutes (96.7%).
