# Cancellation model card

## Intended use

Prioritise voluntary order confirmation and human follow-up.

## Training data and metrics

Trained on 9568 synthetic orders with prevalence 6.54%. Test PR-AUC 0.3330. At the operating threshold of 0.10, overall precision is 0.211 and recall is 0.580.

| City | Positive orders | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- |
| Bengaluru | 33 | 0.187259 | 0.545455 | 0.162887 | 0.185567 |
| Delhi | 25 | 0.148889 | 0.52 | 0.127059 | 0.19403 |
| Hyderabad | 29 | 0.173709 | 0.689655 | 0.13602 | 0.27027 |
| Mumbai | 29 | 0.222857 | 0.655172 | 0.197581 | 0.162393 |
| Pune | 41 | 0.160677 | 0.512195 | 0.127315 | 0.276316 |

## Limitations and ethics

Test precision is roughly one true cancellation per five flags. Validate probability calibration and city-level false alerts before using the score on real orders. Use it for voluntary confirmation or human follow-up. Decisions to cancel orders, deny service, or penalise customers or riders require independent evidence.
