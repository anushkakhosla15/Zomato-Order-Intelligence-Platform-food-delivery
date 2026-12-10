# ETA model card

## Intended use

Estimate order delivery time in minutes from synthetic order-time inputs.

## Training data and metrics

Trained on 9568 synthetic orders. Held-out RMSE 4.917 minutes.

| City | Orders | RMSE |
| --- | --- | --- |
| Bengaluru | 518 | 4.6192 |
| Delhi | 450 | 4.7389 |
| Hyderabad | 426 | 4.92756 |
| Mumbai | 525 | 4.82141 |
| Pune | 473 | 5.46685 |

## Limitations and ethics

Synthetic performance does not establish production accuracy. Prep time and rider load are assumed available. Use a range for uncertain estimates and alert operators to city-level discrepancies.
