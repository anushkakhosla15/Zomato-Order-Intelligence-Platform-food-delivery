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

## Distance-band performance

| Distance band | Orders | RMSE (minutes) |
| --- | --- | --- |
| Short (≤3 km) | 950 | 3.58969 |
| Medium (>3 to 7 km) | 1021 | 4.19898 |
| Long (>7 km) | 330 | 5.58566 |
| Distance missing | 91 | 13.7893 |

## Limitations and ethics

Synthetic results need validation on real orders. Use wider windows when distance is missing or the trip is long. Monitor errors by city and avoid using uncertain ETA estimates as the sole basis for rider performance decisions.
