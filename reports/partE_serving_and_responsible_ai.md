# Serving and responsible AI

## Serving

Start Uvicorn from the repository root. The saved modelling pipelines transform API orders and the service applies the saved cancellation threshold. See docs/verification_log.md for executed checks.

## Unshifted drift

| Feature | Bins | KS | p-value | PSI | Status |
| --- | --- | --- | --- | --- | --- |
| items | 6 | 0.00804766 | 0.99962 | 0.000743792 | no drift |
| order_value_inr | 10 | 0.0132734 | 0.886114 | 0.00167648 | no drift |
| distance_km | 10 | 0.0141768 | 0.847073 | 0.00308518 | no drift |
| prep_time_min | 10 | 0.0143605 | 0.832381 | 0.00297127 | no drift |
| rider_load | 5 | 0.00476866 | 1 | 0.000899002 | no drift |
| promo_used | 1 | 0.00804766 | 0.99962 | 0 | no drift |
| weather (including missing) | 4 | n/a | n/a | 0.000681698 | no drift |

## Shifted drift

| Feature | Bins | KS | p-value | PSI | Status |
| --- | --- | --- | --- | --- | --- |
| items | 6 | 0.00804766 | 0.99962 | 0.000743792 | no drift |
| order_value_inr | 10 | 0.0132734 | 0.886114 | 0.00167648 | no drift |
| distance_km | 10 | 0.617845 | 3.40905e-321 | 4.89389 | significant drift |
| prep_time_min | 10 | 0.0143605 | 0.832381 | 0.00297127 | no drift |
| rider_load | 5 | 0.00476866 | 1 | 0.000899002 | no drift |
| promo_used | 1 | 0.00804766 | 0.99962 | 0 | no drift |
| weather (including missing) | 4 | n/a | n/a | 0.232559 | significant drift |

Investigate significant PSI for repeated windows and validate data capture before retraining. Retrain only if drift persists and labelled performance or cost degrades, then re-run release gates.

## City fairness

| City | Positive orders | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- |
| Bengaluru | 33 | 0.187259 | 0.545455 | 0.162887 | 0.185567 |
| Delhi | 25 | 0.148889 | 0.52 | 0.127059 | 0.19403 |
| Hyderabad | 29 | 0.173709 | 0.689655 | 0.13602 | 0.27027 |
| Mumbai | 29 | 0.222857 | 0.655172 | 0.197581 | 0.162393 |
| Pune | 41 | 0.160677 | 0.512195 | 0.127315 | 0.276316 |

Demographic parity difference 0.0740, equal opportunity difference 0.1775, selection ratio 0.6681 (flagged). Few positive orders per city make TPR estimates noisy. Collect more labelled outcomes and then consider threshold calibration with a fairness constraint, which may increase aggregate contact cost.

## Privacy

| File | Field | Classification |
| --- | --- | --- |
| orders.csv | order_id | Direct identifier in the source system |
| orders.csv | customer_id | Direct identifier in the source system |
| orders.csv | restaurant_id | Direct identifier in the source system |
| orders.csv | order_ts | Quasi-identifier in combination |
| orders.csv | city | Quasi-identifier in combination |
| orders.csv | items | Quasi-identifier in combination |
| orders.csv | order_value_inr | Quasi-identifier in combination |
| orders.csv | distance_km | Quasi-identifier in combination |
| orders.csv | prep_time_min | Non-identifying |
| orders.csv | rider_load | Non-identifying |
| orders.csv | weather | Non-identifying |
| orders.csv | payment_mode | Quasi-identifier in combination |
| orders.csv | promo_used | Non-identifying |
| orders.csv | delivery_time_min | Non-identifying |
| orders.csv | cancelled | Non-identifying |
| orders.csv | refund_issued | Non-identifying |
| restaurants.csv | restaurant_id | Direct identifier in the source system |
| restaurants.csv | cuisine | Non-identifying |
| restaurants.csv | rating | Quasi-identifier in combination |
| restaurants.csv | avg_prep_min | Non-identifying |
| restaurants.csv | price_tier | Non-identifying |
| customers.csv | customer_id | Direct identifier in the source system |
| customers.csv | city | Quasi-identifier in combination |
| customers.csv | monthly_orders | Quasi-identifier in combination |
| customers.csv | avg_order_value_inr | Quasi-identifier in combination |
| customers.csv | promo_share | Quasi-identifier in combination |
| customers.csv | late_night_share | Quasi-identifier in combination |
| anomaly_truth.csv | order_id | Direct identifier in the source system |
| interactions.csv | user_id | Direct identifier in the source system |
| interactions.csv | restaurant_id | Direct identifier in the source system |
| interactions.csv | rating | Quasi-identifier in combination |
| tickets.csv | ticket_id | Direct identifier in the source system |
| tickets.csv | text | Quasi-identifier in combination |
| tickets.csv | category | Non-identifying |
| help_center.json | doc_id | Non-identifying |
| help_center.json | text | Non-identifying |
| golden_set.json | question | Non-identifying |
| golden_set.json | expected_doc_id | Non-identifying |

Pseudonymisation replaces identifiers with tokens that can still be linked with additional information. Anonymisation removes reasonably usable routes to identifying an individual. Prediction logging omits identifiers because operational monitoring can use aggregated outputs without linking events to customers.

## Human oversight

Lower cutoff 0.10; upper cutoff 0.25, chosen by minimum training cost among sweep thresholds at least 0.15 higher where available. The upper band prioritises limited human capacity. Both intervention bands use the brief's ₹15 false-alert proxy because separate messaging and call costs were unspecified.

| Band | Action | Orders | Per 1,000 | Cost contribution INR per 1,000 |
| --- | --- | --- | --- | --- |
| Below threshold | No action | 1961 | 819.816 | 3311.04 |
| Threshold to high | Confirmation message | 317 | 132.525 | 1693.14 |
| High and above | Human support call | 114 | 47.6589 | 438.963 |
