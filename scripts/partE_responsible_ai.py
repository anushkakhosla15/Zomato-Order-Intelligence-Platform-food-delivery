import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from app.support import read_json
from mlops.drift import compare, shifted
from src.modeling import load_split
from src.reporting import report, table

def main():
    train, test = load_split()
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    settings = read_json("models/cancel_threshold.json")
    threshold, high = settings["threshold"], settings["high_threshold"]
    predictions = cancel.predict_proba(test)[:,1]
    truth = test.cancelled.to_numpy().astype(bool)
    flags = predictions >= threshold
    fairness, eta_groups = [], []
    eta_prediction = eta.predict(test)
    for city in sorted(test.city.unique()):
        group = test.city.eq(city).to_numpy()
        positives = truth[group]
        selected = flags[group]
        tp, fp = (selected & positives).sum(), (selected & ~positives).sum()
        fairness.append((city, positives.sum(), selected.mean(), tp/max(positives.sum(),1), fp/max((~positives).sum(),1), tp/max(selected.sum(),1)))
        eta_groups.append((city, group.sum(), root_mean_squared_error(test.delivery_time_min[group], eta_prediction[group])))
    dp = np.ptp([row[2] for row in fairness])
    eo = np.ptp([row[3] for row in fairness])
    rates = [row[2] for row in fairness]
    ratio = min(rates)/max(rates) if max(rates) else 1
    privacy = []
    for file in ["orders", "restaurants", "customers", "anomaly_truth", "interactions", "tickets", "help_center", "golden_set"]:
        extension = ".json" if file in {"help_center", "golden_set"} else ".csv"
        filename = file + extension
        path = "data/" + filename
        fields = read_json(path)[0].keys() if extension == ".json" else pd.read_csv(path, nrows=0).columns
        for field in fields:
            if field in {"customer_id", "user_id", "ticket_id", "order_id", "restaurant_id"}:
                decision = "Direct identifier in the source system"
            elif field in {"order_ts", "city", "text", "payment_mode", "order_value_inr", "distance_km", "monthly_orders",
                           "avg_order_value_inr", "promo_share", "late_night_share", "items", "rating"} and file not in {"help_center"}:
                decision = "Quasi-identifier in combination"
            else:
                decision = "Non-identifying"
            privacy.append((filename, field, decision))
    bands = [("Below threshold", ~flags, "No action", 0), ("Threshold to high", flags & (predictions < high), "Confirmation message", 15),
             ("High and above", predictions >= high, "Human support call", 15)]
    oversight = [(name, action, int(mask.sum()), 1000*mask.mean(), charge*1000*(mask & ~truth).mean() + (120*1000*(mask & truth).mean() if charge == 0 else 0)) for name,mask,action,charge in bands]
    drift_header = ["Feature", "Bins", "KS", "p-value", "PSI", "Status"]
    normal, altered = compare(train, test), compare(train, shifted(test))
    assert max(row[4] for row in normal) <= .2 and next(row[4] for row in altered if row[0] == "distance_km") > .2
    fairness_table = table(["City", "Positive orders", "Selection rate", "TPR", "FPR", "Precision"], fairness)
    report("reports/partE_serving_and_responsible_ai.md", "Serving and responsible AI", [
      ("Serving", "Start Uvicorn from the repository root. The saved modelling pipelines transform API orders and the service applies the saved cancellation threshold. See docs/verification_log.md for executed checks."),
      ("Unshifted drift", table(drift_header, normal)),
      ("Shifted drift", table(drift_header, altered) + "\n\nInvestigate significant PSI for repeated windows and validate data capture before retraining. Retrain only if drift persists and labelled performance or cost degrades, then re-run release gates."),
      ("City fairness", fairness_table + f"\n\nDemographic parity difference {dp:.4f}, equal opportunity difference {eo:.4f}, selection ratio {ratio:.4f} ({'flagged' if ratio < .8 else 'passes the 0.80 screen'}). Few positive orders per city make TPR estimates noisy. Collect more labelled outcomes and then consider threshold calibration with a fairness constraint, which may increase aggregate contact cost."),
      ("Privacy", table(["File", "Field", "Classification"], privacy) + "\n\nPseudonymisation replaces identifiers with tokens that can still be linked with additional information. Anonymisation removes reasonably usable routes to identifying an individual. Prediction logging omits identifiers because operational monitoring can use aggregated outputs without linking events to customers."),
      ("Human oversight", f"Lower cutoff {threshold:.2f}; upper cutoff {high:.2f}, chosen by minimum training cost among sweep thresholds at least 0.15 higher where available. The upper band prioritises limited human capacity. Both intervention bands use the brief's ₹15 false-alert proxy because separate messaging and call costs were unspecified.\n\n" + table(["Band", "Action", "Orders", "Per 1,000", "Cost contribution INR per 1,000"], oversight)),
    ])
    distance = test.distance_km
    eta_bands = []
    for label, mask in (
        ("Short (≤3 km)", distance.le(3)),
        ("Medium (>3 to 7 km)", distance.gt(3) & distance.le(7)),
        ("Long (>7 km)", distance.gt(7)),
        ("Distance missing", distance.isna()),
    ):
        rmse = root_mean_squared_error(test.delivery_time_min[mask], eta_prediction[mask]) if mask.any() else "N/A"
        eta_bands.append((label, int(mask.sum()), rmse))
    report("docs/model_card_eta.md", "ETA model card", [
       ("Intended use", "Estimate order delivery time in minutes from synthetic order-time inputs."),
       ("Training data and metrics", f"Trained on {len(train)} synthetic orders. Held-out RMSE {root_mean_squared_error(test.delivery_time_min, eta_prediction):.3f} minutes.\n\n" + table(["City", "Orders", "RMSE"], eta_groups)),
       ("Distance-band performance", table(["Distance band", "Orders", "RMSE (minutes)"], eta_bands)),
       ("Limitations and ethics", "Synthetic results need validation on real orders. Use wider windows when distance is missing or the trip is long. Monitor errors by city and avoid using uncertain ETA estimates as the sole basis for rider performance decisions."),
    ])
    report("docs/model_card_cancel_risk.md", "Cancellation model card", [
       ("Intended use", "Prioritise voluntary order confirmation and human follow-up."),
       ("Training data and metrics", f"Trained on {len(train)} synthetic orders with prevalence {train.cancelled.mean():.2%}. Test PR-AUC {average_precision_score(truth,predictions):.4f}. At the operating threshold of {threshold:.2f}, overall precision is {(truth & flags).sum()/max(flags.sum(), 1):.3f} and recall is {(truth & flags).sum()/truth.sum():.3f}.\n\n" + fairness_table),
       ("Limitations and ethics", "Test precision is roughly one true cancellation per five flags. Validate probability calibration and city-level false alerts before using the score on real orders. Use it for voluntary confirmation or human follow-up. Decisions to cancel orders, deny service, or penalise customers or riders require independent evidence."),
    ])
    report("docs/decisions.md", "Decisions and risks", [
       ("Threshold selection", "Context: false negatives cost more than false positives. Decision: tune on out-of-fold cost. Consequence: contact volume depends on the saved threshold and cost assumptions."),
       ("Unified features", "Context: API and offline training must agree. Decision: save preprocessing with the model. Consequence: feature changes require a new release and offline/API parity checks."),
       ("Logging", "Context: raw inputs can link events to people. Decision: log predictions and timing without request payloads. Consequence: investigation relies on aggregate monitoring and generated test cases."),
       ("Risk register", table(["Risk", "Control"], [("Synthetic-to-real shift", "Validate performance on labelled production-like samples before deployment"), ("High alert volume", "Monitor flag share and route the highest band to staff"), ("Unsupported advice", "Ground replies in retrieved text and allow human escalation")])),
    ])
    print(f"Responsible AI: five-city selection ratio {ratio:.4f}; shifted distance PSI {altered[2][4]:.4f}")

if __name__ == "__main__":
    main()
