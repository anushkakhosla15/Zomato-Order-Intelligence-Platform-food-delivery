import json
from pathlib import Path

import numpy as np
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.model_selection import cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import LEAKAGE, preprocessing
from src.modeling import cost_at, cost_sweep, load_split, save_pipeline
from src.reporting import report, table

def display_feature(name):
    feature = name.split("__", 1)[-1]
    labels = {
        "weather_heavy_rain": "Heavy rain",
        "rider_load": "The rider's active-order count",
        "order_value_inr": "The order value",
    }
    return labels.get(feature, feature.replace("_", " ").capitalize())


def main():
    train, test = load_split()
    y, yt = train.cancelled, test.cancelled
    ratio = (y == 0).sum() / y.sum()
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    def pipeline(model, linear=False, smote=False):
        steps = preprocessing(train, linear)
        if smote:
            steps.append(("sample", SMOTE(random_state=42)))
        return Pipeline([*steps, ("model", model)])
    candidates = {
      "Logistic": pipeline(LogisticRegression(), True),
      "Weighted logistic": pipeline(LogisticRegression(class_weight="balanced"), True),
      "SMOTE logistic": pipeline(LogisticRegression(), True, True),
      "Weighted forest": pipeline(RandomForestClassifier(n_estimators=100, min_samples_leaf=8, class_weight="balanced", random_state=42, n_jobs=2)),
      "Weighted XGBoost": pipeline(XGBClassifier(n_estimators=120, max_depth=3, scale_pos_weight=ratio, random_state=42, n_jobs=2)),
    }
    metric_names = ["precision", "recall", "f1", "average_precision", "roc_auc"]
    metrics = []
    for name, model in candidates.items():
        scores = cross_validate(model, train, y, cv=cv, scoring=metric_names)
        metrics.append((name, *(scores["test_" + key].mean() for key in metric_names), scores["test_average_precision"].std()))
    ranked = sorted(metrics, key=lambda row: row[4], reverse=True)
    winner = ranked[0][0]
    model = candidates[winner]
    oof = cross_val_predict(model, train, y, cv=cv, method="predict_proba")[:, 1]
    sweep, threshold = cost_sweep(y, oof)
    model.fit(train, y)
    probabilities = model.predict_proba(test)[:, 1]
    size, sha = save_pipeline(model, "models/cancel_pipeline.joblib")
    higher = [row for row in sweep if row[0] >= threshold + .15 - 1e-8]
    high_threshold = min(higher, key=lambda row: (row[1], row[0]))[0] if higher else min(1., threshold+.15)
    Path("models/cancel_threshold.json").write_text(
        json.dumps({"threshold": threshold, "high_threshold": high_threshold}), encoding="utf-8"
    )
    controls, predictions = [], []
    for name in ("Logistic", "Weighted logistic"):
        candidate = candidates[name].fit(train, y)
        p = candidate.predict_proba(test)[:, 1]
        labels = candidate.predict(test)
        tn, fp, fn, tp = confusion_matrix(yt, labels, labels=[0, 1]).ravel()
        manual = (tp / max(tp + fp, 1), tp / max(tp + fn, 1), 2 * tp / max(2 * tp + fp + fn, 1))
        assert np.allclose(manual, precision_recall_fscore_support(yt, labels, average="binary", zero_division=0)[:3])
        controls.append((name, tn, fp, fn, tp, *manual))
        predictions.extend(zip([name]*5, test.order_id.head(5), p[:5], labels[:5]))
    leak = ["refund_issued", "delivery_time_min"]
    clean_logistic = candidates["Logistic"]
    clean_train = clean_logistic[:-1].transform(train)
    clean_test = clean_logistic[:-1].transform(test)
    leaky_train = np.column_stack([clean_train, train[leak].to_numpy()])
    leaky_test = np.column_stack([clean_test, test[leak].to_numpy()])
    inflated = LogisticRegression(max_iter=1000).fit(leaky_train, y).predict_proba(leaky_test)[:, 1]
    clean_auc = roc_auc_score(yt, clean_logistic.predict_proba(test)[:, 1])
    tree_comparison = []
    for depth in (None, 4):
        tree = pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42))
        tree.fit(train, y)
        tree_comparison.append((depth, average_precision_score(y, tree.predict_proba(train)[:, 1]), average_precision_score(yt, tree.predict_proba(test)[:, 1])))
    root = 1 - (y.mean()**2 + (1-y.mean())**2)
    assert abs(root - tree.named_steps["model"].tree_.impurity[0]) < 1e-9
    rules = export_text(tree.named_steps["model"], feature_names=list(tree.named_steps["preprocess"].get_feature_names_out()))
    explainer_pipeline = candidates["Weighted XGBoost"].fit(train, y)
    estimator = explainer_pipeline.named_steps["model"]
    x = explainer_pipeline[:-1].transform(test)
    explanation = shap.TreeExplainer(estimator)(x)
    names = explainer_pipeline.named_steps["preprocess"].get_feature_names_out()
    importance = np.abs(explanation.values).mean(axis=0)
    order = np.argsort(estimator.predict(x, output_margin=True))
    cases = []
    for i in (order[-1], order[len(order)//2], order[0]):
        values = explanation.values[i]
        margin = estimator.predict(x[i:i+1], output_margin=True)[0]
        assert abs(explanation.base_values[i] + values.sum() - margin) < 1e-4
        top = np.argsort(np.abs(values))[-3:][::-1]
        cases.append((test.order_id.iloc[i], explanation.base_values[i], margin,
                      ", ".join(f"{names[j]} {values[j]:+.3f}" for j in top),
                      f"{display_feature(names[top[0]])} {'raises' if values[top[0]] > 0 else 'lowers'} the model’s estimated cancellation risk the most for this order."))
    test_costs = []
    for t in (threshold, .5):
        cost, tn, fp, fn, tp = cost_at(yt, probabilities, t)
        test_costs.append((t, cost, tn, fp, fn, tp, tp/max(tp+fp,1), tp/max(tp+fn,1)))
    _, selected_cost, _, false_alerts, _, true_alerts, _, _ = test_costs[0]
    default_cost = test_costs[1][1]
    alerts = false_alerts + true_alerts
    workload = (
        f"The {threshold:.2f} cutoff flags {alerts} of {len(yt)} test orders "
        f"({1000 * alerts / len(yt):.0f} per 1,000). Of these, {false_alerts} did not cancel "
        f"({false_alerts / max(alerts, 1):.1%} of flagged orders). "
        f"The estimated saving versus 0.50 is INR {default_cost - selected_cost:,.0f} per 1,000 orders. "
        "Use confirmation messages for the lower intervention band and reserve human calls for the higher band."
    )
    ap = average_precision_score(yt, probabilities)
    report("reports/partB_cancel_risk.md", "Cancellation risk", [
      ("Framing", f"Positive class is cancellation. Training positives {y.sum()} of {len(y)} and test positives {yt.sum()} of {len(yt)}. Never-cancelled accuracy {1-yt.mean():.2%}, no-skill precision-recall AUC {yt.mean():.4f}. Accuracy rewards predicting the majority and ROC-AUC can hide false-alert burden with many negatives. Precision-recall AUC measures how well positive orders are surfaced. Clean logistic test ROC-AUC {clean_auc:.4f}. Adding refund_issued and delivery_time_min to the same order-time features changes test ROC-AUC to {roc_auc_score(yt, inflated):.4f}. Both fields are observed after order placement and excluded from model selection and serving."),
      ("Feature register", table(["Column", "Decision"], LEAKAGE)),
      ("Diagnostics", table(["Logistic", "TN", "FP", "FN", "TP", "Precision", "Recall", "F1"], controls) + "\n\n" + table(["Model", "Order", "Probability", "Label"], predictions)),
      ("Stratified five-fold comparison", table(["Model", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC", "PR-AUC SD"], metrics) + f"\n\nSelected {winner}. The mean PR-AUC lead was {ranked[0][4]-ranked[1][4]:.4f}, versus a winner fold SD of {ranked[0][6]:.4f}. {'This is a near-tie.' if ranked[0][4]-ranked[1][4] < ranked[0][6] else 'The lead meets or exceeds one fold SD.'} Final test PR-AUC {ap:.4f}."),
      ("Tree", table(["Maximum depth", "Train PR-AUC", "Test PR-AUC"], tree_comparison) + f"\n\nThe train–test gap changed from {tree_comparison[0][1]-tree_comparison[0][2]:.3f} to {tree_comparison[1][1]-tree_comparison[1][2]:.3f}. Root Gini {root:.8f}.\n\n```text\n{rules}```"),
      ("Out-of-fold cost and held-out comparison", table(["Threshold", "INR per 1,000", "TN", "FP", "FN", "TP"], sweep) + "\n\n" + table(["Threshold", "INR per 1,000", "TN", "FP", "FN", "TP", "Precision", "Recall"], test_costs) + "\n\n" + workload),
      ("SHAP and artefacts", table(["Feature", "Mean absolute SHAP"], [(names[i], importance[i]) for i in np.argsort(importance)[-5:][::-1]]) + "\n\n" + table(["Order", "Base", "Raw log-odds", "Contributions", "Interpretation"], cases) + f"\n\nAll additivity checks passed. Pipeline {size} bytes, SHA-256 {sha}."),
    ])
    print(f"Cancel: {winner}, PR-AUC {ap:.4f}, threshold {threshold:.2f}; confusion-derived metrics, Gini and three SHAP checks passed")

if __name__ == "__main__":
    main()
