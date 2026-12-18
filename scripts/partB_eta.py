import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import CAT, LEAKAGE, preprocessing
from src.modeling import digest, load_split, save_pipeline
from src.reporting import report, table
from pathlib import Path

def main():
    train, test = load_split()
    y, yt = train.delivery_time_min, test.delivery_time_min
    fit, val = train_test_split(train, test_size=.2, random_state=42)
    cv = KFold(5, shuffle=True, random_state=42)
    scoring = "neg_root_mean_squared_error"
    version = digest("data/train.csv")
    runs, candidates = [], []
    def pipeline(model, linear=False):
        return Pipeline([*preprocessing(train, linear), ("model", model)])
    def record(model, params, mean, sd, name):
        validation_model = clone(model).set_params(**params).fit(fit, fit.delivery_time_min)
        val_rmse = root_mean_squared_error(val.delivery_time_min, validation_model.predict(val))
        row = [str(len(runs) + 1), name, version, json.dumps(params), mean, sd, val_rmse, "", "", "", "Training folds"]
        runs.append(row)
        candidates.append((mean, val_rmse, clone(model).set_params(**params), row))
    def single(model, name):
        scores = -cross_val_score(model, train, y, cv=cv, scoring=scoring, n_jobs=1)
        record(model, {}, scores.mean(), scores.std(), name)
    def search(model, params, name, random=False):
        config = dict(cv=cv, scoring=scoring, refit=False, n_jobs=1)
        searcher = RandomizedSearchCV(model, params, n_iter=20, random_state=42, **config) if random else GridSearchCV(model, params, **config)
        results = searcher.fit(train, y).cv_results_
        for params, mean, sd in zip(results["params"], results["mean_test_score"], results["std_test_score"]):
            record(model, params, -mean, sd, name)
    linear = pipeline(LinearRegression(), True)
    single(linear, "Linear")
    search(pipeline(KNeighborsRegressor()), {"model__n_neighbors": list(range(3, 32, 2))}, "KNN")
    for model in (Ridge(), Lasso(max_iter=10000), ElasticNet(max_iter=10000)):
        search(pipeline(model, True), {"model__alpha": np.logspace(-4, 3, 8).tolist()}, type(model).__name__)
    forest = pipeline(RandomForestRegressor(n_estimators=100, min_samples_leaf=10, oob_score=True, random_state=42, n_jobs=2))
    single(forest, "Random forest")
    xgb = pipeline(XGBRegressor(random_state=42, n_jobs=2))
    search(xgb, {"model__n_estimators": [80, 120, 180], "model__max_depth": [2, 3, 4, 5], "model__learning_rate": [.04, .08, .12]}, "XGBoost", True)
    _, _, selected, chosen = min(candidates, key=lambda candidate: candidate[:2])
    validation_prediction = clone(selected).fit(fit, fit.delivery_time_min).predict(val)
    validation_confidence = float(np.mean(np.abs(validation_prediction - val.delivery_time_min) <= 10))
    selected.fit(train, y)
    selected.eta_confidence_ = validation_confidence
    prediction = selected.predict(test)
    rmse = root_mean_squared_error(yt, prediction)
    mae = mean_absolute_error(yt, prediction)
    baseline = root_mean_squared_error(yt, np.full(len(yt), y.mean()))
    final = ["FINAL", *chosen[1:7], rmse, mae, r2_score(yt, prediction), "Selected by mean training CV RMSE"]
    Path("experiments").mkdir(exist_ok=True)
    pd.DataFrame([*runs, final], columns="run_id model data_version params_json cv_rmse_mean cv_rmse_std val_rmse test_rmse test_mae test_r2 notes".split()).to_csv("experiments/experiment_log.csv", index=False, lineterminator="\n")
    linear.fit(train, y)
    x = linear[:-1].transform(train)
    rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(x)), x]))
    assert rank == x.shape[1] + 1, (rank, x.shape[1] + 1)
    names = linear.named_steps["preprocess"].get_feature_names_out()
    coefficient = linear.named_steps["model"].coef_
    lasso = min((c for c in candidates if c[3][1] == "Lasso"), key=lambda c: c[0])[2].fit(train, y)
    zeros = names[lasso.named_steps["model"].coef_ == 0]
    forest.fit(fit, fit.delivery_time_min)
    forest_model = forest.named_steps["model"]
    fx = forest[:-1].transform(val)
    f_names = forest.named_steps["preprocess"].get_feature_names_out()
    permutation = permutation_importance(forest_model, fx, val.delivery_time_min, random_state=42, scoring=scoring)
    def top(names, values):
        return table(["Feature", "Importance"], [(names[i], values[i]) for i in np.argsort(values)[-5:][::-1]])
    early = XGBRegressor(n_estimators=400, early_stopping_rounds=15, random_state=42, n_jobs=2)
    early.fit(forest[:-1].transform(fit), fit.delivery_time_min, eval_set=[(fx, val.delivery_time_min)], verbose=False)
    residual = yt.to_numpy() - prediction
    bands = pd.cut(test.distance_km, [-np.inf, 3, 7, np.inf], labels=["Short ≤3", "Medium 3–7", "Long >7"]).astype(object).fillna("Distance missing")
    segments = []
    for groups in (test.city, bands):
        for name in sorted(groups.unique()):
            errors = residual[groups.eq(name).to_numpy()]
            segments.append((name, len(errors), np.sqrt(np.mean(errors**2)), errors.std(ddof=1)))
    worst = max(segments, key=lambda row: row[2])
    distance_errors = {row[0]: row[3] for row in segments}
    grows = distance_errors["Long >7"] > distance_errors["Short ≤3"]
    size, sha = save_pipeline(selected, "models/eta_pipeline.joblib")
    assert len(selected.predict(test.head())) == 5
    encoder = linear.named_steps['preprocess'].named_transformers_['cat']['encode']
    references = ', '.join(f'{feature} = {levels[0]}' for feature, levels in zip(CAT, encoder.categories_))
    reference_by_dummy = {
        f"cat__{feature}_{level}": (feature, level, levels[0])
        for feature, levels in zip(CAT, encoder.categories_)
        for level in levels[1:]
    }
    coefficient_rows = []
    for i in np.argsort(abs(coefficient))[-3:][::-1]:
        name, value = names[i], coefficient[i]
        direction = "longer" if value >= 0 else "shorter"
        if name in reference_by_dummy:
            feature, level, reference = reference_by_dummy[name]
            comparison = f"{feature}: {level} versus {reference}"
        else:
            comparison = f"One standard deviation higher in {name.removeprefix('num__')}"
        coefficient_rows.append((name, value, f"{comparison} predicts {abs(value):.2f} minutes {direction}, holding other model inputs fixed."))
    report("reports/partB_eta_model.md", "Delivery-time regression", [
      ("Result", f"Target delivery_time_min. Baseline RMSE {baseline:.2f} min. Final {chosen[1]} RMSE {rmse:.2f} min, MAE {mae:.2f} min, improvement {(1-rmse/baseline):.1%} against a 30% goal. A typical absolute miss is approximately {mae:.1f} minutes."),
      ("Availability and leakage", table(["Column", "Decision or prediction-time assumption"], LEAKAGE) + "\n\nTraining-only restaurant frequencies use no outcomes. Numeric and categorical transforms refit inside each training fold."),
      ("Linear checks", f"Rank {rank}/{x.shape[1]+1}. Numeric coefficients measure minutes per standard deviation. Categorical reference levels: {references}.\n\n" + table(["Feature", "Minutes", "Interpretation"], coefficient_rows) + f"\n\nLasso zeroed {len(zeros)} features: {', '.join(zeros)}. A zeroed dummy has no fitted difference from its reference category. L1 can put coefficients at exactly zero due to the corner in its penalty, while L2 shrinks them smoothly."),
      ("Training cross-validation", table(["Model", "Parameters", "CV RMSE", "SD", "Validation RMSE"], [row[1:2]+row[3:7] for row in runs])),
      ("Ensembles", f"Forest OOB R² {forest_model.oob_score_:.4f}, validation R² {r2_score(val.delivery_time_min, forest.predict(val)):.4f}, test R² {r2_score(yt, forest.predict(test)):.4f}. XGBoost early-stopped validation best iteration {early.best_iteration}.\n\nImpurity reduction\n\n" + top(f_names, forest_model.feature_importances_) + "\n\nPermutation\n\n" + top(f_names, permutation.importances_mean) + "\n\nImpurity credits training splits, while permutation tests dependence on each feature on held-out rows."),
      ("Residuals and artefact", f"Mean {residual.mean():.2f}, standard deviation {residual.std(ddof=1):.2f} minutes.\n\n" + table(["Segment", "Rows", "RMSE", "Residual SD"], segments) + f"\n\n{worst[0]} has the highest segment RMSE, so estimates there warrant a wider time range. The model relies on prediction-time prep and load estimates and was evaluated on synthetic orders. Artefact size {size} bytes, SHA-256 {sha}. Load joblib files only from trusted sources."),
    ])
    with Path("reports/partB_eta_model.md").open("a", encoding="utf-8") as handle:
        if grows:
            handle.write("\nUse a wider estimated arrival window for longer trips and validate coverage before presenting the window as a probability.\n")
        handle.write(f"\nResidual spread {'is higher' if grows else 'is no higher'} for long trips than for short trips. "
                     f"The API logs ETA confidence as the aggregate validation share within ten minutes ({validation_confidence:.1%}).\n")
    print(f"ETA: rank {rank}/{x.shape[1]+1}; final RMSE {rmse:.4f}; baseline {baseline:.4f}; {size} bytes")

if __name__ == "__main__":
    main()
