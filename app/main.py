from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from app.support import read_json, respond
from mlops.monitoring import error, metrics, record
from src.features import INPUTS

VERSION = "1.0"
REPORTS = {
    "data": "partA_data_audit.md",
    "eta": "partB_eta_model.md",
    "cancellation": "partB_cancel_risk.md",
    "neural": "partB_neural_challenger.md",
    "customers": "partC_customer_intelligence.md",
    "support": "partD_support_assistant.md",
    "serving": "partE_serving_and_responsible_ai.md",
}

@asynccontextmanager
async def lifespan(app):
    app.state.eta = joblib.load("models/eta_pipeline.joblib")
    app.state.cancel = joblib.load("models/cancel_pipeline.joblib")
    app.state.threshold = read_json("models/cancel_threshold.json")["threshold"]
    yield

app = FastAPI(title="Order Intelligence", lifespan=lifespan)

class Order(BaseModel):
    restaurant_id: int = Field(ge=1)
    order_ts: datetime
    city: str
    items: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(gt=0)
    prep_time_min: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

@app.middleware("http")
async def count_errors(request, call_next):
    try:
        response = await call_next(request)
    except Exception:
        if request.url.path.startswith("/predict/"):
            error()
        raise
    if request.url.path.startswith("/predict/") and response.status_code >= 400:
        error()
    return response

@app.get("/")
def welcome(request: Request):
    if "text/html" in request.headers.get("accept", ""):
        return demo()
    return {"message": "Welcome to the Order Intelligence API"}

@app.get("/demo", include_in_schema=False)
def demo():
    return HTMLResponse(Path(__file__).with_name("demo.html").read_text(encoding="utf-8"))

@app.get("/demo/food-hero", include_in_schema=False)
def demo_food_hero():
    path = Path(__file__).resolve().parent.parent / "local_demo_assets" / "food-hero.png"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Optional local photo unavailable")
    return FileResponse(path, media_type="image/png")

@app.get("/demo/restaurant-cuisines", include_in_schema=False)
def demo_restaurant_cuisines():
    restaurants = pd.read_csv("data/restaurants.csv", usecols=["restaurant_id", "cuisine"])
    return dict(zip(restaurants.restaurant_id.astype(str), restaurants.cuisine))

@app.get("/demo/reports/{report}", include_in_schema=False)
def demo_report(report: str):
    filename = REPORTS.get(report)
    if filename is None:
        raise HTTPException(status_code=404, detail="Report not found")
    path = Path(__file__).resolve().parent.parent / "reports" / filename
    return PlainTextResponse(path.read_text(encoding="utf-8"))

@app.get("/demo/overview", include_in_schema=False)
def demo_overview(city: str | None = None, weather: str | None = None):
    columns = ["city", "cancelled", "order_ts", "weather", "delivery_time_min"]
    orders = pd.concat([pd.read_csv(f"data/{name}.csv", usecols=columns) for name in ("train", "test")])
    cities = sorted(orders.city.unique().tolist())
    if city and city not in cities:
        raise HTTPException(status_code=422, detail="Unknown city")
    if weather and weather not in {"clear", "rain", "heavy_rain"}:
        raise HTTPException(status_code=422, detail="Unknown weather")
    if city:
        orders = orders[orders.city.eq(city)]
    if weather:
        orders = orders[orders.weather.eq(weather)]
    experiment = pd.read_csv("experiments/experiment_log.csv")
    return {
        "orders": len(orders),
        "cancellation_rate": float(orders.cancelled.mean()) if len(orders) else 0,
        "average_delivery": float(orders.delivery_time_min.mean()) if len(orders) else None,
        "eta_rmse": float(experiment.loc[experiment.run_id.eq("FINAL"), "test_rmse"].iloc[0]),
        "cities": orders.city.value_counts().to_dict(),
        "city_options": cities,
        "months": orders.order_ts.str.slice(0, 7).value_counts().sort_index().to_dict(),
    }

@app.get("/demo/policies/{policy_id}", include_in_schema=False)
def demo_policy(policy_id: str):
    for policy in read_json("data/help_center.json"):
        if policy["doc_id"] == policy_id:
            return policy
    raise HTTPException(status_code=404, detail="Policy not found")

@app.get("/demo/metrics", include_in_schema=False)
def demo_metrics():
    return metrics()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/info")
def info():
    return {name: {"model": type(pipeline.named_steps["model"]).__name__, "version": VERSION, "features": INPUTS}
            for name, pipeline in (("eta", app.state.eta), ("cancel-risk", app.state.cancel))}

@app.post("/predict/eta")
def predict_eta(order: Order):
    started = perf_counter()
    eta = float(app.state.eta.predict(pd.DataFrame([order.model_dump()]))[0])
    result = {"eta_minutes": eta}
    record("/predict/eta", result, app.state.eta.eta_confidence_, (perf_counter()-started)*1000, VERSION)
    return {**result, "model_version": VERSION}

@app.post("/predict/cancel-risk")
def predict_cancel(order: Order):
    started = perf_counter()
    probability = float(app.state.cancel.predict_proba(pd.DataFrame([order.model_dump()]))[0, 1])
    threshold = app.state.threshold
    result = {"cancel_probability": probability, "flag": int(probability >= threshold)}
    record("/predict/cancel-risk", result, max(probability, 1-probability), (perf_counter()-started)*1000, VERSION)
    return {**result, "threshold": threshold, "model_version": VERSION}

@app.post("/support/ask")
def ask(question: Question):
    return respond(question.question)
