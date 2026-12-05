"""FastAPI service.  Run:  uvicorn app:app --host 0.0.0.0 --port 8000

Models 1 & 3 use the latest snapshot; Model 2 (value) needs 3 consecutive monthly snapshots.
"""
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from predictor import Predictor

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["predictor"] = Predictor()
    yield
    state.clear()


app = FastAPI(
    title="E-Commerce Customer Intelligence API",
    version="2.0.0",
    lifespan=lifespan,
)


class Snapshot(BaseModel):
    snapshot_date: Optional[str] = Field(None, description="أول يوم في الشهر، مثال 2026-11-01")
    age: Optional[float] = Field(None, ge=0, le=120)
    club_member_status: Optional[str] = None
    fashion_news_frequency: Optional[str] = None
    transaction_rows_365d: Optional[float] = Field(None, ge=0)
    purchase_days_365d: Optional[float] = Field(None, ge=0)
    total_spend_365d: Optional[float] = Field(None, ge=0)
    avg_row_price_365d: Optional[float] = Field(None, ge=0, description="لو فاضي بيتحسب تلقائيًا")
    unique_articles_365d: Optional[float] = Field(None, ge=0)
    recency_days: Optional[float] = Field(None, ge=0)
    channel_1_rows_365d: Optional[float] = Field(None, ge=0)
    channel_2_rows_365d: Optional[float] = Field(None, ge=0)
    channel_1_ratio_365d: Optional[float] = Field(None, ge=0, le=1, description="لو فاضي بيتحسب تلقائيًا")


class Customer(BaseModel):
    customer_id: Optional[str] = "customer"
    snapshots: list[Snapshot] = Field(
        ..., min_length=1, max_length=24,
        description="لقطات شهرية للعميل. الموديل 2 محتاج 3 شهور متتالية آخرهم الشهر الحالي.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "customer_id": "c1",
                "snapshots": [
                    {"snapshot_date": "2026-09-01", "age": 29, "club_member_status": "ACTIVE",
                     "fashion_news_frequency": "NONE", "transaction_rows_365d": 12,
                     "purchase_days_365d": 5, "total_spend_365d": 0.35, "unique_articles_365d": 10,
                     "recency_days": 25, "channel_1_rows_365d": 3, "channel_2_rows_365d": 9},
                    {"snapshot_date": "2026-10-01", "age": 29, "club_member_status": "ACTIVE",
                     "fashion_news_frequency": "NONE", "transaction_rows_365d": 13,
                     "purchase_days_365d": 6, "total_spend_365d": 0.40, "unique_articles_365d": 11,
                     "recency_days": 20, "channel_1_rows_365d": 3, "channel_2_rows_365d": 10},
                    {"snapshot_date": "2026-11-01", "age": 29, "club_member_status": "ACTIVE",
                     "fashion_news_frequency": "NONE", "transaction_rows_365d": 14,
                     "purchase_days_365d": 6, "total_spend_365d": 0.42, "unique_articles_365d": 12,
                     "recency_days": 18, "channel_1_rows_365d": 3, "channel_2_rows_365d": 11},
                ],
            }
        }
    }


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(..., max_length=2000)


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": "predictor" in state}


@app.get("/metadata")
def metadata():
    m = state["predictor"].meta
    return {
        "features": state["predictor"].features,
        "selected_models": m.get("selected"),
        "thresholds": m["thresholds"],
        "categories": m["categories"],
        "versions": m["versions"],
    }


@app.post("/predict")
def predict(customer: Customer):
    try:
        return state["predictor"].predict_records([customer.model_dump()])[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    try:
        res = state["predictor"].predict_records([c.model_dump() for c in req.customers])
        return {"count": len(res), "predictions": res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")
