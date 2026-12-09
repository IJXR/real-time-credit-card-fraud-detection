"""Synthetic fraud-scoring demo; no real card data is used."""
from __future__ import annotations
import argparse
from functools import lru_cache
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["amount", "hour", "merchant_risk", "transactions_last_hour"]

def make_demo_data(n=6000, seed=42):
    """Make artificial transactions with an intentionally rare positive class."""
    rng = np.random.default_rng(seed)
    amount = rng.lognormal(3.5, 1.0, n)
    hour = rng.integers(0, 24, n)
    merchant_risk = rng.beta(2, 5, n)
    velocity = rng.poisson(1.7, n)
    logit = -5.1 + .0015 * amount + .55 * (hour < 5) + 3.2 * merchant_risk + .48 * velocity
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return np.column_stack([amount, hour, merchant_risk, velocity]), y

def train_model():
    X, y = make_demo_data()
    xt, xv, yt, yv = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    prep = ColumnTransformer(
        transformers=[("numeric", numeric_pipeline, list(range(len(FEATURES)))]
    )
    model = Pipeline([("prep", prep), ("classifier", LogisticRegression(
        class_weight="balanced", max_iter=1000
    ))])
    model.fit(xt, yt)
    p = model.predict_proba(xv)[:, 1]
    return model, {
        "test_rows": int(len(yv)), "positive_rate": float(yv.mean()),
        "roc_auc": float(roc_auc_score(yv, p)),
        "average_precision": float(average_precision_score(yv, p)),
        "report_at_0_5": classification_report(yv, p >= .5, output_dict=True, zero_division=0),
    }

@lru_cache(maxsize=1)
def fitted_model():
    return train_model()

app = FastAPI(title="Synthetic Fraud Scoring Demo", version="0.1.0")

class Transaction(BaseModel):
    amount: float = Field(gt=0, description="Arbitrary demo units")
    hour: int = Field(ge=0, le=23)
    merchant_risk: float = Field(ge=0, le=1)
    transactions_last_hour: int = Field(ge=0)

@app.get("/health")
def health():
    return {"status": "ok", "data": "synthetic demonstration only"}

@app.get("/metrics")
def metrics():
    return fitted_model()[1]

@app.post("/score")
def score(transaction: Transaction):
    model, _ = fitted_model()
    row = np.array([[getattr(transaction, n) for n in FEATURES]], dtype=float)
    probability = float(model.predict_proba(row)[0, 1])
    return {
        "demo_risk_score": probability, "threshold": .5,
        "flagged_by_demo_threshold": probability >= .5,
        "note": "Synthetic demo score; do not use for real payment decisions.",
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "serve"])
    command = parser.parse_args().command
    if command == "train":
        report = train_model()[1]
        print({k: v for k, v in report.items() if k != "report_at_0_5"})
        print("Threshold report:", report["report_at_0_5"])
    else:
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8000)
