"""Local mock API. Caller-provided context and confirmation are NOT production authority."""
import os
import secrets
from functools import lru_cache
from pathlib import Path
from threading import Lock
import pandas as pd
from catboost import CatBoostClassifier
from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from .schema import CheckoutFeatures, NDRFeatures, DecisionRequest, MockSubmission
from .decision import decide
from .sarvam import extract
from pydantic import BaseModel, Field

app = FastAPI(title="RPIE synthetic prototype")
auth = HTTPBearer()
def authorized(c: HTTPAuthorizationCredentials = Depends(auth)):
    token = os.getenv("ENGINE_TOKEN", "")
    if len(token)<16 or not secrets.compare_digest(c.credentials, token):
        raise HTTPException(401, "Configure ENGINE_TOKEN and authenticate")

@lru_cache
def load_model(stage):
    path = Path("artifacts")/f"{stage}.cbm"
    if not path.exists():
        raise HTTPException(503, "Run python -m engine.train first")
    m = CatBoostClassifier()
    m.load_model(str(path))
    return m

def predict(stage, f):
    row = pd.DataFrame([f.model_dump()])
    for col in ("historical_rto_rate","sku_return_rate","route_rto_rate"):
        row[col] = pd.to_numeric(row[col], errors="coerce")
    p = load_model(stage).predict_proba(row)[0,1]
    return {"rto_probability_synthetic": float(p), "stage":stage, "validated_on_real_data":False}

@app.get("/health")
def health(): return {"status":"ok","mode":"synthetic_mock_only"}

@app.post("/v1/risk/checkout", dependencies=[Depends(authorized)])
def checkout(f: CheckoutFeatures): return predict("checkout", f)

@app.post("/v1/risk/ndr", dependencies=[Depends(authorized)])
def ndr(f: NDRFeatures): return predict("ndr", f)

@app.post("/v1/decide", dependencies=[Depends(authorized)])
def decision(r: DecisionRequest): return decide(r)

class Transcript(BaseModel):
    text: str = Field(min_length=1,max_length=2000)

@app.post("/v1/extract", dependencies=[Depends(authorized)])
def extraction(t: Transcript):
    try:
        return extract(t.text)
    except Exception:
        raise HTTPException(503,"Extraction unavailable; clarify or escalate")

lock=Lock()
receipts={}
@app.post("/v1/mock/submit", dependencies=[Depends(authorized)])
def mock_submit(r: MockSubmission):
    if not r.customer_confirmed:
        raise HTTPException(409,"Explicit customer confirmation required")
    d=decide(r)
    if d["action"]!="request_reattempt":
        raise HTTPException(409,"Not an eligible mock reattempt")
    payload=r.model_dump()
    with lock:
        if r.idempotency_key in receipts:
            old, receipt=receipts[r.idempotency_key]
            if old!=payload: raise HTTPException(409,"Idempotency key reused with different data")
            return receipt
        receipt={"status":"mock_accepted","shipment_id":r.context.shipment_id,"decision":d,
            "courier_contacted":False}
        receipts[r.idempotency_key]=(payload,receipt)
        return receipt
