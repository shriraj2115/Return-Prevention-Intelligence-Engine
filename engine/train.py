"""Synthetic training only: labels are simulated, not merchant evidence."""
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, brier_score_loss
from .schema import CheckoutFeatures, NDRFeatures

ARTIFACTS = Path("artifacts")
CHECKOUT = list(CheckoutFeatures.model_fields)
NDR = list(NDRFeatures.model_fields)
CAT = ["payment_method", "ndr_reason"]

def generate(n=12000, seed=42):
    rng = np.random.default_rng(seed)
    cod = rng.random(n) < .6
    prev = rng.poisson(4, n)
    hist = rng.beta(2, 10, n)
    sku = rng.beta(2, 12, n)
    route = rng.beta(2, 8, n)
    days = rng.integers(1, 9, n)
    complete = rng.random(n) > .12
    delay = rng.integers(0, 5, n)
    attempts = rng.integers(1, 4, n)
    reasons = rng.choice(["unavailable", "address", "payment", "delay", "disputed", "unknown"], n)
    frame = pd.DataFrame(dict(order_value=rng.integers(200, 5000, n),
        payment_method=np.where(cod, "COD", "prepaid"), previous_orders=prev,
        historical_rto_rate=np.where(prev==0, np.nan, hist), sku_return_rate=sku,
        route_rto_rate=route, estimated_delivery_days=days,
        address_complete=complete, delay_days=delay, attempts=attempts, ndr_reason=reasons))
    # Simulated checkout cohort, including NDR and non-NDR shipments.
    p_ndr = np.clip(.08 + .18*cod + .25*(~complete) + .3*route, .01, .8)
    ndr = rng.random(n) < p_ndr
    p_rto_ndr = np.clip(.08+.17*cod+.35*hist+.07*delay+.06*attempts+
        .17*(reasons=="address"), .02, .92)
    p_rto_other = np.clip(.01+.03*cod+.08*hist, .01, .2)
    frame["is_rto"] = (rng.random(n)<np.where(ndr,p_rto_ndr,p_rto_other)).astype(int)
    frame["has_ndr"] = ndr
    return frame

def train_one(df, features, name):
    cut = int(len(df)*.8)
    train, test = df.iloc[:cut], df.iloc[cut:]
    model = CatBoostClassifier(iterations=180, depth=5, learning_rate=.08,
        random_seed=42, verbose=False, thread_count=2, allow_writing_files=False,
        cat_features=[f for f in features if f in CAT])
    model.fit(train[features], train.is_rto)
    p = model.predict_proba(test[features])[:,1]
    model.save_model(str(ARTIFACTS/f"{name}.cbm"))
    print(name, "synthetic-only PR-AUC", round(average_precision_score(test.is_rto,p),4),
        "Brier", round(brier_score_loss(test.is_rto,p),4))

def main():
    ARTIFACTS.mkdir(exist_ok=True)
    df = generate()
    train_one(df, CHECKOUT, "checkout")
    train_one(df[df.has_ndr], NDR, "ndr")

if __name__ == "__main__":
    main()
