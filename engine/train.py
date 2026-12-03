"""Synthetic training only: labels are simulated, not merchant evidence."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from .cohorts import Event, append_events, initialize, prediction_timestamps, training_rows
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

def synthetic_events(df, start):
    for index, row in enumerate(df.to_dict("records")):
        entity = f"shipment-{index}"
        checkout_at = start + timedelta(minutes=index)
        ndr_at = checkout_at + timedelta(hours=1)
        closed_at = checkout_at + timedelta(hours=4)
        for stage, at, columns in [("checkout", checkout_at, CHECKOUT), ("ndr", ndr_at, NDR)]:
            if stage == "ndr" and not row["has_ndr"]:
                continue
            features = {name: None if pd.isna(row[name]) else row[name] for name in columns}
            yield Event("synthetic", f"{entity}:{stage}:features", entity, stage,
                        "feature", at, at, features)
            yield Event("synthetic", f"{entity}:{stage}:prediction", entity, stage,
                        "prediction", at, at)
        yield Event("synthetic", f"{entity}:outcome", entity, "checkout", "outcome",
                    closed_at, closed_at, outcome="rto" if row["is_rto"] else "delivered")


def temporal_partitions(db, stage, cutoff):
    """Build each fold from the event history available at its own cutoff."""
    timestamps = prediction_timestamps(db, stage, cutoff)
    if len(timestamps) < 5:
        raise ValueError(f"{stage} requires at least five distinct prediction timestamps")
    calibration_start = timestamps[int(len(timestamps) * .6)]
    test_start = timestamps[int(len(timestamps) * .8)]
    tick = timedelta(microseconds=1)
    windows = (
        ("train", timestamps[0], datetime.fromisoformat(calibration_start) - tick),
        ("calibration", calibration_start, datetime.fromisoformat(test_start) - tick),
        ("test", test_start, cutoff),
    )
    partitions = []
    for name, start, label_cutoff in windows:
        frame = pd.DataFrame(
            row for row in training_rows(db, stage, label_cutoff) if row["predicted_at"] >= start
        )
        if frame.empty or frame.target.nunique() != 2:
            raise ValueError(f"{name} requires both target classes after temporal partitioning")
        partitions.append(frame)
    return partitions


def merchant_risk_summary(frame, probabilities, features):
    """Descriptive monitoring statistics for labeled windows, scoped by merchant."""
    scored = frame.assign(probability=probabilities)
    return {
        merchant: {
            "count": len(group),
            "observed_rate": float(group.target.mean()),
            "mean_predicted_risk": float(group.probability.mean()),
            "brier": float(brier_score_loss(group.target, group.probability)),
            "feature_missing_rate": group[features].isna().mean().to_dict(),
        }
        for merchant, group in scored.groupby("merchant_id", sort=True)
    }


def train_one(partitions, features, model_path):
    train, calibration, test = partitions
    model = CatBoostClassifier(
        iterations=180, depth=5, learning_rate=.08, random_seed=42, verbose=False,
        thread_count=2, allow_writing_files=False, has_time=True,
        cat_features=[f for f in features if f in CAT],
    )
    model.fit(train[features], train.target)
    raw = model.predict(calibration[features], prediction_type="RawFormulaVal")
    calibrator = LogisticRegression(random_state=42).fit(raw.reshape(-1, 1), calibration.target)
    uncalibrated = model.predict_proba(test[features])[:, 1]
    model.set_scale_and_bias(float(calibrator.coef_[0, 0]), float(calibrator.intercept_[0]))
    calibrated = model.predict_proba(test[features])[:, 1]
    model.save_model(str(model_path))
    return {
        "train_count": len(train),
        "calibration_count": len(calibration),
        "test_count": len(test),
        "calibration_start": calibration.predicted_at.iloc[0],
        "test_start": test.predicted_at.iloc[0],
        "test_prevalence": float(test.target.mean()),
        "average_precision": float(average_precision_score(test.target, calibrated)),
        "brier": float(brier_score_loss(test.target, calibrated)),
        "uncalibrated_brier": float(brier_score_loss(test.target, uncalibrated)),
        "merchant_monitoring": {
            "calibration": merchant_risk_summary(
                calibration, model.predict_proba(calibration[features])[:, 1], features
            ),
            "test": merchant_risk_summary(test, calibrated, features),
        },
    }


def main():
    ARTIFACTS.mkdir(exist_ok=True)
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    cutoff = start + timedelta(days=10)
    # Stage outputs so a fit failure leaves the preceding run on disk.
    with TemporaryDirectory(dir=ARTIFACTS) as build_dir:
        staging = Path(build_dir)
        with closing(sqlite3.connect(staging / "synthetic.sqlite")) as db:
            initialize(db)
            append_events(db, synthetic_events(generate(), start))
            stages = {
                stage: train_one(
                    temporal_partitions(db, stage, cutoff), features, staging / f"{stage}.cbm"
                )
                for stage, features in (("checkout", CHECKOUT), ("ndr", NDR))
            }
        report = {"data": "synthetic", "seed": 42, "label_cutoff": cutoff.isoformat(), "stages": stages}
        output = json.dumps(report, indent=2) + "\n"
        (staging / "evaluation.json").write_text(output, encoding="utf-8")
        for artifact in ("checkout.cbm", "ndr.cbm", "synthetic.sqlite", "evaluation.json"):
            (staging / artifact).replace(ARTIFACTS / artifact)
    print(output, end="")


if __name__ == "__main__":
    main()
