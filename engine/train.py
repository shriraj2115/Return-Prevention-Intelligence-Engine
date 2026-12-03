"""Synthetic training only: labels are simulated, not merchant evidence."""
import argparse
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
from .cohorts import (
    DeliveredItemFeatures, Event, append_events, initialize, prediction_timestamps, training_rows, utc,
)
from .merchant_demo_data import MERCHANTS, merchant_events
from .schema import CheckoutFeatures, NDRFeatures

ARTIFACTS = Path("artifacts")
CHECKOUT = list(CheckoutFeatures.model_fields)
NDR = list(NDRFeatures.model_fields)
POST_CALL = NDR + ["call_intent", "call_reason", "call_window"]
DELIVERED_ITEM = list(DeliveredItemFeatures.model_fields)
CAT = ["payment_method", "ndr_reason", "call_intent", "call_reason", "call_window"]

def generate(n=12000, seed=42, *, cod_shift=False):
    rng = np.random.default_rng(seed)
    cod_probability = np.where(np.arange(n) >= n * .8, .9, .6) if cod_shift else .6
    cod = rng.random(n) < cod_probability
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

def synthetic_events(df, start, *, merchant="synthetic", seed=43):
    rng = np.random.default_rng(seed)
    for index, row in enumerate(df.to_dict("records")):
        entity = f"shipment-{index}"
        checkout_at = start + timedelta(minutes=index)
        ndr_at = checkout_at + timedelta(hours=1)
        closed_at = checkout_at + timedelta(hours=4)
        for stage, at, columns in [("checkout", checkout_at, CHECKOUT), ("ndr", ndr_at, NDR)]:
            if stage == "ndr" and not row["has_ndr"]:
                continue
            features = {name: None if pd.isna(row[name]) else row[name] for name in columns}
            yield Event(merchant, f"{entity}:{stage}:features", entity, stage,
                        "feature", at, at, features)
            yield Event(merchant, f"{entity}:{stage}:prediction", entity, stage,
                        "prediction", at, at)
        yield Event(merchant, f"{entity}:outcome", entity, "checkout", "outcome",
                    closed_at, closed_at, outcome="rto" if row["is_rto"] else "delivered")
        if row["has_ndr"] and rng.random() < .75:
            call_at = ndr_at + timedelta(minutes=30)
            # The simulated turn depends on observed NDR context and independent noise.
            intent = rng.choice(
                ["accept", "reschedule", "unknown"],
                p=[.2, .45, .35] if row["attempts"] > 1 else [.55, .35, .1],
            )
            evidence = {
                "intent": intent,
                "reason": row["ndr_reason"] if intent != "unknown" else "unknown",
                "requested_window": "evening" if intent == "reschedule" else "unknown",
            }
            features = {name: None if pd.isna(row[name]) else row[name] for name in NDR}
            yield Event(merchant, f"{entity}:call:features", entity, "post_call",
                        "feature", call_at, call_at, dict(features, evidence=evidence))
            yield Event(merchant, f"{entity}:call:prediction", entity, "post_call",
                        "prediction", call_at, call_at)
        if not row["is_rto"]:
            item = f"item-{index}"
            days = int(rng.choice([1, 2], p=[.8, .2]))
            mature_at = closed_at + timedelta(days=days, minutes=1)
            features = {name: None if pd.isna(row[name]) else row[name] for name in CHECKOUT}
            returned = rng.random() < .04 + .55 * row["sku_return_rate"] + .02 * days
            yield Event(merchant, f"{item}:features", item, "delivered_item", "feature",
                        closed_at, closed_at, dict(features, return_window_days=days))
            yield Event(merchant, f"{item}:prediction", item, "delivered_item",
                        "prediction", closed_at, closed_at)
            yield Event(merchant, f"{item}:outcome", item, "delivered_item", "outcome",
                        mature_at, mature_at, outcome="returned" if returned else "kept")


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


def flatten_call_evidence(frame):
    return frame.drop(columns=["evidence"]).assign(
        call_intent=frame.evidence.str["intent"],
        call_reason=frame.evidence.str["reason"],
        call_window=frame.evidence.str["requested_window"],
    )


def post_call_inputs(partitions):
    """Flatten structured evidence to categorical inputs available at call time."""
    return [flatten_call_evidence(frame) for frame in partitions]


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
            "cod_rate": float(group.payment_method.eq("COD").mean()),
        }
        for merchant, group in scored.groupby("merchant_id", sort=True)
    }


def merchant_window_changes(monitoring):
    reference, later = monitoring["calibration"], monitoring["test"]
    changes = {}
    for merchant in sorted(reference.keys() | later.keys()):
        before, after = reference.get(merchant), later.get(merchant)
        changes[merchant] = {
            "reference_count": before["count"] if before else 0,
            "test_count": after["count"] if after else 0,
            "delta": None,
        }
        if before and after:
            changes[merchant]["delta"] = {
                metric: after[metric] - before[metric]
                for metric in ("cod_rate", "observed_rate", "mean_predicted_risk", "brier")
            }
            changes[merchant]["delta"]["feature_missing_rate"] = {
                feature: value - before["feature_missing_rate"][feature]
                for feature, value in after["feature_missing_rate"].items()
            }
    return changes


def evaluate_calibration_selection(frame, raw):
    """Compare logistic calibration with identity on a later, pre-test window."""
    timestamps = frame.predicted_at.drop_duplicates().tolist()
    boundary = timestamps[len(timestamps) // 2]
    fit = (frame.predicted_at < boundary) & (frame.label_known_at < boundary)
    validation = frame.predicted_at >= boundary
    result = {
        "validation_start": boundary,
        "fit_count": int(fit.sum()),
        "validation_count": int(validation.sum()),
        "selected": "identity",
        "validation_brier": None,
    }
    if frame.loc[fit, "target"].nunique() < 2 or frame.loc[validation, "target"].nunique() < 2:
        return result
    logits = raw.reshape(-1, 1)
    calibrator = LogisticRegression(random_state=42).fit(logits[fit], frame.loc[fit, "target"])
    labels = frame.loc[validation, "target"]
    identity = float(brier_score_loss(labels, np.exp(-np.logaddexp(0, -raw[validation]))))
    logistic = float(brier_score_loss(labels, calibrator.predict_proba(logits[validation])[:, 1]))
    result["validation_brier"] = {"identity": identity, "logistic": logistic}
    if logistic < identity:
        result["selected"] = "logistic"
    return result


def demo_holdout_summary(train, test, probabilities):
    rates = train.groupby("payment_method").target.mean()
    baseline = test.payment_method.map(rates).fillna(train.target.mean())
    test = test.assign(
        probability=probabilities,
        baseline=baseline,
        sparse_history=pd.cut(test.previous_orders, [-1, 0, 2, np.inf], labels=["none", "1–2", "3+"]),
        month=test.predicted_at.str[:7],
        score_band=pd.cut(probabilities, [0, .15, .35, .65, 1], include_lowest=True),
    )

    def metrics(group):
        labels = group.target
        return {
            "count": len(group), "observed_rate": float(labels.mean()),
            "mean_risk": float(group.probability.mean()),
            "average_precision": float(average_precision_score(labels, group.probability))
            if labels.nunique() > 1 else None,
            "baseline_average_precision": float(average_precision_score(labels, group.baseline))
            if labels.nunique() > 1 else None,
            "brier": float(brier_score_loss(labels, group.probability)),
            "baseline_brier": float(brier_score_loss(labels, group.baseline)),
        }

    dimensions = ["merchant_id", "payment_method", "sparse_history", "month", "score_band"]
    if "ndr_reason" in test:
        dimensions.append("ndr_reason")
    if "return_window_days" in test:
        dimensions.append("return_window_days")
    return {
        "fit_payment_rates": rates.to_dict(),
        "fit_fallback_rate": float(train.target.mean()),
        "overall": metrics(test),
        "slices": {
            dimension: {str(key): metrics(group) for key, group in test.groupby(dimension, observed=True)}
            for dimension in dimensions
        },
    }


def train_one(partitions, features, model_path, *, demo=False):
    train, calibration, test = partitions
    model = CatBoostClassifier(
        iterations=180, depth=5, learning_rate=.08, random_seed=42, verbose=False,
        thread_count=2, allow_writing_files=False, has_time=True,
        cat_features=[f for f in features if f in CAT],
    )
    model.fit(train[features], train.target)
    raw = model.predict(calibration[features], prediction_type="RawFormulaVal")
    selection = evaluate_calibration_selection(calibration, raw)
    calibrator = LogisticRegression(random_state=42).fit(raw.reshape(-1, 1), calibration.target)
    uncalibrated = model.predict_proba(test[features])[:, 1]
    model.set_scale_and_bias(float(calibrator.coef_[0, 0]), float(calibrator.intercept_[0]))
    calibrated = model.predict_proba(test[features])[:, 1]
    selected = calibrated if selection["selected"] == "logistic" else uncalibrated
    selection["test_brier"] = float(brier_score_loss(test.target, selected))
    model.save_model(str(model_path))
    report = {
        "train_count": len(train),
        "calibration_count": len(calibration),
        "test_count": len(test),
        "calibration_start": calibration.predicted_at.iloc[0],
        "test_start": test.predicted_at.iloc[0],
        "test_prevalence": float(test.target.mean()),
        "average_precision": float(average_precision_score(test.target, calibrated)),
        "brier": float(brier_score_loss(test.target, calibrated)),
        "uncalibrated_brier": float(brier_score_loss(test.target, uncalibrated)),
        "temporal_calibration_selection": selection,
        "merchant_monitoring": {
            "calibration": merchant_risk_summary(
                calibration, model.predict_proba(calibration[features])[:, 1], features
            ),
            "test": merchant_risk_summary(test, calibrated, features),
        },
    }
    if demo:
        report["demo_holdout"] = demo_holdout_summary(train, test, calibrated)
    return report


def demo_events(db, start, cutoff):
    early_requests = []
    shipment_dimensions = []
    for seed, (merchant, profile) in enumerate(MERCHANTS.items(), start=192):
        events = merchant_events(merchant, profile, start, seed, early_requests, shipment_dimensions)
        append_events(db, events)
    with db:
        db.execute("""
            CREATE TABLE demo_return_requests (
                merchant_id TEXT NOT NULL, item_id TEXT NOT NULL, requested_at TEXT NOT NULL,
                PRIMARY KEY (merchant_id, item_id)
            ) WITHOUT ROWID
        """)
        db.executemany("INSERT INTO demo_return_requests VALUES (?, ?, ?)", early_requests)
        db.execute("""
            CREATE TABLE demo_shipment_dimensions (
                merchant_id TEXT NOT NULL, shipment_id TEXT NOT NULL,
                sku_code TEXT NOT NULL, route_code TEXT NOT NULL,
                PRIMARY KEY (merchant_id, shipment_id)
            ) WITHOUT ROWID
        """)
        db.executemany("INSERT INTO demo_shipment_dimensions VALUES (?, ?, ?, ?)", shipment_dimensions)
    cutoff_text = utc(cutoff)
    item_counts = db.execute("""
        SELECT count(*), count(CASE WHEN o.known_at > ? THEN 1 END)
        FROM cohort_event_v1 AS p JOIN cohort_event_v1 AS o
            ON o.merchant_id = p.merchant_id AND o.entity_id = p.entity_id
            AND o.stage = p.stage AND o.kind = 'outcome'
        WHERE p.stage = 'delivered_item' AND p.kind = 'prediction' AND p.known_at <= ?
    """, (cutoff_text, cutoff_text)).fetchone()
    return {
        "merchants": list(MERCHANTS),
        "seeds": list(range(192, 192 + len(MERCHANTS))),
        "generated_checkout_orders": len(shipment_dimensions),
        "observed_early_return_requests": sum(at <= cutoff_text for _, _, at in early_requests),
        "delivered_predictions": item_counts[0],
        "delivered_excluded_pending_final_outcome": item_counts[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    scenarios = parser.add_mutually_exclusive_group()
    scenarios.add_argument("--shifted-merchant", action="store_true",
                           help="include a second synthetic merchant with a late COD shift")
    scenarios.add_argument("--merchant-demo", action="store_true",
                           help="train on a six-month fictional multi-merchant dataset")
    args = parser.parse_args()
    args.output = args.output or (ARTIFACTS / "merchant-demo" if args.merchant_demo else ARTIFACTS)
    args.output.mkdir(parents=True, exist_ok=True)
    start = datetime(2025, 6 if args.merchant_demo else 1, 1, tzinfo=timezone.utc)
    cutoff = start + timedelta(days=180 if args.merchant_demo else 12)
    # Stage outputs so a fit failure leaves the preceding run on disk.
    with TemporaryDirectory(dir=args.output) as build_dir:
        staging = Path(build_dir)
        with closing(sqlite3.connect(staging / "synthetic.sqlite")) as db:
            initialize(db)
            if args.merchant_demo:
                dataset = demo_events(db, start, cutoff)
            else:
                append_events(db, synthetic_events(generate(), start))
            if args.shifted_merchant:
                shifted = generate(seed=84, cod_shift=True)
                append_events(db, synthetic_events(shifted, start, merchant="synthetic-shift", seed=85))
            stages = {
                stage: train_one(
                    temporal_partitions(db, stage, cutoff), features, staging / f"{stage}.cbm",
                    demo=args.merchant_demo,
                )
                for stage, features in (("checkout", CHECKOUT), ("ndr", NDR))
            }
            post_call = post_call_inputs(temporal_partitions(db, "post_call", cutoff))
            matched_ndr = train_one(post_call, NDR, staging / "post_call_baseline.cbm")
            stages["post_call"] = train_one(post_call, POST_CALL, staging / "post_call.cbm",
                                            demo=args.merchant_demo)
            stages["post_call"]["matched_feature_baseline"] = {
                metric: matched_ndr[metric] for metric in ("average_precision", "brier")
            }
            item = temporal_partitions(db, "delivered_item", cutoff)
            stages["delivered_item"] = train_one(item, DELIVERED_ITEM, staging / "delivered_item.cbm",
                                                 demo=args.merchant_demo)
            fit, _, holdout = item
            constant = np.full(len(holdout), fit.target.mean())
            stages["delivered_item"]["fit_prevalence_baseline"] = {
                "average_precision": float(average_precision_score(holdout.target, constant)),
                "brier": float(brier_score_loss(holdout.target, constant)),
            }
        report = {"data": "synthetic", "seed": 42, "label_cutoff": cutoff.isoformat(), "stages": stages}
        if args.merchant_demo:
            del report["seed"]
            report["merchant_demo"] = dataset
        if args.shifted_merchant:
            report["shifted_merchant_seed"] = 84
        for stage in stages.values():
            stage["merchant_window_changes"] = merchant_window_changes(stage["merchant_monitoring"])
        output = json.dumps(report, indent=2) + "\n"
        (staging / "evaluation.json").write_text(output, encoding="utf-8")
        for artifact in ("checkout.cbm", "ndr.cbm", "post_call.cbm", "post_call_baseline.cbm",
                         "delivered_item.cbm", "synthetic.sqlite", "evaluation.json"):
            (staging / artifact).replace(args.output / artifact)
    print(output, end="")


if __name__ == "__main__":
    main()
