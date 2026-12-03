"""Offline delivery lateness benchmark on the public Olist orders table."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

PURCHASE = "order_purchase_timestamp"
ESTIMATE = "order_estimated_delivery_date"
DELIVERY = "order_delivered_customer_date"
TIMESTAMPS = [PURCHASE, ESTIMATE, DELIVERY]
FEATURES = ["promise_days", "purchase_weekday", "purchase_hour"]
HORIZON = pd.Timedelta(days=60)
TEST_START = pd.Timestamp("2018-04-01")
TEST_END = pd.Timestamp("2018-08-01")
OBSERVATION_END = pd.Timestamp("2018-10-01")


def delivered_cohort(orders, start, end, as_of):
    purchase, estimate, delivery = (orders[column] for column in TIMESTAMPS)
    eligible = (
        purchase.ge(start) & purchase.lt(end) & (purchase + HORIZON).lt(as_of)
        & orders.order_status.eq("delivered") & delivery.ge(purchase)
        & delivery.le(purchase + HORIZON)
        & estimate.dt.normalize().ge(purchase.dt.normalize())
    )
    rows = orders.loc[eligible, TIMESTAMPS].sort_values(PURCHASE)
    purchase, estimate, delivery = (rows[column] for column in TIMESTAMPS)
    return pd.DataFrame({
        "purchase_month": purchase.dt.strftime("%Y-%m"),
        "promise_days": (estimate.dt.normalize() - purchase.dt.normalize()).dt.days,
        "purchase_weekday": purchase.dt.dayofweek,
        "purchase_hour": purchase.dt.hour,
        "target": delivery.dt.normalize().gt(estimate.dt.normalize()).astype(int),
    })


def evaluate(frame, prevalence):
    target = frame.target
    return {
        "rows": len(frame),
        "late_rate": float(target.mean()),
        "mean_model_probability": float(frame.score.mean()),
        "baseline_average_precision": float(target.mean()) if target.nunique() == 2 else None,
        "model_average_precision": float(average_precision_score(target, frame.score))
        if target.nunique() == 2 else None,
        "baseline_brier": float(brier_score_loss(target, np.full(len(frame), prevalence))),
        "model_brier": float(brier_score_loss(target, frame.score)),
    }


def fit_model(train):
    model = CatBoostClassifier(iterations=180, depth=3, learning_rate=.05, random_seed=42,
                               thread_count=2, verbose=False, allow_writing_files=False)
    model.fit(train[FEATURES], train.target)
    return model


def challenge(orders, original_fit):
    """Compare frozen recipes on August orders with 60 days of follow-up."""
    start = pd.Timestamp("2018-08-01")
    end = pd.Timestamp("2018-08-18")
    as_of = pd.Timestamp("2018-10-17")
    holdout = delivered_cohort(orders, start, end, as_of)
    updated = delivered_cohort(orders, pd.Timestamp("2017-01-01"), start, start)
    recent = updated.loc[updated.purchase_month.ge("2018-02")]
    prevalence = float(updated.target.mean())
    by_promise = updated.groupby("promise_days").target.agg(["sum", "count"])
    rates = (by_promise["sum"] + 100 * prevalence) / (by_promise["count"] + 100)
    predictions = {
        "original_catboost": fit_model(original_fit).predict_proba(holdout[FEATURES])[:, 1],
        "updated_catboost": fit_model(updated).predict_proba(holdout[FEATURES])[:, 1],
        "recent_catboost": fit_model(recent).predict_proba(holdout[FEATURES])[:, 1],
        "smoothed_promise_days": holdout.promise_days.map(rates).fillna(prevalence),
    }
    return {
        "purchase_window": ["2018-08-01", "2018-08-18"],
        "observation_cutoff": "2018-10-17",
        "updated_fit_rows": len(updated),
        "recent_fit_rows": len(recent),
        "updated_fit_prevalence": prevalence,
        "candidates": {
            name: evaluate(holdout.assign(score=score), prevalence)
            for name, score in predictions.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Olist Kaggle ZIP archive")
    parser.add_argument("--output", type=Path, default=Path("artifacts/olist/evaluation.json"))
    parser.add_argument("--challenge", action="store_true", help="also compare methods on the August holdout")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive, archive.open("olist_orders_dataset.csv") as source:
        orders = pd.read_csv(source, usecols=["order_status", *TIMESTAMPS], parse_dates=TIMESTAMPS)
    train = delivered_cohort(orders, pd.Timestamp("2017-01-01"), TEST_START, TEST_START)
    test = delivered_cohort(orders, TEST_START, TEST_END, OBSERVATION_END)
    model = fit_model(train)
    test = test.assign(
        score=model.predict_proba(test[FEATURES])[:, 1],
        promise_band=pd.cut(test.promise_days, [-1, 7, 14, 21, np.inf]),
    )
    prevalence = float(train.target.mean())
    with args.archive.open("rb") as archive:
        checksum = hashlib.file_digest(archive, "sha256").hexdigest()
    report = {
        "source_archive_sha256": checksum,
        "fit_rows": len(train),
        "fit_late_rate": prevalence,
        "holdout": evaluate(test, prevalence),
        "holdout_by_month": {
            month: evaluate(rows, prevalence) for month, rows in test.groupby("purchase_month")
        },
        "holdout_by_promise_days": {
            str(band): evaluate(rows, prevalence)
            for band, rows in test.groupby("promise_band", observed=True)
        },
    }
    if args.challenge:
        report["august_challenge"] = challenge(orders, train)
    output = json.dumps(report, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
