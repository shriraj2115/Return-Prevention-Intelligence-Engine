"""Local time-split benchmark for return requests in the India orders CSV."""
import argparse
import json
from pathlib import Path

from catboost import CatBoostClassifier
import pandas as pd

from .fashion_benchmark import metrics

CATEGORIES = ["payment_method", "category", "sale_event"]
CHECKOUT = [*CATEGORIES, "quantity", "selling_price", "items_count", "promised_delivery_days"]
DELIVERY = [*CHECKOUT, "elapsed_delivery_days"]
COLUMNS = [*CHECKOUT, "order_datetime", "delivered_datetime", "return_requested_date",
           "item_status", "is_returned"]
HORIZON = pd.Timedelta(days=10)
SPLIT = pd.Timestamp("2026-01-01")


def prepare(rows):
    order = pd.to_datetime(rows.order_datetime, format="mixed", errors="coerce")
    delivered = pd.to_datetime(rows.delivered_datetime, format="mixed", errors="coerce")
    request = pd.to_datetime(rows.return_requested_date, format="mixed", errors="coerce").dt.normalize()
    age = request - delivered.dt.normalize()
    flags = rows.is_returned.astype("string").str.lower().map({"true": True, "false": False})
    eligible = (
        rows.item_status.isin(["Delivered", "Returned"]) & delivered.ge(order)
        & ((flags.eq(True) & age.ge(pd.Timedelta(0))) | (flags.eq(False) & request.isna()))
    )
    maturity = delivered.dt.normalize() + HORIZON
    data = rows.loc[eligible, CHECKOUT].copy()
    data[CATEGORIES] = data[CATEGORIES].astype("string").fillna("unknown")
    data["elapsed_delivery_days"] = (delivered[eligible] - order[eligible]).dt.total_seconds() / 86400
    data["target"] = age[eligible].between(pd.Timedelta(0), HORIZON).astype(int)
    data["ordered_at"] = order[eligible]
    data["delivered_at"] = delivered[eligible]
    data["mature_on"] = maturity[eligible]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--observed-through", required=True, type=pd.Timestamp,
                        help="last calendar day covered by the return-request extract")
    parser.add_argument("--output", type=Path, default=Path("artifacts/india-returns/evaluation.json"))
    args = parser.parse_args()
    data = prepare(pd.read_csv(args.csv, usecols=COLUMNS,
                               dtype=dict.fromkeys([*CATEGORIES, "is_returned"], "string")))
    train = data.loc[data.mature_on.lt(SPLIT)].sort_values("delivered_at", kind="stable")
    test = data.loc[data.ordered_at.ge(SPLIT) & data.mature_on.le(args.observed_through)].copy()
    prevalence = train.target.mean()
    by_category = train.groupby("category").target.agg(["sum", "count"])
    rates = (by_category["sum"] + 100 * prevalence) / (by_category["count"] + 100)
    test["constant"] = prevalence
    test["category_rate"] = test.category.map(rates).fillna(prevalence)
    for name, features in (("checkout_fields", CHECKOUT), ("delivery_fields", DELIVERY)):
        model = CatBoostClassifier(iterations=180, depth=5, learning_rate=.07, cat_features=CATEGORIES,
                                   random_seed=42, thread_count=4, verbose=False, allow_writing_files=False)
        model.fit(train[features], train.target)
        test[name] = model.predict_proba(test[features])[:, 1]

    def summarize(frame):
        return {
            "rows": len(frame), "request_rate": float(frame.target.mean()),
            "models": {name: metrics(frame.target, frame[name])
                       for name in ("constant", "category_rate", "checkout_fields", "delivery_fields")},
        }

    report = {
        "provenance": "synthetic_kaggle_india_ecommerce",
        "target": "recorded_return_request_within_10_calendar_days",
        "split": SPLIT.date().isoformat(),
        "assumed_observed_through": args.observed_through.date().isoformat(),
        "eligible_delivered_rows": len(data),
        "fit_rows": len(train),
        "holdout": summarize(test),
        "by_payment": {str(key): summarize(frame) for key, frame in test.groupby("payment_method")},
    }
    output = json.dumps(report, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
