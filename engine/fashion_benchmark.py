"""Offline order-line return benchmark on the Data Mining Cup 2016 archive."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

CATEGORIES = ["productGroup", "sizeCode", "deviceID", "paymentMethod"]
LINE_FEATURES = ["quantity", "price", "rrp", "weekday", *CATEGORIES]
BASKET_FEATURES = ["basket_quantity", "article_size_count"]
COLUMNS = [*CATEGORIES, "quantity", "price", "rrp", "orderDate", "orderID",
           "articleID", "colorCode", "returnQuantity"]
FIT_END = pd.Timestamp("2015-04-01")
TEST_START = pd.Timestamp("2015-07-01")
TEST_END = pd.Timestamp("2015-10-01")


def prepare(lines):
    lines = lines.loc[lines.quantity.gt(0) & lines.orderDate.notna()].copy()
    order = ["orderDate", "orderID"]
    lines["basket_quantity"] = lines.groupby(order).quantity.transform("sum")
    lines["article_size_count"] = lines.groupby(order + ["articleID", "colorCode"]).sizeCode.transform("nunique")
    lines = lines.loc[lines.returnQuantity.between(0, lines.quantity)].copy()
    lines[CATEGORIES] = lines[CATEGORIES].fillna("unknown")
    lines["weekday"] = lines.orderDate.dt.dayofweek
    lines["target"] = lines.returnQuantity.gt(0).astype(int)
    return lines[["orderDate", "target", *LINE_FEATURES, *BASKET_FEATURES]]


def fit_scores(train, holdout, features):
    model = CatBoostClassifier(
        iterations=100, depth=5, learning_rate=.1, cat_features=CATEGORIES,
        random_seed=42, thread_count=4, verbose=False, allow_writing_files=False, has_time=True,
    )
    model.fit(train[features], train.target)
    return model.predict_proba(holdout[features])[:, 1]


def metrics(labels, scores):
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "brier": float(brier_score_loss(labels, scores)),
        "mean_risk": float(np.mean(scores)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="DMC 2016 data ZIP")
    parser.add_argument("--output", type=Path, default=Path("artifacts/fashion/evaluation.json"))
    args = parser.parse_args()
    with ZipFile(args.archive) as archive, archive.open("orders_train.txt") as source:
        lines = pd.read_csv(source, sep=";", usecols=COLUMNS, parse_dates=["orderDate"],
                            dtype=dict.fromkeys(CATEGORIES, "string"))
    rows = prepare(lines)
    del lines
    train = rows.loc[rows.orderDate.lt(FIT_END)].sort_values("orderDate", kind="stable")
    holdout = rows.loc[rows.orderDate.ge(TEST_START) & rows.orderDate.lt(TEST_END)].copy()
    prevalence = float(train.target.mean())
    groups = train.groupby("productGroup").target.agg(["sum", "count"])
    group_rates = (groups["sum"] + 100 * prevalence) / (groups["count"] + 100)
    scores = {
        "constant": np.full(len(holdout), prevalence),
        "product_group_rate": holdout.productGroup.map(group_rates).fillna(prevalence),
        "line_catboost": fit_scores(train, holdout, LINE_FEATURES),
        "basket_catboost": fit_scores(train, holdout, LINE_FEATURES + BASKET_FEATURES),
    }
    with args.archive.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    report = {
        "archive_sha256": checksum,
        "fit_rows": len(train),
        "fit_return_rate": prevalence,
        "holdout_rows": len(holdout),
        "holdout_return_rate": float(holdout.target.mean()),
        "overall": {name: metrics(holdout.target, score) for name, score in scores.items()},
        "by_month": {},
    }
    months = holdout.orderDate.dt.strftime("%Y-%m")
    for month in sorted(months.unique()):
        mask = months.eq(month)
        report["by_month"][month] = {
            "rows": int(mask.sum()),
            "return_rate": float(holdout.target[mask].mean()),
            "models": {name: metrics(holdout.target[mask], score[mask]) for name, score in scores.items()},
        }
    output = json.dumps(report, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
