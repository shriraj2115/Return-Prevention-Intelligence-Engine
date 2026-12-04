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
JOIN_KEYS = ["orderID", "articleID", "colorCode", "sizeCode"]
COLUMNS = [*CATEGORIES, "quantity", "price", "rrp", "orderDate", *JOIN_KEYS[:-1]]
FIT_END = pd.Timestamp("2015-04-01")
TEST_START = pd.Timestamp("2015-07-01")
TEST_END = pd.Timestamp("2015-10-01")


def attach_competition_labels(lines, labels):
    if lines[JOIN_KEYS].isna().any().any() or labels[JOIN_KEYS].isna().any().any():
        raise ValueError("Competition order-line keys must be complete")
    joined = lines.merge(labels, on=JOIN_KEYS, how="outer", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Competition orders and labels must match exactly")
    if not joined.returnQuantity.between(0, joined.quantity).all():
        raise ValueError("Competition return quantities must be within ordered quantities")
    return joined.drop(columns="_merge")


def prepare(lines):
    lines = lines.loc[lines.quantity.gt(0) & lines.orderDate.notna()].copy()
    order = ["orderDate", "orderID"]
    lines["basket_quantity"] = lines.groupby(order).quantity.transform("sum")
    lines["article_size_count"] = lines.groupby(order + ["articleID", "colorCode"]).sizeCode.transform("nunique")
    lines = lines.loc[lines.returnQuantity.between(0, lines.quantity)].copy()
    lines[CATEGORIES] = lines[CATEGORIES].fillna("unknown")
    lines["weekday"] = lines.orderDate.dt.dayofweek
    lines["target"] = lines.returnQuantity.gt(0).astype(int)
    return lines[["orderDate", "articleID", "target", *LINE_FEATURES, *BASKET_FEATURES]]


def fit_scores(train, holdout, features):
    model = CatBoostClassifier(
        iterations=100, depth=5, learning_rate=.1, cat_features=CATEGORIES,
        random_seed=42, thread_count=4, verbose=False, allow_writing_files=False, has_time=True,
    )
    model.fit(train[features], train.target)
    return model.predict_proba(holdout[features])[:, 1]


def metrics(labels, scores):
    return {
        "average_precision": float(average_precision_score(labels, scores)) if labels.nunique() == 2 else None,
        "brier": float(brier_score_loss(labels, scores)),
        "mean_risk": float(np.mean(scores)),
    }


def slice_metrics(holdout, scores, slices):
    report = {}
    for name, mask in slices.items():
        labels = holdout.target[mask]
        if len(labels):
            report[name] = {
                "rows": len(labels),
                "return_rate": float(labels.mean()),
                "models": {model: metrics(labels, score[mask]) for model, score in scores.items()},
            }
    return report


def return_risk_slices(train, holdout):
    known_article = holdout.articleID.isin(train.articleID.dropna().unique())
    new_article = holdout.articleID.notna() & ~known_article
    multi_size = holdout.article_size_count.gt(1)
    single_size = holdout.article_size_count.eq(1)
    return {
        "fit_article_single_size": known_article & single_size,
        "fit_article_multiple_sizes": known_article & multi_size,
        "new_article_single_size": new_article & single_size,
        "new_article_multiple_sizes": new_article & multi_size,
        "unknown_article_or_size": holdout.articleID.isna() | ~(single_size | multi_size),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="DMC 2016 data ZIP")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--competition-holdout", action="store_true",
                        help="score the frozen recipes on the October–December competition orders")
    args = parser.parse_args()
    name = "competition" if args.competition_holdout else "evaluation"
    output_path = args.output or Path("artifacts/fashion") / f"{name}.json"
    types = dict.fromkeys([*CATEGORIES, *JOIN_KEYS], "string")
    with ZipFile(args.archive) as archive:
        with archive.open("orders_train.txt") as source:
            lines = pd.read_csv(source, sep=";", usecols=[*COLUMNS, "returnQuantity"],
                                parse_dates=["orderDate"], dtype=types)
        if args.competition_holdout:
            with archive.open("orders_class.txt") as source:
                competition = pd.read_csv(source, sep=";", usecols=COLUMNS,
                                          parse_dates=["orderDate"], dtype=types)
            with archive.open("realclass_DMC_2016.txt") as source:
                labels = pd.read_csv(source, sep=";", usecols=[*JOIN_KEYS, "returnQuantity"], dtype=types)
            holdout = prepare(attach_competition_labels(competition, labels))
    rows = prepare(lines)
    del lines
    train = rows.loc[rows.orderDate.lt(FIT_END)].sort_values("orderDate", kind="stable")
    if not args.competition_holdout:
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
        "holdout_source": "competition" if args.competition_holdout else "historical",
        "fit_rows": len(train),
        "fit_return_rate": prevalence,
        "holdout_rows": len(holdout),
        "holdout_return_rate": float(holdout.target.mean()),
        "overall": {name: metrics(holdout.target, score) for name, score in scores.items()},
        "by_article_and_sizes": slice_metrics(holdout, scores, return_risk_slices(train, holdout)),
    }
    months = holdout.orderDate.dt.strftime("%Y-%m")
    report["by_month"] = slice_metrics(holdout, scores, {month: months.eq(month) for month in sorted(months.unique())})
    output = json.dumps(report, indent=2) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
