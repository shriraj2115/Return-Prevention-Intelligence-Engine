import pandas as pd
import pytest

from engine.fashion_benchmark import CATEGORIES, JOIN_KEYS, attach_competition_labels, prepare


def test_basket_features_use_checkout_lines_and_keep_purchase_dates_separate():
    lines = pd.DataFrame({
        **{name: ["known"] * 3 for name in CATEGORIES},
        "sizeCode": ["S", "M", "L"],
        "orderDate": pd.to_datetime(["2015-01-01", "2015-01-01", "2015-01-02"]),
        "orderID": ["same"] * 3,
        "articleID": ["article"] * 3,
        "colorCode": ["color"] * 3,
        "quantity": [1, 2, 1],
        "returnQuantity": [1, 3, 0],
        "price": [25.0] * 3,
        "rrp": [40.0] * 3,
    })
    features = prepare(lines)
    assert features.basket_quantity.tolist() == [3, 1]
    assert features.article_size_count.tolist() == [2, 1]
    assert features.target.tolist() == [1, 0]
    assert "orderID" not in features and "returnQuantity" not in features


def test_competition_labels_join_by_key_and_reject_ambiguous_or_missing_matches():
    lines = pd.DataFrame(
        [("one", "sku", "01", "M", 2), ("two", "sku", "01", "M", 1)],
        columns=[*JOIN_KEYS, "quantity"],
    )
    labels = lines.loc[:, JOIN_KEYS].assign(returnQuantity=[2, 0]).iloc[::-1]
    joined = attach_competition_labels(lines, labels).set_index("orderID")
    assert joined.returnQuantity.to_dict() == {"one": 2, "two": 0}
    with pytest.raises(ValueError, match="match exactly"):
        attach_competition_labels(lines, labels.iloc[:1])
    with pytest.raises(pd.errors.MergeError):
        attach_competition_labels(lines, pd.concat([labels, labels.iloc[:1]]))
    with pytest.raises(ValueError, match="within ordered quantities"):
        attach_competition_labels(lines, labels.assign(returnQuantity=3))
