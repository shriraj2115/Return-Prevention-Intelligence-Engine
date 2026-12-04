import pandas as pd

from engine.fashion_benchmark import CATEGORIES, prepare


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
