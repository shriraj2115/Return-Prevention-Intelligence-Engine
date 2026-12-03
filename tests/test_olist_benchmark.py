import pandas as pd

from engine.olist_benchmark import DELIVERY, ESTIMATE, FEATURES, PURCHASE, delivered_cohort


def test_olist_cohort_respects_maturity_and_compares_calendar_dates():
    orders = pd.DataFrame(
        [
            ("delivered", "2018-01-01", "2018-01-05", "2018-01-05 22:00"),
            ("delivered", "2018-01-01", "2018-01-05", "2018-01-06"),
            ("canceled", "2018-01-01", "2018-01-05", None),
            ("delivered", "2018-03-01", "2018-03-05", "2018-03-05"),
            ("delivered", "2018-01-01", "2018-01-05", "2018-03-15"),
        ],
        columns=["order_status", PURCHASE, ESTIMATE, DELIVERY],
    )
    for column in (PURCHASE, ESTIMATE, DELIVERY):
        orders[column] = pd.to_datetime(orders[column], format="mixed")
    result = delivered_cohort(orders, pd.Timestamp("2018-01-01"),
                              pd.Timestamp("2018-04-01"), pd.Timestamp("2018-04-01"))
    assert result.target.tolist() == [0, 1]
    assert result[FEATURES].iloc[0].tolist() == [4, 0, 0]
