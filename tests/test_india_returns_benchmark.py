import pandas as pd

from engine.india_returns_benchmark import CHECKOUT, prepare


def test_return_requests_use_delivery_horizon_and_exclude_rto():
    rows = pd.DataFrame({
        **{name: ["known"] * 5 for name in CHECKOUT},
        "order_datetime": ["2025-06-01"] * 5,
        "delivered_datetime": ["2025-06-04 11:00:00"] * 5,
        "return_requested_date": ["2025-06-04", "2025-06-15", None, None, "2025-06-03"],
        "item_status": ["Returned", "Returned", "Delivered", "RTO", "Returned"],
        "is_returned": [True, True, False, False, True],
    })
    result = prepare(rows)
    assert result.target.tolist() == [1, 0, 0]
    assert result.mature_on.eq(pd.Timestamp("2025-06-14")).all()
    assert "return_requested_date" not in result.columns
