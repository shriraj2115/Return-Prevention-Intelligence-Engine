from datetime import datetime, timedelta, timezone
import sqlite3

import numpy as np
import pandas as pd
import pytest

from engine.cohorts import Event, append_events, initialize, training_rows
from engine.train import evaluate_calibration_selection, generate, synthetic_events, temporal_partitions

START = datetime(2025, 1, 1, tzinfo=timezone.utc)
CHECKOUT = dict(order_value=500, payment_method="COD", previous_orders=0,
                estimated_delivery_days=3, address_complete=True)
NDR = dict(CHECKOUT, delay_days=1, attempts=1, ndr_reason="unknown")


@pytest.fixture
def db(tmp_path):
    with sqlite3.connect(tmp_path / "events.sqlite") as connection:
        initialize(connection)
        yield connection
    connection.close()


def event(event_id, stage, kind, day, *, known=None, merchant="m1",
          features=None, outcome=None, entity="shared"):
    return Event(merchant, event_id, entity, stage, kind, START + timedelta(days=day),
                 START + timedelta(days=day if known is None else known), features, outcome)


def test_point_in_time_join_and_shared_shipment_outcome(db):
    events = [
        event("checkout-features", "checkout", "feature", 0, features=CHECKOUT),
        event("checkout", "checkout", "prediction", 1),
        event("late", "checkout", "feature", 1, known=2, features=dict(CHECKOUT, order_value=800)),
        event("future", "checkout", "feature", 2, features=dict(CHECKOUT, order_value=900)),
        event("foreign", "checkout", "feature", 1, merchant="m2", features=dict(CHECKOUT, order_value=999)),
        event("ndr-features", "ndr", "feature", 2, features=NDR),
        event("ndr", "ndr", "prediction", 2),
        event("post-features", "post_call", "feature", 3, features=dict(NDR, evidence={"intent": "accept"})),
        event("post", "post_call", "prediction", 3),
        event("result", "checkout", "outcome", 4, known=5, outcome="rto"),
        event("result", "checkout", "outcome", 4, merchant="m2", outcome="delivered"),
    ]
    append_events(db, events)
    assert list(training_rows(db, "checkout", START + timedelta(days=4))) == []
    cutoff = START + timedelta(days=5)
    checkout, = training_rows(db, "checkout", cutoff)
    ndr, = training_rows(db, "ndr", cutoff)
    post_call, = training_rows(db, "post_call", cutoff)
    assert checkout["order_value"] == 500
    assert checkout["historical_rto_rate"] is None
    assert checkout["target"] == ndr["target"] == post_call["target"] == 1
    assert "ndr_reason" not in checkout and "evidence" not in ndr
    assert post_call["evidence"]["intent"] == "accept"


def test_mature_item_and_cancelled_shipment(db):
    append_events(db, [
        event("checkout-features", "checkout", "feature", 0, features=CHECKOUT),
        event("checkout", "checkout", "prediction", 0),
        event("cancel", "checkout", "outcome", 1, outcome="cancelled"),
        event("item-features", "delivered_item", "feature", 2,
              features=dict(CHECKOUT, return_window_days=7)),
        event("delivery", "delivered_item", "prediction", 2),
        event("early-return", "delivered_item", "outcome", 3, outcome="returned"),
        event("item-final", "delivered_item", "outcome", 9, known=10, outcome="returned"),
    ])
    assert list(training_rows(db, "delivered_item", START + timedelta(days=9))) == []
    cutoff = START + timedelta(days=10)
    item, = training_rows(db, "delivered_item", cutoff)
    assert item["target"] == 1
    assert list(training_rows(db, "checkout", cutoff)) == []


def test_duplicate_event_rolls_back_batch(db):
    first = event("first", "checkout", "prediction", 0)
    with pytest.raises(sqlite3.IntegrityError):
        append_events(db, [first, first])
    assert db.execute("SELECT count(*) FROM cohort_event_v1").fetchone() == (0,)


def test_synthetic_call_and_item_predictions_stay_in_their_eligible_cohorts(db):
    append_events(db, synthetic_events(generate(n=240), START))
    cutoff = START + timedelta(days=4)
    ndr_rows = {row["entity_id"]: row for row in training_rows(db, "ndr", cutoff)}
    calls = list(training_rows(db, "post_call", cutoff))
    assert calls
    for row in calls:
        ndr = ndr_rows[row["entity_id"]]
        assert ndr["predicted_at"] < row["predicted_at"] < row["label_known_at"]
        assert row["target"] == ndr["target"]

    delivered_count = sum(row["target"] == 0 for row in training_rows(db, "checkout", cutoff))
    items = list(training_rows(db, "delivered_item", cutoff))
    assert len(items) == delivered_count
    assert not list(training_rows(db, "delivered_item", START + timedelta(days=1)))
    assert {row["target"] for row in items} == {0, 1}


def test_temporal_partitions_use_labels_known_before_next_boundary(db):
    events = []
    for day in range(20):
        entity = str(day)
        events.extend([
            event(f"f{day}", "checkout", "feature", day, features=CHECKOUT, entity=entity),
            event(f"p{day}", "checkout", "prediction", day, entity=entity),
        ])
        if day != 14:
            events.append(event(f"o{day}", "checkout", "outcome", day + 2, entity=entity,
                                outcome="rto" if day % 2 else "delivered"))
    events.append(event("late-correction", "checkout", "outcome", 2, known=12,
                        entity="0", outcome="rto"))
    append_events(db, events)
    cutoff = START + timedelta(days=22)
    train, calibration, test = temporal_partitions(db, "checkout", cutoff)
    assert train.entity_id.tolist() == list(map(str, range(10)))
    assert calibration.entity_id.tolist() == ["12", "13"]
    assert test.entity_id.tolist() == ["16", "17", "18", "19"]
    assert train.iloc[0].target == 0
    assert next(training_rows(db, "checkout", cutoff))["target"] == 1


def test_calibration_selection_excludes_equal_boundary_and_late_labels():
    frame = pd.DataFrame({
        "predicted_at": range(8),
        "label_known_at": [1, 2, 4, 5, 5, 6, 7, 8],
        "target": [0, 1, 1, 0, 0, 1, 0, 1],
    })
    result = evaluate_calibration_selection(frame, np.zeros(len(frame)))
    assert result["validation_start"] == 4
    assert result["fit_count"] == 2
    assert result["validation_count"] == 4
    assert result["validation_brier"] == {"identity": .25, "logistic": .25}
    assert result["selected"] == "identity"


def test_merchant_monitoring_keeps_small_cohorts_separate():
    from engine.train import merchant_risk_summary, merchant_window_changes

    frame = pd.DataFrame({
        "merchant_id": ["m1", "m1", "m2"],
        "target": [0, 1, 0],
        "feature": [None, 1, 1],
        "payment_method": ["COD", "prepaid", "COD"],
    })
    summary = merchant_risk_summary(frame, [.1, .9, .3], ["feature"])
    assert summary["m1"]["observed_rate"] == .5
    assert summary["m1"]["feature_missing_rate"]["feature"] == .5
    assert summary["m2"]["count"] == 1
    assert summary["m2"]["brier"] == pytest.approx(.09)
    later = merchant_risk_summary(frame.iloc[[0]], [.2], ["feature"])
    changes = merchant_window_changes({"calibration": summary, "test": later})
    assert changes["m1"]["delta"]["cod_rate"] == .5
    assert changes["m1"]["delta"]["feature_missing_rate"]["feature"] == .5
    assert changes["m2"] == {"reference_count": 1, "test_count": 0, "delta": None}
