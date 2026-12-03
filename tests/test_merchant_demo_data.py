from datetime import datetime, timedelta, timezone
import sqlite3

from engine.cohorts import append_events, initialize, training_rows
from engine.merchant_demo_data import MERCHANTS, merchant_events


def test_merchant_demo_keeps_late_courier_reports_and_unmatured_returns_out_of_features():
    start = datetime(2025, 6, 1, tzinfo=timezone.utc)
    requests = []
    dimensions = []
    merchant, profile = next(iter(MERCHANTS.items()))
    events = list(merchant_events(merchant, profile, start, 192, requests, dimensions, n=240))
    assert sum(row[2] == "sku-01" for row in dimensions) > len(dimensions) // 4
    assert sum(row[3] == "route-01" for row in dimensions) > len(dimensions) // 4
    with sqlite3.connect(":memory:") as db:
        initialize(db)
        append_events(db, events)
        cutoff = start + timedelta(days=60)
        first = next(training_rows(db, "checkout", cutoff))
        assert first["previous_orders"] == 0
        assert first["historical_rto_rate"] is None
        assert first["sku_return_rate"] is None
        assert first["route_rto_rate"] is None

        delayed = {event.entity_id for event in events if event.event_id.endswith(":late-ndr")}
        assert delayed
        ndr = {row["entity_id"]: row for row in training_rows(db, "ndr", cutoff)}
        assert all(ndr[entity]["ndr_reason"] == "unknown" for entity in delayed)

        assert requests
        assert not list(training_rows(db, "delivered_item", start + timedelta(days=15)))
        assert any(row["target"] for row in training_rows(db, "delivered_item", cutoff))
