"""Versioned local event store and point-in-time training cohort extraction."""
from dataclasses import dataclass
from datetime import datetime, timezone
import sqlite3
from typing import Literal

from pydantic import Field

from .schema import CheckoutFeatures, Evidence, NDRFeatures, Strict

Stage = Literal["checkout", "ndr", "post_call", "delivered_item"]
ShipmentOutcome = Literal["delivered", "rto", "cancelled"]
ItemOutcome = Literal["returned", "kept"]


class PostCallFeatures(NDRFeatures):
    evidence: Evidence


class DeliveredItemFeatures(CheckoutFeatures):
    return_window_days: int = Field(ge=0, le=365)


SCHEMAS = {
    "checkout": CheckoutFeatures,
    "ndr": NDRFeatures,
    "post_call": PostCallFeatures,
    "delivered_item": DeliveredItemFeatures,
}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cohort_event_v1 (
    merchant_id TEXT NOT NULL CHECK (length(merchant_id) > 0),
    event_id TEXT NOT NULL CHECK (length(event_id) > 0),
    entity_id TEXT NOT NULL CHECK (length(entity_id) > 0),
    stage TEXT NOT NULL CHECK (stage IN ('checkout','ndr','post_call','delivered_item')),
    kind TEXT NOT NULL CHECK (kind IN ('feature','prediction','outcome')),
    occurred_at TEXT NOT NULL,
    known_at TEXT NOT NULL CHECK (known_at >= occurred_at),
    features TEXT,
    outcome TEXT,
    CHECK ((kind = 'feature') = (features IS NOT NULL)),
    CHECK ((kind = 'outcome') = (outcome IS NOT NULL)),
    CHECK (kind != 'outcome' OR stage IN ('checkout', 'delivered_item')),
    CHECK (outcome IS NULL OR
           (stage = 'delivered_item' AND outcome IN ('returned','kept')) OR
           (stage != 'delivered_item' AND outcome IN ('delivered','rto','cancelled'))),
    PRIMARY KEY (merchant_id, event_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS cohort_entity_lookup_v1
    ON cohort_event_v1 (merchant_id, entity_id, stage, kind, occurred_at, known_at, event_id);
"""

COHORT_SQL = """
WITH eligible_predictions AS (
    SELECT *, row_number() OVER (
        PARTITION BY merchant_id, entity_id
        ORDER BY occurred_at, known_at, event_id
    ) AS position
    FROM cohort_event_v1
    WHERE kind = 'prediction' AND stage = :stage AND known_at <= :cutoff
)
SELECT p.merchant_id, p.entity_id, p.occurred_at AS predicted_at,
       f.features, o.outcome, o.known_at AS label_known_at
FROM eligible_predictions AS p
JOIN cohort_event_v1 AS f ON f.merchant_id = p.merchant_id AND f.event_id = (
    SELECT event_id FROM cohort_event_v1
    WHERE merchant_id = p.merchant_id AND entity_id = p.entity_id
      AND stage = p.stage AND kind = 'feature'
      AND occurred_at <= p.occurred_at AND known_at <= p.occurred_at
    ORDER BY occurred_at DESC, known_at DESC, event_id DESC LIMIT 1
)
JOIN cohort_event_v1 AS o ON o.merchant_id = p.merchant_id AND o.event_id = (
    SELECT event_id FROM cohort_event_v1
    WHERE merchant_id = p.merchant_id AND entity_id = p.entity_id
      AND stage = CASE WHEN p.stage = 'delivered_item' THEN p.stage ELSE 'checkout' END
      AND kind = 'outcome' AND known_at <= :cutoff
    ORDER BY occurred_at DESC, known_at DESC, event_id DESC LIMIT 1
)
WHERE p.position = 1 AND o.occurred_at > p.occurred_at AND o.outcome != 'cancelled'
  AND (p.stage != 'delivered_item' OR
       julianday(o.occurred_at) >= julianday(p.occurred_at) +
           json_extract(f.features, '$.return_window_days'))
ORDER BY p.occurred_at, p.merchant_id, p.entity_id
"""


def utc(value: datetime) -> str:
    if value.utcoffset() is None:
        raise ValueError("Timestamps must include a timezone")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


@dataclass(frozen=True)
class Event:
    merchant_id: str
    event_id: str
    entity_id: str
    stage: Stage
    kind: Literal["feature", "prediction", "outcome"]
    occurred_at: datetime
    known_at: datetime
    features: dict | None = None
    outcome: ShipmentOutcome | ItemOutcome | None = None

    def record(self):
        payload = None
        if self.features is not None:
            payload = SCHEMAS[self.stage].model_validate(self.features).model_dump_json()
        return (self.merchant_id, self.event_id, self.entity_id, self.stage, self.kind,
                utc(self.occurred_at), utc(self.known_at), payload, self.outcome)


def initialize(db: sqlite3.Connection) -> None:
    db.executescript(SCHEMA_SQL)


def append_events(db: sqlite3.Connection, events) -> None:
    """Append a batch atomically. Duplicate event IDs fail the entire batch."""
    with db:
        db.executemany(
            "INSERT INTO cohort_event_v1 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (event.record() for event in events),
        )


def training_rows(db: sqlite3.Connection, stage: Stage, cutoff: datetime):
    for merchant, entity, predicted_at, payload, outcome, label_known_at in db.execute(
        COHORT_SQL, {"stage": stage, "cutoff": utc(cutoff)}
    ):
        yield {
            **SCHEMAS[stage].model_validate_json(payload).model_dump(),
            "merchant_id": merchant,
            "entity_id": entity,
            "predicted_at": predicted_at,
            "label_known_at": label_known_at,
            "target": int(outcome in ("rto", "returned")),
        }


def prediction_timestamps(db: sqlite3.Connection, stage: Stage, cutoff: datetime):
    """Derive fold boundaries independently of label availability and outcomes."""
    rows = db.execute(
        """
        SELECT DISTINCT first_prediction FROM (
            SELECT min(occurred_at) AS first_prediction
            FROM cohort_event_v1
            WHERE stage = ? AND kind = 'prediction' AND known_at <= ?
            GROUP BY merchant_id, entity_id
        )
        ORDER BY first_prediction
        """,
        (stage, utc(cutoff)),
    )
    return [timestamp for timestamp, in rows]
