from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")

class CheckoutFeatures(Strict):
    order_value: float = Field(ge=0, le=1_000_000)
    payment_method: Literal["COD", "prepaid"]
    previous_orders: int = Field(ge=0)
    historical_rto_rate: float | None = Field(default=None, ge=0, le=1)
    sku_return_rate: float | None = Field(default=None, ge=0, le=1)
    route_rto_rate: float | None = Field(default=None, ge=0, le=1)
    estimated_delivery_days: int = Field(ge=0, le=90)
    address_complete: bool

class NDRFeatures(CheckoutFeatures):
    delay_days: int = Field(ge=0, le=90)
    attempts: int = Field(ge=1, le=20)
    ndr_reason: Literal["unavailable", "address", "payment", "delay", "disputed", "unknown"]

class Evidence(Strict):
    intent: Literal["accept", "reschedule", "cancel", "return", "unknown"] = "unknown"
    reason: Literal["unavailable", "address", "payment", "delay", "disputed", "size", "damage", "defect", "compatibility", "changed_mind", "unknown"] = "unknown"
    preferred_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    requested_window: Literal["morning", "afternoon", "evening", "unknown"] = "unknown"

class ShipmentContext(Strict):
    shipment_id: str = Field(min_length=1, max_length=100)
    status: Literal["ndr", "delivered", "rto", "in_transit"]
    remaining_attempts: int = Field(ge=0)
    reattempt_supported: bool
    preferred_date_supported: bool = False
    # Mock context only. Production must read authoritative courier state.

class DecisionRequest(Strict):
    context: ShipmentContext
    evidence: Evidence

class MockSubmission(DecisionRequest):
    customer_confirmed: bool
    idempotency_key: str = Field(min_length=8, max_length=128)
