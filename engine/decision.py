from datetime import date
from .schema import DecisionRequest

def decide(req: DecisionRequest):
    c, e = req.context, req.evidence
    def result(action, message, **kwargs):
        return dict(action=action, customer_message=message, **kwargs)
    if e.intent in ("cancel", "return"):
        return result("human_merchant_resolution", "I will refer your requested cancellation or return to the merchant. This does not change your rights.")
    if e.reason == "disputed":
        return result("human_review", "The reported delivery attempt needs investigation.")
    if c.status != "ndr" or not c.reattempt_supported or c.remaining_attempts == 0:
        return result("human_review", "Another delivery attempt is not confirmed as available.")
    if e.intent not in ("accept", "reschedule"):
        return result("clarify", "Would you like another delivery attempt?")
    if e.reason == "address":
        return result("human_review", "Your address needs secure verification before a delivery request.")
    if e.preferred_date:
        try:
            date.fromisoformat(e.preferred_date)
        except ValueError:
            return result("clarify", "Please confirm a valid delivery date.")
    return result("request_reattempt", "I can request another delivery attempt. The courier has not guaranteed a date or time. Shall I submit it?",
        preferred_date=e.preferred_date if c.preferred_date_supported else None,
        requested_window=e.requested_window, date_guaranteed=False, window_guaranteed=False)
