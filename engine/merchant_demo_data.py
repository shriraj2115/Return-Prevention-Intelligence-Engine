"""Generate fictional multi-merchant event histories for the offline demo."""
from collections import Counter
from datetime import timedelta
from heapq import heappop, heappush

import numpy as np

from .cohorts import Event, utc


# Each merchant has a different payment mix, operation profile and return policy.
MERCHANTS = {
    "fictional-apparel": (.69, .05, .19, 21),
    "fictional-home": (.40, .02, .08, 14),
    "fictional-accessories": (.53, .08, .12, 10),
}
REASONS = ("unavailable", "address", "payment", "delay", "disputed")


def merchant_events(merchant, profile, start, seed, early_requests, shipment_dimensions, n=6000):
    rng = np.random.default_rng(seed)
    cod_share, route_pressure, return_base, window = profile
    product_mix = np.arange(1, 29, dtype=float) ** -1.2
    product_mix /= product_mix.sum()
    route_mix = np.arange(1, 13, dtype=float) ** -1.1
    route_mix /= route_mix.sum()
    product_risk = rng.normal(0, .045, len(product_mix))
    route_risk = rng.uniform(0, .12, len(route_mix))
    orders = Counter()
    observed = Counter()
    adverse = Counter()
    updates = []

    def rate(group, key):
        bucket = (group, key)
        return adverse[bucket] / observed[bucket] if observed[bucket] else None

    def snapshots(stage, entity, at, features):
        yield Event(merchant, f"{entity}:{stage}:features", entity, stage, "feature", at, at, features)
        yield Event(merchant, f"{entity}:{stage}:prediction", entity, stage, "prediction", at, at)

    for index in range(n):
        at = start + timedelta(minutes=43 * index)
        while updates and updates[0][0] <= at:
            _, group, key, bad = heappop(updates)
            observed[group, key] += 1
            adverse[group, key] += bad
        shipment = f"shipment-{index}"
        customer = int(rng.integers(900 if rng.random() < .5 else 11000))
        sku = int(rng.choice(len(product_mix), p=product_mix))
        route = int(rng.choice(len(route_mix), p=route_mix))
        shipment_dimensions.append((merchant, shipment, f"sku-{sku + 1:02}", f"route-{route + 1:02}"))
        seasonal = 0.5 + 0.5 * np.sin(2 * np.pi * at.timetuple().tm_yday / 90)
        cod = bool(rng.random() < cod_share + .10 * seasonal)
        incomplete = bool(rng.random() < .09 + .10 * route_risk[route] + .06 * cod)
        transit = int(np.clip(np.rint(rng.normal(3 + 13 * route_risk[route], 1.2)), 1, 9))
        order_value = int(np.clip(rng.lognormal(7.0 + sku / 90, .55), 150, 15000))
        checkout = {
            "order_value": order_value, "payment_method": "COD" if cod else "prepaid",
            "previous_orders": orders[customer], "historical_rto_rate": rate("customer", customer),
            "sku_return_rate": rate("sku", sku), "route_rto_rate": rate("route", route),
            "estimated_delivery_days": transit, "address_complete": not incomplete,
        }
        orders[customer] += 1
        yield from snapshots("checkout", shipment, at, checkout)

        delay = int(rng.poisson(.45 + seasonal + 3 * route_risk[route]))
        ndr_at = at + timedelta(days=transit + delay, hours=1)
        attempts = min(3, 1 + int(rng.poisson(.38 + .30 * seasonal)))
        p_ndr = .10 + route_pressure + .09 * cod + .19 * incomplete + .06 * seasonal + route_risk[route]
        has_ndr = rng.random() < p_ndr
        reason = str(rng.choice(REASONS, p=[.32, .24, .17, .19, .08]))
        late_reason = bool(rng.random() < .16)
        ambiguous = bool(rng.random() < .15)
        p_rto = (
            .16 + .09 * cod + .085 * incomplete + .045 * delay + .04 * attempts
            + .08 * (reason == "address") + .06 * (reason == "payment") + route_risk[route]
        ) if has_ndr else .018 + .025 * cod + .035 * incomplete + .36 * route_risk[route]
        call_happens = has_ndr and rng.random() < .73
        latent_friction = rng.normal(0, .08)
        rto = rng.random() < np.clip(p_rto + latent_friction, .007, .91)
        closed = ndr_at + timedelta(days=2) if has_ndr else at + timedelta(days=transit)
        ingested = closed + timedelta(hours=int(rng.choice([1, 6, 24, 72], p=[.55, .27, .13, .05])))
        yield Event(merchant, f"{shipment}:outcome", shipment, "checkout", "outcome",
                    closed, ingested, outcome="rto" if rto else "delivered")
        heappush(updates, (ingested, "route", route, rto))
        heappush(updates, (ingested, "customer", customer, rto))

        if has_ndr:
            ndr = dict(checkout, delay_days=delay, attempts=attempts,
                       ndr_reason="unknown" if late_reason or ambiguous else reason)
            yield from snapshots("ndr", shipment, ndr_at, ndr)
            if late_reason and not ambiguous:
                yield Event(merchant, f"{shipment}:late-ndr", shipment, "ndr", "feature",
                            ndr_at, ndr_at + timedelta(hours=8), dict(ndr, ndr_reason=reason))
            if call_happens:
                call_at = ndr_at + timedelta(hours=2)
                unknown = rng.random() < .23 + max(0., latent_friction)
                intent = "unknown" if unknown else str(rng.choice(["accept", "reschedule", "return"],
                                                                   p=[.46, .47, .07]))
                evidence = {"intent": intent, "reason": "unknown" if unknown else reason,
                            "requested_window": "evening" if intent == "reschedule" else "unknown"}
                yield from snapshots("post_call", shipment, call_at, dict(ndr, evidence=evidence))

        if not rto:
            item = f"item-{index}"
            return_days = window + (7 if sku % 6 == 0 else 0)
            maturity = closed + timedelta(days=return_days)
            final_ingestion = maturity + timedelta(hours=int(rng.choice([2, 12, 48], p=[.65, .27, .08])))
            return_risk = return_base + product_risk[sku] + .035 * cod + .075 * seasonal
            returned = rng.random() < np.clip(return_risk + rng.normal(0, .05), .015, .55)
            yield from snapshots("delivered_item", item, closed,
                                 dict(checkout, return_window_days=return_days))
            if returned and rng.random() < .84:
                request_at = closed + timedelta(days=int(rng.integers(1, return_days)))
                early_requests.append((merchant, item, utc(request_at)))
            yield Event(merchant, f"{item}:outcome", item, "delivered_item", "outcome",
                        maturity, final_ingestion, outcome="returned" if returned else "kept")
            heappush(updates, (final_ingestion, "sku", sku, returned))
