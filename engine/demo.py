import os
import httpx
def main():
    base=os.getenv("ENGINE_URL","http://127.0.0.1:8080")
    headers={"Authorization":"Bearer "+os.environ["ENGINE_TOKEN"]}
    with httpx.Client(base_url=base,headers=headers,timeout=20) as c:
        f=dict(order_value=1499,payment_method="COD",previous_orders=5,
            historical_rto_rate=.2,sku_return_rate=.22,route_rto_rate=.18,
            estimated_delivery_days=5,address_complete=True,delay_days=2,attempts=1,ndr_reason="unavailable")
        context=dict(shipment_id="SYNTH-001",status="ndr",remaining_attempts=2,
            reattempt_supported=True,preferred_date_supported=False)
        evidence=dict(intent="reschedule",reason="unavailable",requested_window="evening")
        for endpoint, payload in [("/v1/risk/ndr",f),("/v1/decide",dict(context=context,evidence=evidence)),
            ("/v1/mock/submit",dict(context=context,evidence=evidence,customer_confirmed=True,idempotency_key="demo-001"))]:
            r=c.post(endpoint,json=payload); r.raise_for_status(); print(endpoint,r.json())
if __name__=="__main__": main()
