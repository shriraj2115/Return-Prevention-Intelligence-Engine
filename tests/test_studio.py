import asyncio

import httpx

from engine.api import app


def test_studio_cases_drive_policy_and_require_explicit_mock_confirmation(monkeypatch):
    monkeypatch.setenv("ENGINE_TOKEN", "studio-test-token-only")

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            page = await client.get("/studio")
            assert page.status_code == 200 and "Intelligence pipeline" in page.text
            assert (await client.get("/v1/studio/cases")).status_code in (401, 403)
            client.headers["Authorization"] = "Bearer studio-test-token-only"
            catalog = (await client.get("/v1/studio/cases")).json()
            expected = {"retry": "request_reattempt", "dispute": "human_review", "unclear": "clarify"}
            for case in catalog["cases"]:
                body = {"case_id": case["id"], "text": case["transcript"]}
                evidence = (await client.post("/v1/studio/extract", json=body)).json()
                action = {"context": catalog["context"], "evidence": evidence}
                response = await client.post("/v1/decide", json=action)
                assert response.json()["action"] == expected[case["id"]]
                submission = {**action, "customer_confirmed": False, "idempotency_key": "studio-test-retry"}
                assert (await client.post("/v1/mock/submit", json=submission)).status_code == 409
                submission["customer_confirmed"] = True
                receipt = await client.post("/v1/mock/submit", json=submission)
                if case["id"] == "retry":
                    assert receipt.json()["courier_contacted"] is False
                    repeated = await client.post("/v1/mock/submit", json=submission)
                    assert repeated.json() == receipt.json()
                else:
                    assert receipt.status_code == 409
            invalid = await client.post("/v1/studio/extract", json={"case_id": "retry", "text": "Other"})
            assert invalid.status_code == 422

    asyncio.run(exercise())
