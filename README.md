# Return Prevention Intelligence Engine (RPIE)

Experimental India-focused e-commerce intelligence system: predict shipment risk, extract customer intent, validate recovery actions, and measure realized outcomes.

## Run locally (Python 3.11)

    python -m venv .venv
    # Windows: .venv\Scripts\Activate.ps1
    # Linux/macOS: source .venv/bin/activate
    python -m pip install --require-hashes -r requirements.lock
    python -m engine.train
    python -m pytest -q
    # Windows PowerShell: $env:ENGINE_TOKEN = "replace-with-a-long-local-secret"
    # Linux/macOS: export ENGINE_TOKEN="replace-with-a-long-local-secret"
    uvicorn engine.api:app --host 127.0.0.1 --port 8080

Open http://127.0.0.1:8080/docs and authorize with the token. Run python -m engine.demo in another terminal with the same token to exercise the simulated workflow.

## Implemented
- Synthetic checkout, NDR, post-call, and delivered-item CatBoost training.
- SQLite point-in-time cohort joins, time-ordered fitting and calibration, and synthetic holdout metrics.
- Versioned post-delivery reason taxonomy and offline multi-label evaluation.
- Hashed Python 3.11 dependency lock and CI for synthetic training and tests.
- Typed real-time conversation evidence and deterministic next-action policy.
- Mock courier submission, idempotent within a single running process.
- Optional OpenAI-compatible inference adapter for self-hosted Sarvam-30B and an offline voice-turn simulation. See [voice integration](docs/voice.md).
- Intent-to-treat experiment metrics and sample tests.

## Planned
VoicERA telephony wiring, authorized post-call and item model validation, merchant and courier connectors, production drift alerting, and randomized uplift modelling. See AGENTS.md, docs/architecture.md, and docs/training.md.

Upstream: https://github.com/COSS-India/VoicEra and https://huggingface.co/sarvamai/sarvam-30b .

**Prototype only.** All generated data are fictional. No live calls, real courier writes, production authorization or demonstrated savings. Local single-process demo, not a multi-tenant service. This public repository must contain no personal data, secrets or confidential research. Open weights do not make hosting, speech services or telephony free. Confirm upstream licenses and deployment compatibility before use.

## Hackathon call studio

After training and starting the local API, open http://127.0.0.1:8080/studio
and enter the same local `ENGINE_TOKEN`. Select a customer scenario and
run the turn. The studio displays both model scores, the extracted JSON,
the policy reply, and a mock receipt after explicit confirmation when eligible.
See [studio REST flow](docs/studio.md).

For a longer, three-merchant synthetic modeling exercise, run
`python -m engine.train --merchant-demo`. It writes separate artifacts under
`artifacts/merchant-demo` and compares each model against a payment-method
baseline on later dates. See [training and holdout results](docs/training.md).
