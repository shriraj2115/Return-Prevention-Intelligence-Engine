# Return Prevention Intelligence Engine (RPIE)

Experimental India-focused e-commerce intelligence system: predict shipment risk, extract customer intent, validate recovery actions, and measure realized outcomes.

## Run locally (Python 3.11)

    python -m venv .venv
    # Windows: .venv\Scripts\Activate.ps1
    # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt
    python -m engine.train
    python -m pytest -q
    # Windows PowerShell: $env:ENGINE_TOKEN = "replace-with-a-long-local-secret"
    # Linux/macOS: export ENGINE_TOKEN="replace-with-a-long-local-secret"
    uvicorn engine.api:app --host 127.0.0.1 --port 8080

Open http://127.0.0.1:8080/docs and authorize with the token. Run python -m engine.demo in another terminal with the same token to exercise the simulated workflow.

## Implemented
- Synthetic shipment generator and separate checkout/NDR CatBoost classifiers.
- Time-ordered holdout evaluation, PR-AUC and Brier score.
- Typed real-time conversation evidence and deterministic next-action policy.
- Mock courier submission, idempotent within a single running process.
- Optional OpenAI-compatible inference adapter for self-hosted Sarvam-30B.
- Intent-to-treat experiment metrics and sample tests.

## Planned
VoicERA telephony wiring, product-level return prediction, merchant and courier connectors, persistent event storage, calibration and randomized uplift modelling. See AGENTS.md and docs/architecture.md.

Upstream: https://github.com/COSS-India/VoicEra and https://huggingface.co/sarvamai/sarvam-30b .

**Prototype only.** All generated data are fictional. No live calls, real courier writes, production authorization or demonstrated savings. Local single-process demo, not a multi-tenant service. This public repository must contain no personal data, secrets or confidential research. Open weights do not make hosting, speech services or telephony free. Confirm upstream licenses and deployment compatibility before use.
