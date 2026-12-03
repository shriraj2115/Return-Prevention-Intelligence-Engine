# Voice integration plan

VoicERA upstream: https://github.com/COSS-India/VoicEra
Sarvam-30B model card: https://huggingface.co/sarvamai/sarvam-30b

Use VoicERA for telephony/STT/TTS orchestration. Deploy a compatible Sarvam model server separately and set SARVAM_BASE_URL and SARVAM_MODEL. The optional adapter expects OpenAI-style /chat/completions with strict JSON output; actual model server compatibility and multilingual quality have not been tested. If parsing fails, clarify or escalate. Do not send unredacted customer details to unapproved providers.

Proposed agent flow:
1. Identify the merchant and disclose AI; verify appropriate recipient before order details.
2. Ask permission to continue. One question at a time, preferred language.
3. Extract only explicit customer statements through /v1/extract.
4. Call /v1/decide using trusted shipment state.
5. Read the eligible action back; obtain explicit confirmation. Do not infer it from transcript classification.
6. Use mock submission in demo only. A real integration must use a server-side confirmation ledger and authoritative state checks.
7. Provide an honest request status, offer human assistance, respect opt-out.

VoicERA connection and speech providers are not yet wired. The API is a proposed integration contract, not a tested upstream plugin. Begin with text simulation. Do not enable outbound calling until approved channels, identity, recording/retention, opt-out and applicable telecom obligations are reviewed.

## Offline simulation and upstream source review

Run `python -m engine.voice_sim --language hi` or use `--language en`.
The simulation sends a fictional text turn through the extraction adapter with
a scripted HTTP response, then runs the deterministic policy. It stops at the
confirmation prompt. It makes no network requests and emits no courier action.
The script tests request and response handling. Model language quality and speech
recognition require separate evaluation.

Add `--response timeout` or `--response invalid-json` to exercise the
failure path offline. Both scenarios mark extraction unavailable, supply
unknown evidence to policy and ask for clarification without opening a
confirmation step. The local extraction API returns 503 for upstream
transport, response format and evidence validation failures. Windows with
Python 3.11.9 passed all 24 tests, including the simulated failure cases.

- VoicERA source reviewed at `173d639b763c6d7d44f515f2007779e5dd20bf74`.
  The Pipecat runtime registers an `on_user_turn_stopped` handler on its user
  aggregator. The handler is part of upstream turn logging and is a candidate
  insertion point for a controlled integration. The runtime and its credential
  and privacy behavior still require execution tests.
  [Pinned turn handler](https://github.com/COSS-India/VoicEra/blob/173d639b763c6d7d44f515f2007779e5dd20bf74/apps/runtime/services/pipecat/events/logging.py)
- Sarvam-30B model card reviewed at `2784c524a2f2a08f597adc5530d13ec66079e347`.
  The card documents SGLang and vLLM setup. RPIE's adapter expects
  `choices[0].message.content` to contain one JSON object conforming to
  `Evidence`. Offline tests cover valid scripted responses and malformed JSON.
  A pinned serving build and actual model response conformance remain to be tested.
  [Pinned model card](https://huggingface.co/sarvamai/sarvam-30b/blob/2784c524a2f2a08f597adc5530d13ec66079e347/README.md)
