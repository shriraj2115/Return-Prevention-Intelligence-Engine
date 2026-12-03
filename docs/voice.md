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
