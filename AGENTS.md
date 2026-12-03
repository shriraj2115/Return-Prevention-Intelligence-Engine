# Codex development instructions

Build the Return Prevention Intelligence Engine incrementally. This repo is public. Never commit credentials, private business research, merchant data, customer recordings or personal identifiers. Never enable real telephony or courier writes in a demo.

Priorities:
1. Run python -m engine.train and python -m pytest -q. Fix failures and record actual test results.
2. Add CI, dependency lock and persistent event/feature schemas with point-in-time joins. Separate checkout, NDR, post-call and matured delivered-item cohorts.
3. Add post-delivery return reason taxonomy, multi-label extraction evaluation, calibrated risk models, temporal validation and merchant-specific drift checks.
4. Validate VoicERA upstream extension hooks and Sarvam-30B server JSON behavior against pinned versions. Add a local simulated voice session before live speech.
5. Build secure multi-tenant merchant integration, signed webhooks, action confirmation ledger, immutable audit log and persistent idempotent mock courier adapter.
6. Add dashboards for reason-specific RTO/returns, costs, customer experience, and verified experiment outcomes.
7. Add randomized intervention experiments and uplift models only after genuine authorized outcome data exists.

Keep LLM extraction separate from policy and execution. Preserve customer rights. No automatic cancellation, fraud accusations, denial of service or irreversible action from ML scores. Log unknowns and evidence; no fabricated confidence scores. Document missing features and tests honestly. Do not claim IP novelty, real savings or partner endorsement.
