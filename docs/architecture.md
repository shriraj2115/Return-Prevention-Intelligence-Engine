# Technical specification

## System flow
```mermaid
flowchart TD
 A[Merchant order and shipment events] --> B[Point-in-time features]
 B --> C[Stage-specific ML risk]
 C --> D[Intervention eligibility and budget]
 D --> E[VoicERA voice session]
 E --> F[Sarvam structured evidence]
 F --> G[Deterministic policy and current shipment state]
 G --> H[Customer confirms exact eligible action]
 H --> I[Carrier adapter or human queue]
 I --> J[Actual outcome events]
 J --> K[Controlled experiment and retraining]
```

The prototype trains four synthetic models. The demo API serves checkout and NDR risk. Post-call and delivered-item artifacts are for offline experiments. There is no automatic call selection.

## Data contracts

See [synthetic training and event contracts](training.md) for the SQLite schema, cohort joins, and temporal evaluation.
Use merchant-scoped pseudonymous shipment/order-item keys. Store event_time and ingestion_time. Features must be calculated as of the prediction timestamp. Checkout features: amount, payment mode, history counts and rates, SKU return rate, route RTO rate, estimated transit, address completeness. NDR adds delay, attempts and reported reason only after NDR. Use mature final outcomes for labels; pre-dispatch cancellations are separate outcomes. Post-delivery item model will use completed return-policy observation windows. Do not treat missing history as adverse evidence.

Voice evidence: explicit intent, reason, requested date/window, source turn and review status (latter two planned). Address changes require separate secure verified operational data, not ML features. Never infer deception or creditworthiness from voice. Use null/unknown and clarification for ambiguous statements.

Next action: current shipment status, remaining attempts, provider support, policy, explicit confirmation. Separate request, API acknowledgement, actual delivery attempt and final outcome. Never promise unsupported timing or impede refund/return rights.

## Measurement
Randomize eligible shipments at customer/appropriate cluster level; preserve usual support in control. Track all assigned shipments, including unanswered calls. Analyze RTO per eligible shipped cohort, cancellations per placed order, delivered item returns per matured delivered cohort, contribution margin per assigned order, complaints, refund completion, costs, confidence intervals. Reason-specific counts must use consistent taxonomy and denominators; unknown stays visible. Uplift requires randomized treatment evidence. Synthetic holdout metrics are not production accuracy.

## Production blockers
Merchant data agreement, authorized telephony/consent and privacy review, carrier API capabilities, verified order binding, server-side confirmation ledger, tenant identity and access controls, durable idempotent outbox and webhooks, audit/retention, security assessment, calibration and controlled pilots. No live writes in this repository.
