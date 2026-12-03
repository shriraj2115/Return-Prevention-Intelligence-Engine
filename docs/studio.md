# Hackathon call studio

Run the training and API commands in the README, then visit
`http://127.0.0.1:8080/studio`. Enter the local bearer token. The browser
keeps it in page memory. The studio uses fixed fictional Hinglish transcripts,
scripted extraction responses, actual locally trained CatBoost inference,
and actual deterministic RPIE policy evaluation. The generated policy text
appears on the same simulated call turn. Use **Play agent reply** for optional
English browser speech playback.

| Stage | REST operation | What the audience sees |
| --- | --- | --- |
| Load case | `GET /v1/studio/cases` | One synthetic shipment and three possible customer replies |
| Score shipment | `POST /v1/risk/ndr` | Synthetic RTO probability before the call |
| Structure customer turn | `POST /v1/studio/extract` | Schema-validated intent, reason and requested window |
| Score with conversation context | `POST /v1/risk/post-call` | Actual model output using NDR features and structured evidence |
| Evaluate proposed action | `POST /v1/decide` | Agent wording and one of retry, human review or clarification |
| Confirm eligible retry | `POST /v1/mock/submit` | Idempotent in-process receipt and courier-contact status |

Replay with a different customer turn while keeping the shipment fixed. The
before-call risk stays the same, while structured evidence can change the
post-call model score and the eligible action. The risk scores provide
prioritization context. Policy checks the customer request against shipment
state and courier capabilities. A score never submits a courier instruction.
Expandable REST entries show payloads, responses and browser-observed request
durations. A short UI animation makes each step visible during presentation.

## Walkthrough

1. Select **Retry requested** and run the customer turn. Open the NDR REST entry
   to see the features the scorer received before the turn. Open the extraction
   entry to show the structured evidence used for the post-call score and the
   policy entry to show shipment state and courier capabilities.
2. Point to the customer transcript, both synthetic scores, and the agent
   reply. The mock receipt appears only after **Confirm retry**.
3. Replay **Attempt disputed** and **Intent unclear**. The first hands the case
   to human review. The second asks whether the customer wants another attempt.
   Neither presents a confirmation control.

The three scenarios are alternate turns on the same fictional shipment.
Scores describe simulated behavior. Merchant accuracy, return reductions and
savings require authorized outcomes and a controlled pilot.

## Future voice wiring

Keep the reply in the ongoing call. In a live integration VoicERA would
send the finalized speech-to-text turn to a server-side adapter. That
adapter would call extraction, read authoritative shipment state and run
the decision policy. It would return the safe reply to VoicERA for
text-to-speech in the same call. Compute NDR risk before the call and keep
optional analytics off the path to the spoken reply. Give slow or invalid
extraction a clarification or human-review path.

REST is enough for this studio because the browser initiates each request.
For a real call, use VoicERA's audio transport for speech and a separate
authenticated server-sent event feed for the observer UI if it needs to
follow server-driven updates. The studio uses simulated confirmation and
has no production call or courier integration.
