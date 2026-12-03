const el = (id) => document.getElementById(id);
const labels = {
  request_reattempt: "Confirm retry",
  human_review: "Human review",
  clarify: "Clarify intent",
  human_merchant_resolution: "Merchant review",
};
const speechAvailable = "speechSynthesis" in window;
let token;
let catalog;
let pending;
let reply;
let requestCount = 0;

function status(message, error = false) {
  el("status").textContent = message;
  el("status").classList.toggle("error", error);
}

function trace(method, path, code, elapsed, payload, response) {
  if (requestCount === 0) el("trace").replaceChildren();
  el("request-count").textContent = `${++requestCount} requests`;
  const entry = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = `${method} ${path} · ${code} · ${elapsed} ms`;
  const body = document.createElement("pre");
  body.textContent = JSON.stringify({ request: payload, response }, null, 2);
  entry.append(summary, body);
  el("trace").prepend(entry);
}

async function request(path, payload, credential = token) {
  const method = payload === undefined ? "GET" : "POST";
  const start = performance.now();
  const response = await fetch(path, {
    method,
    headers: { Authorization: `Bearer ${credential}`, "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(10000),
  });
  const body = await response.json();
  trace(method, path, response.status, Math.round(performance.now() - start), payload, body);
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`);
  }
  return body;
}

function bubble(speaker, text, agent = false) {
  const message = document.createElement("p");
  const name = document.createElement("strong");
  name.textContent = speaker;
  message.className = agent ? "bubble agent" : "bubble";
  message.append(name, document.createTextNode(text));
  el("transcript").append(message);
}

async function stage(id, operation, describe) {
  const row = el(`stage-${id}`);
  row.classList.add("active");
  row.querySelector("output").textContent = "Processing";
  try {
    // A short visual dwell lets the audience follow fast local responses.
    const [value] = await Promise.all([
      operation(),
      new Promise((resolve) => setTimeout(resolve, 280)),
    ]);
    row.classList.add("done");
    row.querySelector("output").textContent = describe(value);
    return value;
  } catch (error) {
    row.querySelector("output").textContent = "Failed";
    throw error;
  } finally {
    row.classList.remove("active");
  }
}

function busy(active) {
  el("run").disabled = active || !catalog;
  el("scenario").disabled = active || !catalog;
  el("confirm").disabled = active;
  el("token").disabled = active;
  el("connection").querySelector("button").disabled = active;
}

function reset() {
  if (speechAvailable) speechSynthesis.cancel();
  pending = undefined;
  reply = undefined;
  requestCount = 0;
  el("request-count").textContent = "0 requests";
  el("trace").replaceChildren();
  el("transcript").replaceChildren();
  el("receipt").textContent = "";
  el("confirm").hidden = true;
  el("speak").disabled = true;
  el("action-label").textContent = "Waiting";
  el("action-copy").textContent = "Waiting for the action policy.";
  el("pipeline-state").textContent = "Waiting";
  for (const row of document.querySelectorAll(".stage")) {
    row.classList.remove("active", "done");
    row.querySelector("output").textContent = "—";
  }
}

el("connection").addEventListener("submit", async (event) => {
  event.preventDefault();
  reset();
  catalog = undefined;
  token = undefined;
  el("shipment").textContent = "No shipment";
  el("scenario").replaceChildren();
  busy(true);
  try {
    const candidate = el("token").value;
    catalog = await request("/v1/studio/cases", undefined, candidate);
    token = candidate;
    el("token").value = "";
    el("shipment").textContent = catalog.context.shipment_id;
    for (const scenario of catalog.cases) {
      el("scenario").append(new Option(scenario.label, scenario.id));
    }
    status("Connected · Select a scenario and run a customer turn.");
  } catch (error) {
    status(error.message, true);
  } finally {
    busy(false);
  }
});

const probability = (value) => `${(value.rto_probability_synthetic * 100).toFixed(1)}% synthetic`;

el("run").addEventListener("click", async () => {
  const scenario = catalog.cases.find(({ id }) => id === el("scenario").value);
  const { features, context } = catalog;
  reset();
  busy(true);
  el("pipeline-state").textContent = "Processing";
  status("Simulated call in progress.");
  try {
    await stage("ndr", () => request("/v1/risk/ndr", features), probability);
    bubble("Customer · Hinglish", scenario.transcript);
    const evidence = await stage("extract", () => request("/v1/studio/extract", {
      case_id: scenario.id, text: scenario.transcript,
    }), () => "JSON ready");
    await stage("post", () => request("/v1/risk/post-call", { ...features, evidence }), probability);
    const input = { context, evidence };
    const decision = await stage("policy", () => request("/v1/decide", input),
      (value) => labels[value.action]);
    reply = decision.customer_message;
    bubble("Agent · Policy reply", reply, true);
    el("action-copy").textContent = reply;
    el("action-label").textContent = labels[decision.action];
    el("pipeline-state").textContent = "Turn complete";
    el("speak").disabled = !speechAvailable;
    if (decision.action === "request_reattempt") {
      pending = { ...input, customer_confirmed: true, idempotency_key: crypto.randomUUID() };
      el("confirm").hidden = false;
    }
    status(pending ? "Call awaiting simulated customer confirmation." : "Simulated turn complete.");
  } catch (error) {
    el("pipeline-state").textContent = "Interrupted";
    status(error.message, true);
  } finally {
    busy(false);
  }
});

el("speak").addEventListener("click", () => {
  if (!reply || !speechAvailable) return;
  speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(reply);
  utterance.lang = "en-IN";
  utterance.onerror = () => status("Browser speech unavailable. The reply is shown in the transcript.", true);
  speechSynthesis.speak(utterance);
});

el("confirm").addEventListener("click", async () => {
  if (!pending) return;
  busy(true);
  try {
    const receipt = await request("/v1/mock/submit", pending);
    pending = undefined;
    bubble("Customer · Simulated confirmation", "Yes, please request another delivery attempt.");
    reply = "The retry request was accepted in the simulator. A delivery date or time has not been guaranteed.";
    bubble("Agent · Mock receipt", reply, true);
    el("action-copy").textContent = reply;
    el("receipt").textContent = `${receipt.shipment_id} · Mock accepted · Courier contacted: ${receipt.courier_contacted ? "yes" : "no"}`;
    el("action-label").textContent = "Mock accepted";
    el("confirm").hidden = true;
    status("Simulated call complete.");
  } catch (error) {
    status(error.message, true);
  } finally {
    busy(false);
  }
});
