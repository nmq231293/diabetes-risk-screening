"use strict";

const form = document.getElementById("screening-form");
const submitBtn = document.getElementById("submit");
const statusBox = document.getElementById("status");
const errorsBox = document.getElementById("errors");
const resultBox = document.getElementById("result");
const modelLine = document.getElementById("model-line");

const pct = (p) => `${(p * 100).toFixed(1)}%`;
const pct0 = (p) => `${Math.round(p * 100)}%`;
let facts = null; // evaluation_facts from /model-info (test-set numbers), or null

// User-facing names for the two frozen cut-offs and the risk bands (keys come from the model bundle).
const CUTOFF_LABELS = {
  screening: "Screening level",
  high_specificity: "High-confidence level",
};
const BAND_LABELS = { low: "Low", moderate: "Moderate", high: "High", very_high: "Very high" };
const label = (map, key) => map[key] || key.replace(/_/g, " ");
const find = (list, key, value) => (list || []).find((x) => x[key] === value);

// "About N in 100"; never "about 0" for small values.
function inHundred(p) {
  if (p < 0.005) return "fewer than 1 in 100";
  if (p > 0.995) return "more than 99 in 100";
  return `about ${Math.round(p * 100)} in 100`;
}

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text; // textContent only: never inject server strings as HTML
  if (className) node.className = className;
  return node;
}

function showStatus(message) {
  statusBox.textContent = message;
  statusBox.hidden = !message;
}

function isShown(node) {
  return !node.closest("[hidden]");
}

// Show unit-specific inputs and disable number inputs marked "Don't know".
function updateConditional() {
  document.querySelectorAll("[data-show-when]").forEach((div) => {
    const [field, values] = div.dataset.showWhen.split(":");
    div.hidden = !values.split(",").includes(form.elements[field].value);
  });
  document.querySelectorAll("[data-unknown-for]").forEach((box) => {
    const input = form.elements[box.dataset.unknownFor];
    input.disabled = box.checked;
    if (box.checked) input.value = "";
  });
}

// Build the JSON body; empty or hidden questions are omitted (the API reports what is missing).
function collect() {
  const data = {};
  for (const input of form.elements) {
    if (!input.name || !isShown(input)) continue;
    if (input.type === "radio") {
      if (input.checked) data[input.name] = input.value;
    } else if (input.type === "number") {
      const unknown = form.querySelector(`[data-unknown-for="${input.name}"]`);
      if (unknown && unknown.checked) data[input.name] = "unknown";
      else if (input.value !== "") data[input.name] = Number(input.value);
    } else if (input.tagName === "SELECT" && input.value !== "") {
      data[input.name] = input.value;
    }
  }
  return data;
}

function clearErrors() {
  errorsBox.hidden = true;
  errorsBox.replaceChildren();
  document.querySelectorAll(".invalid").forEach((n) => n.classList.remove("invalid"));
}

function showErrors(detail) {
  const items = Array.isArray(detail) ? detail : [{ loc: [], msg: String(detail) }];
  const list = el("ul");
  for (const item of items) {
    const field = (item.loc || []).filter((p) => p !== "body").join(".");
    const msg = String(item.msg).replace(/^Value error,\s*/, ""); // Pydantic prefix, not meant for users
    list.append(el("li", field ? `${field}: ${msg}` : msg));
    const box = field && document.querySelector(`[data-field="${field.split(".")[0]}"]`);
    if (box) box.classList.add("invalid");
  }
  errorsBox.replaceChildren(el("p", "Please check these answers:"), list);
  errorsBox.hidden = false;
}

// Every number shown here comes from the API response.
function showResult(out) {
  const band = out.risk_band;
  const bandName = label(BAND_LABELS, band.name);
  const ops = (facts && facts.operating_points) || {};
  const thresholds = el("ul");
  for (const [name, t] of Object.entries(out.thresholds)) {
    const side = out.flagged[name] ? "at or above" : "below";
    const op = ops[name];
    const detail = op
      ? ` In the test set, this level caught ${pct0(op.sensitivity)} of people with diagnosed diabetes and flagged ${pct0(op.flagged_rate)} of everyone.`
      : "";
    thresholds.append(el("li", `${label(CUTOFF_LABELS, name)} (${pct(t)}): your estimate is ${side} it.${detail}`));
  }
  const parts = [
    el("h2", "Result"),
    el("p", pct(out.probability), "probability"),
    el("p", "Estimated probability of diagnosed diabetes."),
  ];
  if (facts) {
    // Frequency reading is only shown when test-set calibration facts are loaded.
    parts.push(el("p", `Among survey respondents with a similar estimate, ${inHundred(out.probability)} reported a diabetes diagnosis.`));
  }
  parts.push(
    el("p", `Risk band: ${bandName} (${pct(band.min_prob)} to ${pct(band.max_prob)})`, `band band-${band.name.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`),
  );
  const bandFact = facts && find(facts.risk_bands, "name", band.name);
  if (bandFact) {
    parts.push(el("p", `In the test set, ${pct(bandFact.observed_rate)} of people in this band had diagnosed diabetes.`, "hint"));
  }
  parts.push(thresholds);
  if (out.unknown_answers.length) {
    parts.push(el("p", `You answered "don't know" to ${out.unknown_answers.length} question(s); the estimate uses less information.`, "hint"));
  }
  const limit = limitationText();
  if (limit) parts.push(el("p", limit, "hint"));
  parts.push(el("p", out.disclaimer, "disclaimer"));
  resultBox.replaceChildren(...parts);
  resultBox.hidden = false;
  resultBox.scrollIntoView({ behavior: "smooth", block: "start" });
}

// One line of known limits, built from the saved test evaluation (no numbers typed here).
function limitationText() {
  const lim = facts && facts.limitations;
  if (!lim) return "";
  const bits = [];
  const groups = (lim.under_prediction || []).map((g) => g.group);
  if (groups.length) {
    bits.push(`the model predicted lower risk than was observed for some groups (${groups.join(", ")})`);
  }
  const low = lim.low_sensitivity;
  if (low) {
    bits.push(`it is less sensitive at ages ${low.group} (the screening level caught ${pct0(low.sensitivity)} of diagnosed people in that age group)`);
  }
  return bits.length ? `Known limits: ${bits.join("; and ")}.` : "";
}

// Visible questions without an answer (sub-questions included).
function unanswered(data) {
  return [...form.querySelectorAll("[data-field]")]
    .filter((node) => isShown(node) && !(node.dataset.field in data))
    .map((node) => node.dataset.field);
}

async function onSubmit(event) {
  event.preventDefault();
  clearErrors();
  resultBox.hidden = true;
  const data = collect();
  const missing = unanswered(data);
  if (missing.length) {
    showErrors(missing.map((f) => ({ loc: ["body", f], msg: "please answer (choose \"Don't know\" if unsure)" })));
    return;
  }
  submitBtn.disabled = true;
  try {
    const response = await fetch("predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    const body = await response.json().catch(() => ({}));
    if (response.ok) showResult(body);
    else if (response.status === 422) showErrors(body.detail);
    else showErrors(body.detail || `Request failed (${response.status})`);
  } catch (err) {
    showErrors("Cannot reach the API.");
  } finally {
    submitBtn.disabled = false;
  }
}

// Hide questions the loaded model does not use, and sections left empty.
function applyQuestions(fields) {
  document.querySelectorAll("[data-field]").forEach((node) => {
    node.hidden = !fields.has(node.dataset.field);
  });
  form.querySelectorAll("section").forEach((section) => {
    section.hidden = !section.querySelector(".q:not([hidden])");
  });
}

async function init() {
  updateConditional();
  submitBtn.disabled = true;
  try {
    const ready = await fetch("health/ready");
    if (!ready.ok) {
      const body = await ready.json().catch(() => ({}));
      showStatus(`The model is not loaded, so no estimate can be made yet. ${body.reason || ""}`);
      return;
    }
    const info = await (await fetch("model-info")).json();
    applyQuestions(new Set(info.questions.map((q) => q.field)));
    modelLine.textContent = `Model: ${info.model_name}, version ${info.version}`;
    facts = info.evaluation_facts || null;
    submitBtn.disabled = false;
  } catch (err) {
    showStatus("Cannot reach the API.");
  }
}

form.addEventListener("change", updateConditional);
form.addEventListener("input", () => { resultBox.hidden = true; }); // never show a stale estimate
form.addEventListener("submit", onSubmit);
form.addEventListener("reset", () => {
  setTimeout(updateConditional, 0);
  clearErrors();
  resultBox.hidden = true;
});
init();
