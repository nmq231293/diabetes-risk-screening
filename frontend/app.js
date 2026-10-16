"use strict";

const form = document.getElementById("screening-form");
const submitBtn = document.getElementById("submit");
const statusBox = document.getElementById("status");
const errorsBox = document.getElementById("errors");
const resultBox = document.getElementById("result");
const modelLine = document.getElementById("model-line");

const pct = (p) => `${(p * 100).toFixed(1)}%`;
let calibrated = false; // set from /model-info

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
    list.append(el("li", field ? `${field}: ${item.msg}` : item.msg));
    const box = field && document.querySelector(`[data-field="${field.split(".")[0]}"]`);
    if (box) box.classList.add("invalid");
  }
  errorsBox.replaceChildren(el("p", "Please check these answers:"), list);
  errorsBox.hidden = false;
}

// Every number shown here comes from the API response.
function showResult(out) {
  const band = out.risk_band;
  const thresholds = el("ul");
  for (const [name, t] of Object.entries(out.thresholds)) {
    const side = out.flagged[name] ? "at or above" : "below";
    thresholds.append(el("li", `${name.replace(/_/g, " ")} threshold (${pct(t)}): estimate is ${side} it`));
  }
  const parts = [
    el("h2", "Result"),
    el("p", pct(out.probability), "probability"),
    el("p", "Estimated probability of diagnosed diabetes."),
  ];
  if (calibrated) {
    // Frequency reading is only valid for a calibrated model.
    parts.push(el("p", `About ${Math.round(out.probability * 100)} in 100 survey respondents with a similar estimate reported a diabetes diagnosis.`));
  }
  parts.push(
    el("p", `Risk band: ${band.name} (${pct(band.min_prob)} to ${pct(band.max_prob)})`, `band band-${band.name.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`),
    thresholds,
  );
  if (out.unknown_answers.length) {
    parts.push(el("p", `You answered "don't know" to ${out.unknown_answers.length} question(s); the estimate uses less information.`, "hint"));
  }
  parts.push(el("p", out.disclaimer, "disclaimer"));
  resultBox.replaceChildren(...parts);
  resultBox.hidden = false;
  resultBox.scrollIntoView({ behavior: "smooth", block: "start" });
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
    calibrated = Boolean(info.calibration) && !/^none/i.test(info.calibration);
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
