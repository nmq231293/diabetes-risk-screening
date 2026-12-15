"use strict";

// Where predictions come from. A static build can define window.diabetesBackend with the same three members.
const backend = window.diabetesBackend || {
  privacy: "Your answers are sent to this server only to compute the estimate and are not stored.",
  async load() {
    const ready = await fetch("health/ready");
    if (!ready.ok) {
      const body = await ready.json().catch(() => ({}));
      throw new Error(`The model is not loaded, so no estimate can be made yet. ${body.reason || ""}`);
    }
    return (await fetch("model-info")).json();
  },
  async predict(data) {
    const response = await fetch("predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    const body = await response.json().catch(() => ({}));
    return response.ok ? { result: body } : { detail: body.detail || `Request failed (${response.status})` };
  },
};

const $ = (id) => document.getElementById(id);
const form = $("screening-form");
const steps = [...form.querySelectorAll(".step")];
const resultBox = $("result");
let info = null; // /model-info
let facts = null; // evaluation_facts from /model-info (test-set numbers), or null
let current = 0;
let example = ""; // name of the invented person on screen, "" for the visitor's own answers

// User-facing names for the two frozen cut-offs and the risk bands (keys come from the model bundle).
const CUTOFF_LABELS = { screening: "Screening level", high_specificity: "High-confidence level" };
const BAND_LABELS = { low: "Low", moderate: "Moderate", high: "High", very_high: "Very high" };
const label = (map, key) => map[key] || key.replace(/_/g, " ");
const people = (n) => n.toLocaleString("en-US");

// "about N in 100"; never "about 0" for small values.
function inHundred(p) {
  if (p < 0.005) return "fewer than 1 in 100";
  if (p > 0.995) return "more than 99 in 100";
  return `about ${Math.round(p * 100)} in 100`;
}

// ---------- invented people ----------

const ALL_NO = Object.fromEntries([
  "heart_attack", "coronary_heart_disease", "stroke", "asthma", "copd", "depression", "kidney_disease", "arthritis",
  "difficulty_concentrating", "difficulty_walking", "difficulty_dressing", "difficulty_errands",
].map((f) => [f, "no"]));
const BASE = {
  ...ALL_NO, exercise_past_month: "yes", physical_unwell_days: 0, mental_unwell_days: 0, teeth_removed: "none",
  marital_status: "married", education: "college_graduate", home_ownership: "own", employment: "employed",
  smoking_status: "never", smokeless_tobacco: "not_at_all", e_cigarettes: "never", alcohol_frequency: "none",
};
const EXAMPLES = [
  ["Woman, 25, in excellent health", {
    ...BASE, age: 25, sex: "female", weight_unit: "kg", weight: 58, height_unit: "cm", height_cm: 165,
    general_health: "excellent", income: "75k_100k", alcohol_frequency: "per_month", alcohol_days: 3,
    drinks_per_occasion: 2, binge_occasions: 0,
  }],
  ["Man, 52, with obesity, in fair health", {
    ...BASE, age: 52, sex: "male", weight_unit: "kg", weight: 102, height_unit: "cm", height_cm: 175,
    general_health: "fair", physical_unwell_days: 5, exercise_past_month: "no", arthritis: "yes",
    smoking_status: "former", income: "35k_50k",
  }],
  ["Man, 72, heart and kidney disease", {
    ...BASE, age: 72, sex: "male", weight_unit: "lb", weight: 230, height_unit: "ft_in", height_ft: 5, height_in: 8,
    general_health: "poor", physical_unwell_days: 15, exercise_past_month: "no", kidney_disease: "yes",
    heart_attack: "yes", coronary_heart_disease: "yes", difficulty_walking: "yes", employment: "retired",
    income: "15k_20k", smoking_status: "former", teeth_removed: "6_or_more",
  }],
];

function fillForm(data) {
  form.reset();
  for (const [name, value] of Object.entries(data)) form.elements[name].value = value; // RadioNodeList or input
  refresh();
}

// ---------- reading the form ----------

const isShown = (node) => !node.closest("[hidden]"); // other steps are hidden by a class, so they still count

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

// A question is answered when its own inputs, including unit-specific ones, are filled.
function isAnswered(node, data) {
  const own = [...node.querySelectorAll("input[name], select")].filter((i) => isShown(i) && i.closest("[data-field]") === node);
  return own.every((i) => i.name in data);
}
const questions = (root = form) => [...root.querySelectorAll("[data-field]")].filter(isShown);

// BMI as the model computes it: weight rounded up, height rounded down (survey recording rules).
function bmiOf(d) {
  const up = (v) => Math.ceil(Number(v.toFixed(6)));
  const down = (v) => Math.floor(Number(v.toFixed(6)));
  if (!d.weight) return null;
  const kg = d.weight_unit === "lb" ? up(d.weight) * 0.45359237 : up(d.weight);
  let cm = 0;
  if (d.height_unit === "cm" && d.height_cm) cm = down(d.height_cm);
  else if (d.height_unit === "ft_in" && d.height_ft && "height_in" in d) cm = d.height_ft * 30.48 + down(d.height_in) * 2.54;
  return cm ? kg / (cm / 100) ** 2 : null;
}

// ---------- steps and progress ----------

const usedSteps = () => steps.filter((s) => !s.hidden);

function refresh() {
  updateConditional();
  const data = collect();
  const all = questions();
  const done = all.filter((q) => isAnswered(q, data)).length;
  $("answered").textContent = done;
  $("total").textContent = all.length;
  $("meter").style.width = `${all.length ? (done / all.length) * 100 : 0}%`;
  const used = usedSteps();
  $("submit").hidden = current !== used.length - 1 && done < all.length; // once complete, estimate from any step
  [...$("step-list").children].forEach((item, i) => {
    const qs = questions(used[i]);
    const complete = qs.length > 0 && qs.every((q) => isAnswered(q, data));
    item.firstChild.classList.toggle("done", complete);
    item.firstChild.lastChild.textContent = complete ? " (complete)" : "";
  });
  const bmi = bmiOf(data);
  $("bmi").hidden = bmi === null;
  if (bmi !== null) {
    const value = el("strong", bmi.toFixed(1));
    $("bmi").replaceChildren("Body mass index: ", value, " kg/m², worked out from your height and weight the way the model does it.");
  }
}

function showStep(i, focus = true) {
  const used = usedSteps();
  current = Math.max(0, Math.min(i, used.length - 1));
  steps.forEach((s) => s.classList.toggle("on", s === used[current]));
  [...$("step-list").children].forEach((item, k) => {
    if (k === current) item.firstChild.setAttribute("aria-current", "step");
    else item.firstChild.removeAttribute("aria-current");
  });
  $("back").hidden = current === 0;
  $("next").hidden = current === used.length - 1;
  refresh();
  const tab = $("step-list").children[current];
  if (tab) tab.parentElement.scrollLeft = tab.offsetLeft; // keep the open step visible on phones
  if (focus) {
    used[current].querySelector("h2").focus({ preventScroll: true });
    form.scrollIntoView({ block: "start" });
  }
}

function buildStepList() {
  $("step-list").replaceChildren(...usedSteps().map((s, i) => {
    const item = el("li");
    const button = el("button");
    button.type = "button";
    button.append(el("span", undefined, "dot"), el("span", s.querySelector("h2").textContent), el("span", "", "sr"));
    button.addEventListener("click", () => showStep(i));
    item.append(button);
    return item;
  }));
}

// ---------- errors ----------

function clearErrors() {
  $("errors").hidden = true;
  $("errors").replaceChildren();
  form.querySelectorAll(".q-error").forEach((n) => n.remove());
  form.querySelectorAll(".invalid").forEach((n) => n.classList.remove("invalid"));
}

// Show each message beside its question and open the first step that has one.
function showErrors(detail) {
  clearErrors();
  const items = Array.isArray(detail) ? detail : [{ loc: [], msg: String(detail) }];
  const general = [];
  let first = null;
  for (const item of items) {
    const field = (item.loc || []).find((p) => p !== "body" && form.elements[p]);
    const msg = String(item.msg).replace(/^Value error,\s*/, ""); // Pydantic prefix, not meant for users
    const input = field && form.elements[field];
    const box = input && (input.length && !input.tagName ? input[0] : input).closest("[data-field]");
    if (!box) { general.push(msg); continue; }
    box.classList.add("invalid");
    box.append(el("p", msg, "q-error"));
    first = first || box;
  }
  if (general.length) {
    const list = el("ul");
    general.forEach((m) => list.append(el("li", m)));
    $("errors").replaceChildren(el("p", "Please check your answers:"), list);
  } else {
    $("errors").replaceChildren(el("p", items.length === 1 ? "One question still needs attention." : `${items.length} questions still need attention.`));
  }
  $("errors").hidden = false;
  if (first) {
    showStep(usedSteps().indexOf(first.closest(".step")), false);
    const target = first.querySelector("input:not(:disabled), select");
    first.scrollIntoView({ block: "center" });
    if (target) target.focus({ preventScroll: true });
  }
}

// Questions without an answer, and numbers outside the range of their input.
function missingIn(root) {
  const data = collect();
  const issues = questions(root).filter((q) => !isAnswered(q, data))
    .map((q) => ({ loc: ["body", q.dataset.field], msg: "Please answer this question (choose \"Don't know\" if unsure)." }));
  for (const i of root.querySelectorAll("input[type=number]")) {
    if (isShown(i) && i.value !== "" && !i.validity.valid) {
      issues.push({ loc: ["body", i.name], msg: `Enter ${i.step === "1" ? "a whole number" : "a number"} from ${i.min} to ${i.max}.` });
    }
  }
  return issues;
}

// ---------- result ----------

// The group of test people whose estimates were closest to p.
function similarGroup(p) {
  const bins = (facts && facts.reliability) || [];
  if (!bins.length) return null;
  const inside = bins.find((b) => p >= b.lo && p < b.hi);
  const bin = inside || (p < bins[0].lo ? bins[0] : bins[bins.length - 1]);
  return { ...bin, outside: p < bins[0].lo || p > bins[bins.length - 1].hi };
}

function levelCard(name, threshold, reached) {
  const op = facts && facts.operating_points[name];
  const card = el("div");
  const title = el("h3", label(CUTOFF_LABELS, name));
  title.append(el("span", `${pct(threshold)} or more`));
  card.append(title, el("p", reached ? "✓ This estimate reaches the level." : "– This estimate is below the level.", "verdict"));
  if (op) {
    card.append(el("p", `In the test set it caught ${pct0(op.sensitivity)} of people with diagnosed diabetes and flagged ${pct0(op.flagged_rate)} of everyone. ${pct0(op.ppv)} of those flagged had a diagnosis.`));
  }
  return card;
}

// Every number shown here comes from the model response or the saved test evaluation.
function showResult(out) {
  const p = out.probability;
  const wrap = el("div", undefined, "wrap");
  const split = el("div", undefined, "split");
  const left = el("div");
  const title = el("h2", example ? `Invented example: ${example}` : "Your estimate");
  title.id = "result-title";
  title.tabIndex = -1;
  left.append(title, el("p", p < 0.001 ? "<0.1%" : pct(p), "figure"),
    el("p", `is the estimated probability of having been diagnosed with diabetes, for someone with these answers. Risk band: ${label(BAND_LABELS, out.risk_band.name).toLowerCase()}.`, "meaning"));
  if (out.unknown_answers.length) {
    left.append(el("p", `You answered "don't know" to ${out.unknown_answers.length} question(s), so the estimate uses less information.`, "note"));
  }
  const edit = el("button", example ? "Change these answers" : "Change my answers", "button ghost");
  edit.type = "button";
  edit.addEventListener("click", () => showStep(0));
  const actions = el("div", undefined, "actions");
  actions.append(edit);
  left.append(actions);
  split.append(left);

  const group = similarGroup(p);
  if (group) {
    const figure = el("figure", undefined, "crowd");
    const field = el("div");
    const caption = el("figcaption");
    const rate = inHundred(group.observed);
    caption.append(`${people(group.n)} people in the test set had ${group.outside ? "the closest" : "similar"} estimates (${pct(group.lo)} to ${pct(group.hi)}). `,
      el("strong", `${rate[0].toUpperCase()}${rate.slice(1)}`), " of them reported a diabetes diagnosis.");
    if (Math.abs(group.mean_pred - p) > 0.05) {
      caption.append(` Their average estimate was ${pct0(group.mean_pred)}, so this group only partly describes an estimate of ${pct0(p)}.`);
    }
    figure.append(field, caption);
    split.append(figure);
    peopleField(field)(Math.round(group.observed * 100), `${rate} people highlighted`);
  }

  const levels = el("div", undefined, "levels");
  for (const [name, t] of Object.entries(out.thresholds)) levels.append(levelCard(name, t, out.flagged[name]));
  wrap.append(split, riskScale(p, info.risk_bands, (n) => label(BAND_LABELS, n)),
    el("p", "The four bands are drawn at equal width so the low end stays readable.", "note"), levels);
  const limit = limitationText();
  if (limit) wrap.append(el("p", limit, "note"));
  wrap.append(el("p", out.disclaimer, "disclaimer"));
  resultBox.replaceChildren(wrap);
  resultBox.hidden = false;
  title.focus({ preventScroll: true });
  resultBox.scrollIntoView({ block: "start" });
}

// One line of known limits, built from the saved test evaluation (no numbers typed here).
function limitationText() {
  const lim = facts && facts.limitations;
  if (!lim) return "";
  const bits = [];
  const groups = (lim.under_prediction || []).map((g) => g.group);
  if (groups.length) bits.push(`the model predicted lower risk than was observed for some groups (${groups.join(", ")})`);
  const low = lim.low_sensitivity;
  if (low) bits.push(`it is less sensitive at ages ${low.group} (the screening level caught ${pct0(low.sensitivity)} of diagnosed people in that age group)`);
  return bits.length ? `Known limits: ${bits.join("; and ")}.` : "";
}

async function estimate() {
  clearErrors();
  resultBox.hidden = true;
  const missing = missingIn(form);
  if (missing.length) { showErrors(missing); return; }
  $("submit").disabled = true;
  try {
    const { result, detail } = await backend.predict(collect());
    if (result) showResult(result);
    else showErrors(detail);
  } catch (err) {
    showErrors("The estimate could not be computed. Please try again.");
  } finally {
    $("submit").disabled = false;
  }
}

async function runExample(i) {
  fillForm(EXAMPLES[i][1]);
  example = EXAMPLES[i][0];
  showStep(0, false);
  await estimate();
}

// ---------- start ----------

// Hide questions the loaded model does not use, and steps left empty.
function applyQuestions(fields) {
  form.querySelectorAll("[data-field]").forEach((node) => { node.hidden = !fields.has(node.dataset.field); });
  steps.forEach((step) => { step.hidden = !step.querySelector("[data-field]:not([hidden])"); });
}

function showEvidence() {
  const lim = facts.limitations;
  $("evidence-lead").textContent = `The finished model was checked once on ${people(facts.test_set.n_rows)} survey respondents it had never seen. On average its estimates were close to what people reported, but not for everyone.`;
  calibrationChart($("calibration"), facts.reliability);
  $("calibration-table").replaceChildren(calibrationTable(facts.reliability));
  $("by-age").replaceChildren(shareBars(lim.sensitivity_by_age.map((g) => ({ name: g.group, value: g.sensitivity }))));
  $("by-group").replaceChildren(gapRows(lim.under_prediction));
  $("evidence").hidden = false;
}

async function init() {
  const highlight = peopleField($("hero-people"));
  highlight(0, "100 people");
  $("privacy").textContent = backend.privacy;
  buildStepList();
  showStep(0, false);
  try {
    info = await backend.load();
  } catch (err) {
    $("status").textContent = err instanceof TypeError ? "Cannot reach the API." : err.message;
    $("status").hidden = false;
    return;
  }
  applyQuestions(new Set(info.questions.map((q) => q.field)));
  buildStepList();
  showStep(0, false);
  $("model-line").textContent = `Model: ${info.model_name}, version ${info.version}`;
  facts = info.evaluation_facts || null;
  if (facts) {
    const rate = inHundred(facts.test_set.prevalence);
    highlight(Math.round(facts.test_set.prevalence * 100), `${rate} people highlighted`);
    const n = el("strong", `${rate[0].toUpperCase()}${rate.slice(1)}`);
    $("hero-caption").replaceChildren(n, " survey respondents used to test this model reported a diabetes diagnosis.");
    if (facts.reliability) showEvidence();
  }
  $("submit").disabled = false;
  $("see-example").disabled = false;
  $("examples").replaceChildren(...EXAMPLES.map(([name], i) => {
    const button = el("button", name);
    button.type = "button";
    button.addEventListener("click", () => runExample(i));
    return button;
  }));
}

form.addEventListener("input", () => { example = ""; resultBox.hidden = true; refresh(); }); // never show a stale estimate
form.addEventListener("change", refresh);
form.addEventListener("submit", (event) => {
  event.preventDefault();
  // Enter in a field on an earlier step moves on instead of submitting the whole form
  if ($("submit").hidden) $("next").click();
  else if (info) estimate();
});
form.addEventListener("reset", () => {
  clearErrors();
  example = "";
  resultBox.hidden = true;
  setTimeout(refresh, 0);
});
form.querySelector("[type=reset]").addEventListener("click", () => setTimeout(() => showStep(0), 0));
form.querySelectorAll(".rest-no").forEach((button) => button.addEventListener("click", () => {
  for (const q of questions(button.closest(".step"))) {
    const radios = form.elements[q.dataset.field];
    if (!radios.value) radios.value = "no";
  }
  resultBox.hidden = true;
  clearErrors();
  refresh();
}));
$("next").addEventListener("click", () => {
  const missing = missingIn(usedSteps()[current]);
  if (missing.length) showErrors(missing);
  else { clearErrors(); showStep(current + 1); }
});
$("back").addEventListener("click", () => { clearErrors(); showStep(current - 1); });
$("see-example").addEventListener("click", () => runExample(1));
init();
