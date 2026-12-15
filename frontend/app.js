"use strict";

// Where predictions come from. A static build can define window.diabetesBackend with the same three members.
const backend = window.diabetesBackend || {
  privacy: "Your answers are sent to this server only to compute the estimate and are not stored.",
  async load() {
    const ready = await fetch("health/ready");
    if (!ready.ok) {
      const body = await ready.json().catch(() => ({}));
      throw Object.assign(new Error("The model is not loaded, so no estimate can be made yet."), { reason: body.reason });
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
let sample = null; // the invented person on screen, null for the visitor's own answers
let shown = null; // the response on screen
let issues = null; // the problems on screen
let loadError = null;

// User-facing names for the two frozen cut-offs and the risk bands (keys come from the model bundle).
const CUTOFF_LABELS = { screening: "Screening level", high_specificity: "High-confidence level" };
const BAND_LABELS = { low: "Low", moderate: "Moderate", high: "High", very_high: "Very high" };
const label = (map, key) => (map[key] ? t(map[key]) : key.replace(/_/g, " "));

// "about N in 100"; never "about 0" for small values.
function inHundred(p) {
  if (p < 0.005) return t("fewer than 1 in 100");
  if (p > 0.995) return t("more than 99 in 100");
  return t("about {n} in 100", { n: Math.round(p * 100) });
}
const strongRate = (rate) => el("strong", lang === "zh" ? rate : `${rate[0].toUpperCase()}${rate.slice(1)}`);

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
  $("count").replaceChildren(...parts("{done} of {total} answered", { done: el("strong", done), total: all.length }));
  $("meter").style.width = `${all.length ? (done / all.length) * 100 : 0}%`;
  const used = usedSteps();
  $("submit").hidden = current !== used.length - 1 && done < all.length; // once complete, estimate from any step
  [...$("step-list").children].forEach((item, i) => {
    const qs = questions(used[i]);
    const complete = qs.length > 0 && qs.every((q) => isAnswered(q, data));
    item.firstChild.classList.toggle("done", complete);
    item.firstChild.lastChild.textContent = complete ? t(" (complete)") : "";
  });
  const bmi = bmiOf(data);
  $("bmi").hidden = bmi === null;
  if (bmi !== null) {
    $("bmi").replaceChildren(...parts("Body mass index: {bmi} kg/m², worked out from your height and weight the way the model does it.", { bmi: el("strong", decimals(bmi, 1)) }));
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
  issues = null;
  $("errors").hidden = true;
  $("errors").replaceChildren();
  form.querySelectorAll(".q-error").forEach((n) => n.remove());
  form.querySelectorAll(".invalid").forEach((n) => n.classList.remove("invalid"));
}

// Messages from the model arrive in English; other languages say which answer to check instead.
const FIELD_HELP = {
  weight: "Please check the weight and its unit.",
  height_cm: "Please check the height and its unit.",
  height_ft: "Please check the height and its unit.",
  height_in: "Please check the height and its unit.",
  alcohol_days: "Enter 1 to 7 days per week, or 1 to 30 days per month.",
};
function explain(item, field) {
  const msg = String(item.msg).replace(/^Value error,\s*/, ""); // Pydantic prefix, not meant for users
  if (msg in TEXT) return t(msg, item.values);
  if (lang === "en") return msg;
  if (msg.includes("BMI")) return t("Weight and height together give an unlikely body mass index. Please check both.");
  return t(FIELD_HELP[field] || (field ? "Please check this answer." : "The estimate could not be computed. Please try again."));
}

// Show each message beside its question and open the first step that has one.
function showErrors(detail, move = true) {
  clearErrors();
  issues = detail;
  const items = Array.isArray(detail) ? detail : [{ loc: [], msg: String(detail) }];
  const general = [];
  let first = null;
  for (const item of items) {
    const field = (item.loc || []).find((p) => p !== "body" && form.elements[p]);
    const msg = explain(item, field);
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
    $("errors").replaceChildren(el("p", t("Please check your answers:")), list);
  } else {
    $("errors").replaceChildren(el("p", items.length === 1 ? t("One question still needs attention.") : t("{n} questions still need attention.", { n: items.length })));
  }
  $("errors").hidden = false;
  if (first && move) {
    showStep(usedSteps().indexOf(first.closest(".step")), false);
    const target = first.querySelector("input:not(:disabled), select");
    first.scrollIntoView({ block: "center" });
    if (target) target.focus({ preventScroll: true });
  }
}

// Questions without an answer, and numbers outside the range of their input.
function missingIn(root) {
  const data = collect();
  const canSkip = (q) => q.querySelector("[value=unknown], [data-unknown-for]");
  const found = questions(root).filter((q) => !isAnswered(q, data)).map((q) => ({
    loc: ["body", q.dataset.field],
    msg: canSkip(q) ? "Please answer this question (choose \"Don't know\" if unsure)." : "Please answer this question.",
  }));
  for (const i of root.querySelectorAll("input[type=number]")) {
    if (isShown(i) && i.value !== "" && !i.validity.valid) {
      found.push({
        loc: ["body", i.name],
        msg: i.step === "1" ? "Enter a whole number from {min} to {max}." : "Enter a number from {min} to {max}.",
        values: { min: i.min, max: i.max },
      });
    }
  }
  return found;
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
  title.append(el("span", t("{p} or more", { p: pct(threshold) })));
  card.append(title, el("p", reached ? `✓ ${t("This estimate reaches the level.")}` : `– ${t("This estimate is below the level.")}`, "verdict"));
  if (op) {
    card.append(el("p", t("In the test set it caught {caught} of people with diagnosed diabetes and flagged {flagged} of everyone. {right} of those flagged had a diagnosis.",
      { caught: pct0(op.sensitivity), flagged: pct0(op.flagged_rate), right: pct0(op.ppv) })));
  }
  return card;
}

// Every number shown here comes from the model response or the saved test evaluation.
function showResult(out, move = true) {
  shown = out;
  const p = out.probability;
  const wrap = el("div", undefined, "wrap");
  const split = el("div", undefined, "split");
  const left = el("div");
  const title = el("h2", sample ? t("Invented person: {name}", { name: t(sample.name) }) : t("Your estimate"));
  title.id = "result-title";
  title.tabIndex = -1;
  left.append(title, el("p", p < 0.001 ? `<${pct(0.001)}` : pct(p), "figure"),
    el("p", t("is the estimated probability of having been diagnosed with diabetes, for someone with these answers. Risk band: {band}.",
      { band: label(BAND_LABELS, out.risk_band.name).toLowerCase() }), "meaning"));
  if (sample) left.append(el("p", t(sample.story), "note"));
  if (out.unknown_answers.length) {
    left.append(el("p", t("You answered \"don't know\" to {n} question(s), so the estimate uses less information.", { n: out.unknown_answers.length }), "note"));
  }
  const edit = el("button", sample ? t("Change these answers") : t("Change my answers"), "button ghost");
  edit.type = "button";
  edit.addEventListener("click", () => showStep(0));
  const actions = el("div", undefined, "actions");
  actions.append(edit);
  if (sample) {
    const other = el("a", t("Try another person"), "button ghost");
    other.href = "#samples";
    actions.append(other);
  }
  left.append(actions);
  split.append(left);

  const group = similarGroup(p);
  if (group) {
    const figure = el("figure", undefined, "crowd");
    const field = el("div");
    const caption = el("figcaption");
    const rate = inHundred(group.observed);
    const about = { n: people(group.n), lo: pct(group.lo), hi: pct(group.hi) };
    caption.append(group.outside ? t("{n} people in the test set had the closest estimates ({lo} to {hi}).", about)
      : t("{n} people in the test set had similar estimates ({lo} to {hi}).", about), " ",
    ...parts("{rate} of them reported a diabetes diagnosis.", { rate: strongRate(rate) }));
    if (Math.abs(group.mean_pred - p) > 0.05) {
      caption.append(" ", t("Their average estimate was {mean}, so this group only partly describes an estimate of {p}.", { mean: pct0(group.mean_pred), p: pct0(p) }));
    }
    figure.append(field, caption);
    split.append(figure);
    peopleField(field)(Math.round(group.observed * 100), t("{rate} people highlighted", { rate }));
  }

  const levels = el("div", undefined, "levels");
  for (const [name, t] of Object.entries(out.thresholds)) levels.append(levelCard(name, t, out.flagged[name]));
  wrap.append(split, riskScale(p, info.risk_bands, (n) => label(BAND_LABELS, n)),
    el("p", t("The four bands are drawn at equal width so the low end stays readable."), "note"), levels);
  const limit = limitationText();
  if (limit) wrap.append(el("p", limit, "note"));
  wrap.append(el("p", t(out.disclaimer), "disclaimer"));
  resultBox.replaceChildren(wrap);
  resultBox.hidden = false;
  if (!move) return;
  title.focus({ preventScroll: true });
  resultBox.scrollIntoView({ block: "start" });
}

// One line of known limits, built from the saved test evaluation (no numbers typed here).
function limitationText() {
  const lim = facts && facts.limitations;
  if (!lim) return "";
  const bits = [];
  const groups = (lim.under_prediction || []).map((g) => t(g.group));
  if (groups.length) bits.push(t("Known limits: on average the estimates were too low for some groups ({groups}).", { groups: groups.join(LANGUAGES[lang].list) }));
  const low = lim.low_sensitivity;
  if (low) bits.push(t("The screening level is less sensitive at ages {ages}: it caught {caught} of diagnosed people in that age group.", { ages: low.group, caught: pct0(low.sensitivity) }));
  return bits.join(" ");
}

function hideResult() {
  shown = null;
  resultBox.hidden = true;
}

async function estimate() {
  clearErrors();
  hideResult();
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

async function runSample(person) {
  fillForm(person.answers);
  sample = person;
  drawSamples();
  showStep(0, false);
  await estimate();
}

function drawSamples() {
  $("sample-cards").replaceChildren(...SAMPLES.map((person) => {
    const card = el("button");
    card.type = "button";
    card.disabled = !info;
    card.setAttribute("aria-pressed", String(person === sample));
    card.append(el("strong", t(person.name)), el("span", t(person.story)));
    card.addEventListener("click", () => runSample(person));
    return card;
  }));
}

// The answers on screen are no longer those of a sample person, and any estimate is out of date.
function answersChanged() {
  hideResult();
  if (sample) { sample = null; drawSamples(); }
}

// ---------- start ----------

// Hide questions the loaded model does not use, and steps left empty.
function applyQuestions(fields) {
  form.querySelectorAll("[data-field]").forEach((node) => { node.hidden = !fields.has(node.dataset.field); });
  steps.forEach((step) => { step.hidden = !step.querySelector("[data-field]:not([hidden])"); });
}

function showEvidence() {
  const lim = facts.limitations;
  $("evidence-lead").textContent = t("The finished model was checked once on {n} survey respondents it had never seen. On average its estimates were close to what people reported, but not for everyone.", { n: people(facts.test_set.n_rows) });
  calibrationChart($("calibration"), facts.reliability);
  $("calibration-table").replaceChildren(calibrationTable(facts.reliability));
  $("by-age").replaceChildren(shareBars(lim.sensitivity_by_age.map((g) => ({ name: g.group, value: g.sensitivity }))));
  $("by-group").replaceChildren(gapRows(lim.under_prediction));
  $("evidence").hidden = false;
}

const heroPeople = peopleField($("hero-people"));

// Everything the scripts write on the page; runs again after a language change and keeps the answers.
function draw() {
  $("privacy").textContent = t(backend.privacy);
  buildStepList();
  showStep(current, false);
  drawSamples();
  if (loadError) {
    const text = loadError instanceof TypeError ? "Cannot reach the API." : loadError.message;
    $("status").textContent = [t(text), loadError.reason].filter(Boolean).join(" ");
    $("status").hidden = false;
  }
  if (!facts) heroPeople(0, t("100 people"));
  if (info) $("model-line").textContent = t("Model: {name}, version {version}", { name: info.model_name, version: info.version });
  if (facts) {
    const rate = inHundred(facts.test_set.prevalence);
    heroPeople(Math.round(facts.test_set.prevalence * 100), t("{rate} people highlighted", { rate }));
    $("hero-caption").replaceChildren(...parts("{rate} survey respondents used to test this model reported a diabetes diagnosis.", { rate: strongRate(rate) }));
    if (facts.reliability) showEvidence();
  }
  if (issues) showErrors(issues, false);
  if (shown) showResult(shown, false);
}

async function init() {
  useLanguage(preferredLanguage());
  draw();
  try {
    info = await backend.load();
    facts = info.evaluation_facts || null;
    applyQuestions(new Set(info.questions.map((q) => q.field)));
    $("submit").disabled = false;
  } catch (err) {
    loadError = err;
  }
  draw();
}

document.querySelectorAll(".langs button").forEach((button) => button.addEventListener("click", () => {
  useLanguage(button.dataset.lang);
  rememberLanguage(button.dataset.lang);
  draw();
}));
form.addEventListener("input", () => { answersChanged(); refresh(); }); // never show a stale estimate
form.addEventListener("change", refresh);
form.addEventListener("submit", (event) => {
  event.preventDefault();
  // Enter in a field on an earlier step moves on instead of submitting the whole form
  if ($("submit").hidden) $("next").click();
  else if (info) estimate();
});
form.addEventListener("reset", () => {
  clearErrors();
  answersChanged();
  setTimeout(refresh, 0);
});
form.querySelector("[type=reset]").addEventListener("click", () => setTimeout(() => showStep(0), 0));
form.querySelectorAll(".rest-no").forEach((button) => button.addEventListener("click", () => {
  for (const q of questions(button.closest(".step"))) {
    const radios = form.elements[q.dataset.field];
    if (!radios.value) radios.value = "no";
  }
  answersChanged();
  clearErrors();
  refresh();
}));
$("next").addEventListener("click", () => {
  const missing = missingIn(usedSteps()[current]);
  if (missing.length) showErrors(missing);
  else { clearErrors(); showStep(current + 1); }
});
$("back").addEventListener("click", () => { clearErrors(); showStep(current - 1); });
init();
