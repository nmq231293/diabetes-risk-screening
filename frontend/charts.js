"use strict";

// Drawing helpers. Every number comes from the caller (API response or saved test-set facts).

const pct = (p) => `${decimals(p * 100, 1)}%`;
const pct0 = (p) => `${Math.round(p * 100)}%`;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text; // textContent only: never inject server strings as HTML
  if (className) node.className = className;
  return node;
}

function svg(tag, attrs = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

// 100 people in a 10 x 10 field; highlight() colours the first n of them.
function peopleField(box) {
  const root = svg("svg", { viewBox: "0 0 400 420", role: "img" });
  const figures = [];
  for (let i = 0; i < 100; i++) {
    const x = (i % 10) * 40 + 20;
    const y = Math.floor(i / 10) * 42 + 4;
    const g = svg("g", { class: "person", style: `--i:${i}` });
    g.append(svg("circle", { cx: x, cy: y + 7, r: 6.5 }));
    g.append(svg("path", { d: `M${x - 11} ${y + 33}v-6a11 11 0 0 1 22 0v6a2 2 0 0 1-2 2h-18a2 2 0 0 1-2-2z` }));
    figures.push(g);
    root.append(g);
  }
  box.replaceChildren(root);
  return (n, label) => {
    root.setAttribute("aria-label", label);
    // next frame, so the colour change is animated after the field is in the page
    requestAnimationFrame(() => requestAnimationFrame(() => figures.forEach((g, i) => g.classList.toggle("case", i < n))));
  };
}

// Risk bands at equal widths (the low end would be unreadable on a linear scale), with the estimate marked.
function riskScale(p, bands, names) {
  const i = Math.max(0, bands.findIndex((b, k) => p < b.max_prob || k === bands.length - 1));
  const b = bands[i];
  const pos = ((i + (p - b.min_prob) / (b.max_prob - b.min_prob)) / bands.length) * 100;
  const box = el("div", undefined, "scale");
  const marker = el("div", undefined, "marker");
  const tag = el("span", t("Estimate {p}", { p: pct(p) }));
  tag.style.left = `clamp(62px, ${pos}%, 100% - 62px)`;
  const pin = el("i");
  pin.style.left = `clamp(2px, ${pos}%, 100% - 2px)`;
  marker.append(tag, pin);
  const row = el("div", undefined, "bands");
  row.style.setProperty("--n", bands.length);
  bands.forEach((band, k) => {
    const cell = el("div", undefined, k === i ? "here" : "");
    cell.style.setProperty("--c", `var(--risk-${Math.min(k + 1, 4)})`);
    cell.append(el("strong", names(band.name)), el("small", t("{lo} to {hi}", { lo: pct0(band.min_prob), hi: pct0(band.max_prob) })));
    row.append(cell);
  });
  box.append(marker, row);
  return box;
}

// Predicted vs observed for each group of similar estimates, with 95% intervals.
function calibrationChart(box, bins) {
  const top = Math.ceil(Math.max(...bins.map((b) => Math.max(b.ci_high, b.mean_pred))) * 10) / 10;
  const describe = (b) => [
    t("Estimates {lo} to {hi}", { lo: pct(b.lo), hi: pct(b.hi) }),
    t("Average estimate {p}", { p: pct(b.mean_pred) }),
    t("Reported a diagnosis: {p}", { p: pct(b.observed) }),
    t("{n} people", { n: people(b.n) }),
  ];
  const draw = () => {
    const w = box.clientWidth;
    if (!w) return;
    const h = Math.min(440, Math.max(300, w * 0.8));
    const m = { l: 48, r: 14, t: 26, b: 48 };
    const x = (v) => m.l + (v / top) * (w - m.l - m.r);
    const y = (v) => h - m.b - (v / top) * (h - m.t - m.b);
    const root = svg("svg", { viewBox: `0 0 ${w} ${h}`, height: h, role: "group", "aria-label": t("Average estimate against observed share with a diagnosis") });
    const text = (s, tx, ty, anchor) => {
      const n = svg("text", { x: tx, y: ty, "text-anchor": anchor });
      n.textContent = s;
      root.append(n);
    };
    for (let v = 0; v <= top + 1e-9; v += 0.1) {
      root.append(svg("line", { class: "grid", x1: m.l, x2: w - m.r, y1: y(v), y2: y(v) }));
      text(pct0(v), m.l - 10, y(v) + 4, "end");
      text(pct0(v), x(v), h - m.b + 20, "middle");
    }
    text(t("Share who reported a diagnosis"), 0, 12, "start");
    text(t("Average estimate"), w - m.r, h - 6, "end");
    root.append(svg("line", { class: "ideal", x1: x(0), y1: y(0), x2: x(top), y2: y(top) }));
    const tip = el("div", undefined, "tip");
    tip.hidden = true;
    for (const b of bins) {
      const cx = x(b.mean_pred);
      const cy = y(b.observed);
      root.append(svg("line", { class: "whisker", x1: cx, x2: cx, y1: y(b.ci_low), y2: y(b.ci_high) }));
      const hit = svg("circle", { class: "hit", cx, cy, r: 13, tabindex: 0, role: "img", "aria-label": describe(b).join(". ") });
      const show = () => {
        tip.replaceChildren(...describe(b).map((s) => el("div", s)));
        tip.style.left = `clamp(110px, ${cx}px, 100% - 110px)`;
        tip.style.top = `${cy}px`;
        tip.hidden = false;
      };
      hit.addEventListener("pointerenter", show);
      hit.addEventListener("focus", show);
      for (const off of ["pointerleave", "blur"]) hit.addEventListener(off, () => { tip.hidden = true; });
      root.append(hit, svg("circle", { class: "point", cx, cy, r: 5.5, "pointer-events": "none" }));
    }
    box.replaceChildren(root, tip);
  };
  let last = 0;
  if (box.watcher) box.watcher.disconnect(); // drawn again after a language change
  box.watcher = new ResizeObserver(() => {
    if (box.clientWidth !== last) { last = box.clientWidth; draw(); }
  });
  box.watcher.observe(box);
}

function calibrationTable(bins) {
  const table = el("table");
  const head = el("tr");
  for (const s of [t("Estimates"), t("People"), t("Average estimate"), t("Reported a diagnosis (95% interval)")]) head.append(el("th", s));
  table.append(head);
  for (const b of bins) {
    const row = el("tr");
    const range = (lo, hi) => t("{lo} to {hi}", { lo: pct(lo), hi: pct(hi) });
    for (const s of [range(b.lo, b.hi), people(b.n), pct(b.mean_pred), `${pct(b.observed)} (${range(b.ci_low, b.ci_high)})`]) row.append(el("td", s));
    table.append(row);
  }
  return table;
}

// One bar per row, 0 to 100%.
function shareBars(rows) {
  const box = el("div", undefined, "bars");
  for (const r of rows) {
    const track = el("div", undefined, "track");
    const bar = el("span");
    bar.style.width = `${r.value * 100}%`;
    track.append(bar);
    box.append(el("span", r.name), track, el("strong", pct0(r.value)));
  }
  return box;
}

// Two dots per row: average estimate and observed share, on a common scale from zero.
function gapRows(rows) {
  const max = Math.max(...rows.flatMap((r) => [r.predicted, r.observed])) * 1.15;
  const box = el("div");
  const key = el("div", undefined, "key");
  for (const [cls, s] of [["a", t("Average estimate")], ["b", t("Reported a diagnosis")]]) {
    const item = el("span");
    item.append(el("i", undefined, cls), s);
    key.append(item);
  }
  box.append(key);
  for (const r of rows) {
    const row = el("div", undefined, "gap-row");
    const ends = el("div", undefined, "ends");
    ends.append(el("strong", t(r.group)), el("span", t("{predicted} estimated, {observed} reported", { predicted: pct(r.predicted), observed: pct(r.observed) })));
    const track = el("div", undefined, "track");
    const [lo, hi] = [r.predicted, r.observed].map((v) => (v / max) * 100);
    const span = el("div", undefined, "span");
    span.style.left = `${Math.min(lo, hi)}%`;
    span.style.width = `${Math.abs(hi - lo)}%`;
    track.append(span);
    for (const [cls, v] of [["a", lo], ["b", hi]]) {
      const dot = el("div", undefined, `end ${cls}`);
      dot.style.left = `${v}%`;
      track.append(dot);
    }
    row.append(ends, track);
    box.append(row);
  }
  return box;
}
