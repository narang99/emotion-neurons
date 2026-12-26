// Shared by index.html and node.html: data loading, formatting, and the SVG line chart.

const NS = "http://www.w3.org/2000/svg";

async function loadData() {
  const response = await fetch("data.json");
  const data = await response.json();
  data.byName = Object.fromEntries(data.nodes.map((n) => [n.name, n]));
  data.parents = {};
  for (const n of data.nodes)
    for (const e of n.edges) (data.parents[e.child] ||= []).push({ parent: n.name, weight: e.weight, rank: e.rank });
  return data;
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const signed = (x, digits = 2) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(digits);
const pct = (p) => (p >= 99.995 ? "p100" : p < 0.005 ? "p0" : "p" + (p >= 99 || p < 1 ? p.toFixed(2) : p.toFixed(1)));
const keyOf = (name) => name.replace(/^mlp L(\d+) #(\d+)$/, "L$1_$2");
const layerOf = (name) => +name.match(/L(\d+)/)[1];

/** Atlas text: the token in [[ ]] becomes a <mark>. */
function marked(text) {
  return esc(text).replace(/\[\[(.*?)\]\]/s, "<mark>$1</mark>");
}

function el(tag, attrs = {}, parent) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

/**
 * Line chart with a log x axis.
 * series: [{k: [...], values: [...], color, dash, width, label}]
 * hlines: [{y, color, dash, label}], vlines: [{x, color, dash, label, width}]
 */
function lineChart(svg, { series, hlines = [], vlines = [], width = 720, height = 300, ylabel = "", xlabel = "k" }) {
  svg.innerHTML = "";
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const m = { l: 52, r: 14, t: 24, b: 36 };
  const xs = series.flatMap((s) => s.k);
  const ys = [...series.flatMap((s) => s.values), ...hlines.map((h) => h.y), 0];
  const xmax = Math.max(...xs), ymin = Math.min(...ys), ymax = Math.max(...ys);
  const pad = (ymax - ymin) * 0.06 || 1;
  const X = (k) => m.l + (Math.log(k) / Math.log(xmax)) * (width - m.l - m.r);
  const Y = (v) => m.t + ((ymax + pad - v) / (ymax - ymin + 2 * pad)) * (height - m.t - m.b);
  const axis = getComputedStyle(document.documentElement).getPropertyValue("--line");
  for (const k of [1, 10, 100, 1000, 10000, 100000].filter((k) => k <= xmax)) {
    el("line", { x1: X(k), x2: X(k), y1: m.t, y2: height - m.b, stroke: "var(--line)" }, svg);
    el("text", { x: X(k), y: height - m.b + 16, "text-anchor": "middle", class: "tick" }, svg).textContent = k;
  }
  const step = niceStep((ymax - ymin + 2 * pad) / 5);
  for (let v = Math.ceil((ymin - pad) / step) * step; v <= ymax + pad; v += step) {
    el("line", { x1: m.l, x2: width - m.r, y1: Y(v), y2: Y(v), stroke: "var(--line)", "stroke-width": Math.abs(v) < step / 2 ? 1.5 : 0.6 }, svg);
    el("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end", class: "tick" }, svg).textContent = +v.toFixed(3);
  }
  el("text", { x: width - m.r, y: height - 4, "text-anchor": "end", class: "tick" }, svg).textContent = xlabel;
  el("text", { x: 4, y: 12, class: "tick" }, svg).textContent = ylabel;
  for (const h of hlines) {
    el("line", { x1: m.l, x2: width - m.r, y1: Y(h.y), y2: Y(h.y), stroke: h.color, "stroke-dasharray": h.dash || "2 4", "stroke-width": 1.5 }, svg);
    if (h.label) el("text", { x: width - m.r - 4, y: Y(h.y) - 5, "text-anchor": "end", class: "tick", fill: h.color }, svg).textContent = h.label;
  }
  for (const s of series) {
    const d = s.k.map((k, i) => `${i ? "L" : "M"}${X(k).toFixed(1)},${Y(s.values[i]).toFixed(1)}`).join("");
    el("path", { d, fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-dasharray": s.dash || "" }, svg);
  }
  vlines.forEach((v, i) => {
    el("line", { x1: X(v.x), x2: X(v.x), y1: m.t, y2: height - m.b, stroke: v.color, "stroke-width": v.width || 2, "stroke-dasharray": v.dash || "" }, svg);
    if (v.label) el("text", { x: X(v.x) + 4, y: height - m.b - 6 - 14 * i, class: "tick", fill: v.color }, svg).textContent = v.label;
  });
  return { X, Y };
}

function niceStep(raw) {
  const p = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 2.5, 5, 10].map((f) => f * p).find((s) => s >= raw);
}

function atlasTable(rows, prompt = false) {
  const body = rows
    .map((r) => `<tr><td class="num">${signed(r.activation, 3)}</td><td class="num">${pct(r.percentile)}</td><td class="${prompt ? "prompt" : "ctx"}">${prompt ? esc(r.text) : marked(r.text)}</td></tr>`)
    .join("");
  return `<table class="atlas"><thead><tr><th class="num">act</th><th class="num">pct</th><th>text</th></tr></thead><tbody>${body}</tbody></table>`;
}
