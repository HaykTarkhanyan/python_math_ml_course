"use strict";
// Shared helpers for every page: theme, outline, demos, charts, small images. No library, no network.
// The API for lesson authors is documented in WRITING_GUIDE.md.
const NS = "http://www.w3.org/2000/svg";
const C = { red: "var(--c1)", blue: "var(--c2)", orange: "var(--c3)", gray: "var(--c4)", fg: "var(--fg)", muted: "var(--muted)" };

function need(id) {
  const el = document.getElementById(id);
  if (!el) throw new Error("Missing element #" + id);
  return el;
}
function mk(tag, attrs, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
function h(tag, attrs, parent, html) {
  const e = document.createElement(tag);
  for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
  if (html !== undefined) e.innerHTML = html;
  if (parent) parent.appendChild(e);
  return e;
}
function store(k, v) {
  try {
    if (v === undefined) return localStorage.getItem(k);
    localStorage.setItem(k, v);
  } catch (e) { console.warn("browser storage is not available", e); }
  return null;
}

(function theme() {
  const btn = document.getElementById("theme-btn");
  if (!btn) return;
  const order = ["auto", "dark", "light"];
  let cur = store("medai-theme") || "auto";
  function apply() {
    if (cur === "auto") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", cur);
    btn.textContent = "Theme: " + cur;
  }
  btn.addEventListener("click", () => { cur = order[(order.indexOf(cur) + 1) % 3]; store("medai-theme", cur); apply(); });
  apply();
})();

(function outline() {
  const links = Array.from(document.querySelectorAll("nav.toc a"));
  const targets = links.map(a => document.getElementById(decodeURIComponent(a.getAttribute("href").slice(1))));
  function open(t) { for (let d = t && t.closest("details"); d; d = d.parentElement && d.parentElement.closest("details")) d.open = true; }
  function openHash() { open(document.getElementById(decodeURIComponent(location.hash.slice(1)))); }
  links.forEach((a, i) => a.addEventListener("click", () => open(targets[i])));
  function mark() {
    let here = -1;
    targets.forEach((t, i) => { if (t && t.getBoundingClientRect().top < 130) here = i; });
    links.forEach((a, i) => a.classList.toggle("here", i === here));
  }
  addEventListener("hashchange", openHash);
  addEventListener("scroll", mark, { passive: true });
  if (location.hash) openHash();
  mark();
})();

// "I finished this page" ticks, kept in this browser only.
document.querySelectorAll("input[data-done]").forEach(box => {
  const key = "medai-done-" + box.dataset.done;
  box.checked = store(key) === "1";
  box.addEventListener("change", () => { store(key, box.checked ? "1" : "0"); document.dispatchEvent(new Event("medai-done")); });
});

// ---------------------------------------------------------------- random numbers (seed 509 by default)
function rng(seed = 509) {
  let a = seed | 0;
  const r = function () {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  r.normal = (m = 0, s = 1) => m + s * Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  r.int = n => Math.floor(r() * n);
  return r;
}
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const pct = (v, d = 0) => (100 * v).toFixed(d) + "%";

// ---------------------------------------------------------------- demo: controls plus a draw function
// demo("id", { controls: [ {type:"range",key,label,min,max,step,value,fmt}, {type:"select",key,label,options:[[value,text]],value},
//   {type:"check",key,label,value}, {type:"button",key,label} ], draw(v, out) {...} })
// v holds the current values; a button's value is how often it was pressed. "out" is emptied before every draw.
function demo(id, cfg) {
  const root = need(id), v = {};
  const bar = h("div", { class: "controls" }, root), out = h("div", { class: "out" }, root);
  const redraw = () => { out.replaceChildren(); cfg.draw(v, out); };
  for (const c of cfg.controls || []) {
    if (c.type === "range") {
      v[c.key] = c.value;
      const lab = h("label", {}, bar), fmt = c.fmt || (x => String(x));
      lab.append(c.label + " ");
      const inp = h("input", { type: "range", min: c.min, max: c.max, step: c.step, value: c.value, "aria-label": c.label }, lab);
      const val = h("b", {}, lab, fmt(c.value));
      inp.addEventListener("input", () => { v[c.key] = parseFloat(inp.value); val.innerHTML = fmt(v[c.key]); redraw(); });
    } else if (c.type === "select") {
      v[c.key] = c.value !== undefined ? c.value : c.options[0][0];
      const lab = h("label", {}, bar);
      lab.append(c.label + " ");
      const sel = h("select", { "aria-label": c.label }, lab);
      for (const [val, text] of c.options) { const o = h("option", { value: val }, sel); o.textContent = text; }
      sel.value = v[c.key];
      sel.addEventListener("change", () => { v[c.key] = sel.value; redraw(); });
    } else if (c.type === "check") {
      v[c.key] = !!c.value;
      const lab = h("label", {}, bar), box = h("input", { type: "checkbox" }, lab);
      box.checked = v[c.key];
      lab.append(" " + c.label);
      box.addEventListener("change", () => { v[c.key] = box.checked; redraw(); });
    } else if (c.type === "button") {
      v[c.key] = 0;
      const b = h("button", { type: "button" }, bar);
      b.textContent = c.label;
      b.addEventListener("click", () => { v[c.key] += 1; redraw(); });
    } else throw new Error("Unknown control type " + c.type);
  }
  if (!(cfg.controls || []).length) bar.remove();
  redraw();
  return { values: v, redraw };
}
function say(out, html) { return h("p", {}, out, html); }

// ---------------------------------------------------------------- charts
const tipEl = h("div", { class: "tip" }, document.body);
function tip(el, text) {
  el.addEventListener("pointermove", ev => {
    tipEl.textContent = typeof text === "function" ? text(ev) : text;
    tipEl.style.display = tipEl.textContent ? "block" : "none";
    const w = tipEl.offsetWidth;
    tipEl.style.left = Math.min(ev.clientX + 12, innerWidth - w - 6) + "px";
    tipEl.style.top = (ev.clientY + 14) + "px";
  });
  el.addEventListener("pointerleave", () => { tipEl.style.display = "none"; });
}
function legend(out, items) {
  const d = h("div", { class: "legend" }, out);
  for (const it of items) {
    const s = h("span", {}, d), i = h("i", {}, s);
    i.style.background = it.color;
    s.append(it.name);
  }
  return d;
}
function niceTicks(lo, hi, n = 5) {
  const raw = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(k => k * p).find(s => s >= raw - 1e-12);
  const t = [];
  for (let x = Math.ceil(lo / step - 1e-9) * step; x <= hi + step * 1e-6; x += step) t.push(Math.abs(x) < step * 1e-9 ? 0 : x);
  return t;
}
const short = v => Number.isInteger(+v.toFixed(6)) ? String(Math.round(v)) : String(+v.toPrecision(3));

// Grouped vertical bars with value labels: bars(out, {groups:["A","B"], series:[{name,color,values}], min, max, fmt, ylabel, height})
function bars(out, cfg) {
  const W = cfg.width || 760, H = cfg.height || 250, m = { l: cfg.ylabel ? 60 : 46, r: 12, t: 20, b: 32 };
  const all = cfg.series.flatMap(s => s.values), lo = cfg.min ?? Math.min(0, ...all), hi = cfg.max ?? Math.max(...all) * 1.1;
  const svg = mk("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": cfg.label || "bar chart" }, out);
  const y = v => m.t + (hi - v) / (hi - lo) * (H - m.t - m.b), fmt = cfg.fmt || short;
  for (const t of cfg.ticks || niceTicks(lo, hi, 4)) {
    mk("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: "grid" }, svg);
    mk("text", { x: m.l - 6, y: y(t) + 4, class: "tick", "text-anchor": "end" }, svg, (cfg.tickFmt || fmt)(t));
  }
  if (cfg.ylabel) mk("text", { x: 13, y: (m.t + H - m.b) / 2, class: "lab", "text-anchor": "middle", transform: `rotate(-90 13 ${(m.t + H - m.b) / 2})` }, svg, cfg.ylabel);
  const gw = (W - m.l - m.r) / cfg.groups.length, bw = Math.min(cfg.barMax || 60, gw * 0.8 / cfg.series.length);
  cfg.groups.forEach((g, gi) => {
    const cx = m.l + gw * (gi + 0.5), x0 = cx - bw * cfg.series.length / 2;
    cfg.series.forEach((s, si) => {
      const v = s.values[gi];
      if (v === null || v === undefined) return;
      const top = y(clamp(Math.max(v, 0), lo, hi)), bot = y(clamp(Math.min(v, 0), lo, hi));
      const color = cfg.colorOf ? cfg.colorOf(gi, si) || s.color : s.color;
      const r = mk("rect", { x: x0 + si * bw + 1.5, y: top, width: Math.max(1, bw - 3), height: Math.max(1, bot - top), rx: 2, style: `fill:${color}` }, svg);
      tip(r, `${s.name ? s.name + ", " : ""}${g}: ${fmt(v)}`);
      mk("text", { x: x0 + (si + 0.5) * bw, y: v >= 0 ? top - 5 : bot + 13, class: "val", "text-anchor": "middle" }, svg, fmt(v));
    });
    mk("text", { x: cx, y: H - m.b + 18, class: "lab", "text-anchor": "middle" }, svg, g);
  });
  if (cfg.series.length > 1) legend(out, cfg.series);
  return svg;
}

// Horizontal bars, good for long names: hbars(out, {items:[{name,value,color}], min, max, fmt, labelWidth})
function hbars(out, cfg) {
  const W = 760, rh = cfg.rowHeight || 30, L = cfg.labelWidth || 220, R = 64, H = rh * cfg.items.length + 8;
  const lo = cfg.min ?? 0, hi = cfg.max ?? Math.max(...cfg.items.map(i => i.value)), fmt = cfg.fmt || short;
  const svg = mk("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": cfg.label || "bar chart" }, out);
  const x = v => L + (clamp(v, lo, hi) - lo) / (hi - lo) * (W - L - R);
  cfg.items.forEach((it, i) => {
    const y = 4 + i * rh;
    mk("text", { x: L - 8, y: y + rh / 2 + 4, class: "lab", "text-anchor": "end" }, svg, it.name);
    const r = mk("rect", { x: L, y: y + 4, width: Math.max(1, x(it.value) - L), height: rh - 8, rx: 2, style: `fill:${it.color || C.blue}` }, svg);
    tip(r, `${it.name}: ${fmt(it.value)}`);
    mk("text", { x: x(it.value) + 6, y: y + rh / 2 + 4, class: "val" }, svg, fmt(it.value));
  });
  return svg;
}

// Lines and points on numeric axes with hover values.
// xy(out, {xmin,xmax,ymin,ymax,xlabel,ylabel,width,height,xfmt,yfmt,xticks,yticks, legend:false,
//   series:[{name,color,points:[[x,y],...],line:true,dots:false,step:false,dash:false,width:2.5,r:4,opacity:1}],
//   bands:[{color,points:[[x,lo,hi],...],opacity}], vlines:[{x,label,color}], hlines:[{y,label,color}], marks:[{x,y,label,color,dx,dy,anchor}]})
function xy(out, cfg) {
  const W = cfg.width || 760, H = cfg.height || 300, m = { l: cfg.ylabel ? 62 : 48, r: cfg.right || 18, t: 16, b: cfg.xlabel ? 48 : 30 };
  const X = v => m.l + (v - cfg.xmin) / (cfg.xmax - cfg.xmin) * (W - m.l - m.r);
  const Y = v => m.t + (cfg.ymax - v) / (cfg.ymax - cfg.ymin) * (H - m.t - m.b);
  const xf = cfg.xfmt || short, yf = cfg.yfmt || short;
  const svg = mk("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": cfg.label || `${cfg.ylabel || "y"} against ${cfg.xlabel || "x"}` }, out);
  for (const t of cfg.yticks || niceTicks(cfg.ymin, cfg.ymax)) {
    mk("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "grid" }, svg);
    mk("text", { x: m.l - 6, y: Y(t) + 4, class: "tick", "text-anchor": "end" }, svg, yf(t));
  }
  for (const t of cfg.xticks || niceTicks(cfg.xmin, cfg.xmax, 6)) {
    mk("line", { x1: X(t), x2: X(t), y1: H - m.b, y2: H - m.b + 4, class: "axis" }, svg);
    mk("text", { x: X(t), y: H - m.b + 17, class: "tick", "text-anchor": "middle" }, svg, xf(t));
  }
  mk("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, svg);
  if (cfg.xlabel) mk("text", { x: (m.l + W - m.r) / 2, y: H - 8, class: "lab", "text-anchor": "middle" }, svg, cfg.xlabel);
  if (cfg.ylabel) mk("text", { x: 14, y: (m.t + H - m.b) / 2, class: "lab", "text-anchor": "middle", transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})` }, svg, cfg.ylabel);
  const clipId = "clip" + Math.random().toString(36).slice(2);
  const cp = mk("clipPath", { id: clipId }, mk("defs", {}, svg));
  mk("rect", { x: m.l, y: m.t - 6, width: W - m.l - m.r, height: H - m.t - m.b + 12 }, cp);
  const g = mk("g", { "clip-path": `url(#${clipId})` }, svg);
  for (const b of cfg.bands || []) {
    const up = b.points.map(p => `${X(p[0])},${Y(p[2])}`), dn = b.points.slice().reverse().map(p => `${X(p[0])},${Y(p[1])}`);
    mk("polygon", { points: up.concat(dn).join(" "), style: `fill:${b.color || C.gray};opacity:${b.opacity || 0.18}` }, g);
  }
  for (const s of cfg.series || []) {
    if (s.line !== false && s.points.length > 1) {
      let d = "";
      s.points.forEach((p, i) => {
        if (i && s.step) d += `H${X(p[0]).toFixed(1)}`;
        d += `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`;
      });
      mk("path", { d, fill: "none", style: `stroke:${s.color || C.blue};stroke-width:${s.width || 2.5};stroke-linejoin:round;opacity:${s.opacity ?? 1}` + (s.dash ? ";stroke-dasharray:6 5" : "") }, g);
    }
    if (s.dots || s.line === false) for (const p of s.points) mk("circle", { cx: X(p[0]), cy: Y(p[1]), r: s.r || 4, style: `fill:${p[2] || s.color || C.blue};opacity:${s.opacity ?? 1}` }, g);
  }
  for (const l of cfg.vlines || []) {
    mk("line", { x1: X(l.x), x2: X(l.x), y1: m.t, y2: H - m.b, style: `stroke:${l.color || C.muted};stroke-width:1.6;stroke-dasharray:5 4` }, svg);
    if (l.label) { const right = X(l.x) > W * 0.7; mk("text", { x: X(l.x) + (right ? -6 : 6), y: m.t + 11 + (l.dy || 0), class: "mark", "text-anchor": right ? "end" : "start", style: `fill:${l.color || C.muted}` }, svg, l.label); }
  }
  for (const l of cfg.hlines || []) {
    mk("line", { x1: m.l, x2: W - m.r, y1: Y(l.y), y2: Y(l.y), style: `stroke:${l.color || C.muted};stroke-width:1.6;stroke-dasharray:5 4` }, svg);
    if (l.label) mk("text", { x: W - m.r - 4, y: Y(l.y) - 5, class: "mark", "text-anchor": "end", style: `fill:${l.color || C.muted}` }, svg, l.label);
  }
  for (const p of cfg.marks || []) {
    mk("circle", { cx: X(p.x), cy: Y(p.y), r: p.r || 5.5, style: `fill:${p.color || C.red}` }, svg);
    if (p.label) mk("text", { x: X(p.x) + (p.dx ?? 9), y: Y(p.y) + (p.dy ?? 4), class: "mark", "text-anchor": p.anchor || "start" }, svg, p.label);
  }
  const named = (cfg.series || []).filter(s => s.name);
  if (named.length) {
    const hit = mk("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, style: "fill:transparent" }, svg);
    tip(hit, ev => {
      const b = svg.getBoundingClientRect(), px = (ev.clientX - b.left) * W / b.width, py = (ev.clientY - b.top) * H / b.height;
      let best = null, bd = 900;
      for (const s of named) for (const p of s.points) { const d = (X(p[0]) - px) ** 2 + (Y(p[1]) - py) ** 2; if (d < bd) { bd = d; best = [s, p]; } }
      return best ? `${best[0].name}\n${cfg.xlabel || "x"}: ${xf(best[1][0])}\n${cfg.ylabel || "y"}: ${yf(best[1][1])}` : "";
    });
    if (cfg.legend !== false && named.length > 1) legend(out, named.map(s => ({ name: s.name, color: s.color || C.blue })));
  }
  svg.toX = X; svg.toY = Y;
  return svg;
}

// A grid of cells (masks, confusion tables, patches): cells(out, {rows, cols, size, cell(r,c) -> {fill,text,color}, onClick(r,c), label})
function cells(out, cfg) {
  const s = cfg.size || 34, W = cfg.cols * s + 2, H = cfg.rows * s + 2;
  const svg = mk("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": cfg.label || "grid" }, out);
  svg.style.maxWidth = W + "px";
  for (let r = 0; r < cfg.rows; r++) for (let c = 0; c < cfg.cols; c++) {
    const k = cfg.cell(r, c) || {};
    const q = mk("rect", { x: 1 + c * s, y: 1 + r * s, width: s, height: s, style: `fill:${k.fill || "var(--card)"};stroke:var(--border);${cfg.onClick ? "cursor:pointer" : ""}` }, svg);
    if (k.text !== undefined) mk("text", { x: 1 + (c + 0.5) * s, y: 1 + (r + 0.5) * s + 4.5, "text-anchor": "middle", "font-size": Math.min(14, s * 0.42), style: `pointer-events:none;${k.color ? "fill:" + k.color : ""}` }, svg, String(k.text));
    if (cfg.onClick) q.addEventListener("click", () => cfg.onClick(r, c));
  }
  return svg;
}

// Grayscale images next to each other: images(out, [{w,h,data,lo,hi,label,size}]). data has w*h numbers, row by row.
// A pixel may get a colour through "rgb(i) -> [r,g,b] or null" (overlays).
function images(out, list) {
  const row = h("div", { class: "images" }, out);
  for (const im of list) {
    if (im.data.length !== im.w * im.h) throw new Error(`Image "${im.label}": ${im.data.length} values for ${im.w}x${im.h}`);
    const f = h("figure", {}, row), cv = h("canvas", { width: im.w, height: im.h, role: "img", "aria-label": im.label || "image" }, f);
    const width = im.size || 230;
    cv.style.width = width + "px";
    f.style.maxWidth = width + "px";
    const ctx = cv.getContext("2d"), px = ctx.createImageData(im.w, im.h);
    let lo = im.lo, hi = im.hi;
    if (lo === undefined || hi === undefined) { lo = Infinity; hi = -Infinity; for (const v of im.data) { if (v < lo) lo = v; if (v > hi) hi = v; } }
    for (let i = 0; i < im.data.length; i++) {
      const o = im.rgb && im.rgb(i), g = clamp((im.data[i] - lo) / (hi - lo || 1), 0, 1) * 255;
      px.data[4 * i] = o ? o[0] : g; px.data[4 * i + 1] = o ? o[1] : g; px.data[4 * i + 2] = o ? o[2] : g; px.data[4 * i + 3] = 255;
    }
    ctx.putImageData(px, 0, 0);
    if (im.label) h("figcaption", {}, f, im.label);
  }
  return row;
}

// Diverging colours for <td data-v="number"> cells: green above the median, red below; heat("table-id", false) flips it.
function heat(tableId, higherIsBetter = true) {
  const tds = Array.from(need(tableId).querySelectorAll("td[data-v]"));
  if (!tds.length) throw new Error("No heat cells in #" + tableId);
  const s = tds.map(c => parseFloat(c.dataset.v)).sort((a, b) => a - b), n = s.length;
  const med = n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
  for (const c of tds) {
    const v = parseFloat(c.dataset.v), good = higherIsBetter ? v >= med : v <= med, span = v >= med ? s[n - 1] - med : med - s[0];
    c.style.background = `rgb(var(${good ? "--heat-good" : "--heat-bad"}) / ${(span > 0 ? 0.4 * Math.abs(v - med) / span : 0).toFixed(3)})`;
  }
}

// ---------------------------------------------------------------- small image and signal tools
// In-place FFT of n values (n a power of two); fft2 does an n x n image given as Float64Array re, im.
function fft1(re, im, inv) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (inv ? 2 : -2) * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2, xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
  if (inv) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}
function fft2(re, im, n, inv = false) {
  const a = new Float64Array(n), b = new Float64Array(n);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) { a[c] = re[r * n + c]; b[c] = im[r * n + c]; }
    fft1(a, b, inv);
    for (let c = 0; c < n; c++) { re[r * n + c] = a[c]; im[r * n + c] = b[c]; }
  }
  for (let c = 0; c < n; c++) {
    for (let r = 0; r < n; r++) { a[r] = re[r * n + c]; b[r] = im[r * n + c]; }
    fft1(a, b, inv);
    for (let r = 0; r < n; r++) { re[r * n + c] = a[r]; im[r * n + c] = b[r]; }
  }
}
// Swap quadrants so the zero frequency sits in the middle (its own inverse for even n).
function fftshift(d, n) {
  const o = new Float64Array(n * n), k = n / 2;
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) o[((r + k) % n) * n + (c + k) % n] = d[r * n + c];
  return o;
}
// A made-up head slice (a sum of ellipses, in the spirit of the Shepp-Logan phantom), values about 0 to 1.
function phantom(n) {
  const E = [[1, .69, .92, 0, 0, 0], [-.8, .6624, .874, 0, -.0184, 0], [-.2, .11, .31, .22, 0, -18], [-.2, .16, .41, -.22, 0, 18], [.1, .21, .25, 0, .35, 0],
    [.1, .046, .046, 0, .1, 0], [.1, .046, .046, 0, -.1, 0], [.1, .046, .023, -.08, -.605, 0], [.1, .023, .023, 0, -.606, 0], [.1, .023, .046, .06, -.605, 0]];
  const o = new Float64Array(n * n);
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const x = (2 * c + 1) / n - 1, y = 1 - (2 * r + 1) / n;
    let v = 0;
    for (const [A, a, b, x0, y0, deg] of E) {
      const t = deg * Math.PI / 180, dx = x - x0, dy = y - y0, u = dx * Math.cos(t) + dy * Math.sin(t), w = -dx * Math.sin(t) + dy * Math.cos(t);
      if ((u / a) ** 2 + (w / b) ** 2 <= 1) v += A;
    }
    o[r * n + c] = v;
  }
  return o;
}
