// Lesson 4 demos. All shapes and annotators are made up for illustration.
const illus = (out, text) => h("p", { class: "illus" }, out, "Illustrative numbers. " + (text || ""));
const OUTLINE = "stroke:var(--fg);stroke-width:2.6;stroke-linecap:square;fill:none;pointer-events:none";

// ---- metrics on a binary mask (Uint8Array, rows x cols). Distances are measured between the centres of border pixels.
function borderPixels(m, rows, cols) {
  const at = (r, c) => r >= 0 && c >= 0 && r < rows && c < cols && m[r * cols + c], b = [];
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) if (at(r, c) && !(at(r - 1, c) && at(r + 1, c) && at(r, c - 1) && at(r, c + 1))) b.push([r, c]);
  return b;
}
function percentile(a, q) {
  const s = a.slice().sort((x, y) => x - y), i = q * (s.length - 1), lo = Math.floor(i);
  return s[lo] + (i - lo) * (s[Math.min(lo + 1, s.length - 1)] - s[lo]);
}
function maskMetrics(ref, seg, rows, cols, mm = 1, tol = 1) {
  let tp = 0, R = 0, S = 0;
  for (let i = 0; i < ref.length; i++) { R += ref[i]; S += seg[i]; tp += ref[i] & seg[i]; }
  const o = { tp, R, S, dice: 2 * tp / (R + S), iou: tp / (R + S - tp), vol: S / R - 1, hd: null, hd95: null, nsd: null };
  const a = borderPixels(ref, rows, cols), b = borderPixels(seg, rows, cols);
  if (!a.length || !b.length) return o;
  const near = (p, q) => p.map(([r, c]) => mm * Math.min(...q.map(([x, y]) => Math.hypot(r - x, c - y)))), ab = near(a, b), ba = near(b, a), ok = d => d.filter(x => x <= tol + 1e-9).length;
  o.hd = Math.max(...ab, ...ba);
  o.hd95 = Math.max(percentile(ab, 0.95), percentile(ba, 0.95));
  o.nsd = (ok(ab) + ok(ba)) / (a.length + b.length);
  return o;
}
function pieces(m, rows, cols) { // connected pieces, diagonal neighbours count as connected
  const seen = new Uint8Array(m.length);
  let n = 0;
  for (let s = 0; s < m.length; s++) if (m[s] && !seen[s]) {
    n++; seen[s] = 1;
    for (const stack = [s]; stack.length;) {
      const i = stack.pop(), r = Math.floor(i / cols), c = i % cols;
      for (let y = Math.max(0, r - 1); y <= Math.min(rows - 1, r + 1); y++) for (let x = Math.max(0, c - 1); x <= Math.min(cols - 1, c + 1); x++) { const j = y * cols + x; if (m[j] && !seen[j]) { seen[j] = 1; stack.push(j); } }
    }
  }
  return n;
}
const shape = (rows, cols, inside) => Uint8Array.from({ length: rows * cols }, (_, i) => inside(Math.floor(i / cols), i % cols) ? 1 : 0);
function maskGrid(out, ref, seg, rows, cols, size, label, onClick, extra) {
  const svg = cells(out, { rows, cols, size, label, onClick, cell: (r, c) => { const i = r * cols + c; return { fill: ref[i] && seg[i] ? C.blue : ref[i] ? C.red : seg[i] ? C.orange : extra && extra[i] ? C.gray : "var(--cell)" }; } });
  let d = "";
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) if (ref[r * cols + c]) { // outline of the reference
    const x = 1 + c * size, y = 1 + r * size, off = (rr, cc) => rr < 0 || cc < 0 || rr >= rows || cc >= cols || !ref[rr * cols + cc];
    if (off(r - 1, c)) d += `M${x},${y}h${size}`;
    if (off(r + 1, c)) d += `M${x},${y + size}h${size}`;
    if (off(r, c - 1)) d += `M${x},${y}v${size}`;
    if (off(r, c + 1)) d += `M${x + size},${y}v${size}`;
  }
  mk("path", { d, style: OUTLINE }, svg);
  return svg;
}
function numberTable(out, head, rows) {
  const row = (tag, r) => "<tr>" + r.map(x => `<${tag}>${x}</${tag}>`).join("") + "</tr>";
  return h("table", {}, out, `<thead>${row("th", head)}</thead><tbody>${rows.map(r => row("td", r)).join("")}</tbody>`);
}
const mmText = x => x === null ? "none (a mask is empty)" : x.toFixed(1) + " mm";

// ---- 1. paint a mask
{
  const rows = 14, cols = 22, ref = shape(rows, cols, (r, c) => ((r - 6.5) / 4.6) ** 2 + ((c - 7.5) / 5.6) ** 2 <= 1);
  const near = (r, c, y, x) => ((r - 6.5) / y) ** 2 + ((c - 7.5) / x) ** 2 <= 1;
  const start = {
    stray: shape(rows, cols, (r, c) => near(r, c, 4.6, 5.6) || (r === 3 && c === 19)),
    shift: shape(rows, cols, (r, c) => near(r, c - 1, 4.6, 5.6)),
    small: shape(rows, cols, (r, c) => near(r, c, 3.6, 4.6)),
    large: shape(rows, cols, (r, c) => near(r, c, 5.6, 6.6)),
    half: shape(rows, cols, (r, c) => near(r, c, 4.6, 5.6) && c < 8),
  };
  let seg = start.stray.slice(), lastPreset = "stray", lastClear = 0;
  const paint = demo("paint", {
    controls: [
      { type: "select", key: "preset", label: "Start from", options: [["stray", "perfect, plus one stray pixel"], ["shift", "shifted by one pixel"], ["small", "one pixel too small all round"], ["large", "one pixel too large all round"], ["half", "only the left half"]], value: "stray" },
      { type: "range", key: "mm", label: "Pixel size", min: 0.5, max: 3, step: 0.5, value: 1, fmt: v => v + " mm" },
      { type: "range", key: "tol", label: "Accepted border error", min: 0, max: 8, step: 0.5, value: 1, fmt: v => v + " mm" },
      { type: "button", key: "clear", label: "Empty mask" },
    ],
    draw(v, out) {
      if (v.preset !== lastPreset) { seg = start[v.preset].slice(); lastPreset = v.preset; }
      if (v.clear !== lastClear) { seg = new Uint8Array(rows * cols); lastClear = v.clear; }
      legend(out, [{ name: "both agree", color: C.blue }, { name: "missed by your mask", color: C.red }, { name: "too much in your mask", color: C.orange }]);
      maskGrid(out, ref, seg, rows, cols, 24, "your mask against the reference outline", (r, c) => { seg[r * cols + c] ^= 1; paint.redraw(); });
      const m = maskMetrics(ref, seg, rows, cols, v.mm, v.tol);
      numberTable(out, ["Dice", "IoU", "Volume error", "HD", "HD95", "Surface Dice"], [[m.dice.toFixed(3), m.iou.toFixed(3), (m.vol > 0 ? "+" : "") + pct(m.vol), mmText(m.hd), mmText(m.hd95), m.nsd === null ? "none" : m.nsd.toFixed(3)]]);
      say(out, m.S === 0 ? "<b>An empty mask: Dice 0, and no distance can be computed.</b> A paper has to say what it does with such cases."
        : `<b>Dice ${m.dice.toFixed(2)}, worst border error ${mmText(m.hd)}.</b> ${m.dice > 0.9 && m.hd >= 5 * v.mm ? "Dice says excellent, the distance says alarm. Both are right about their own question." : m.hd <= 1.5 * v.mm && m.dice < 0.9 ? "The border is never more than one or two pixels off, but Dice is already below 0.9." : "Click pixels and see which number reacts."}`);
      illus(out, "Click any pixel to switch it on or off. The thick line is the reference. Add stray pixels far away one by one: HD jumps with the first, HD95 only when they are more than about 5% of your border pixels.");
    },
  });
}

// ---- 2. the same border error at every size (spheres, exact formulas)
demo("sizes", {
  controls: [
    { type: "range", key: "e", label: "Border error", min: 0.5, max: 3, step: 0.5, value: 1, fmt: v => v + " mm" },
    { type: "range", key: "d", label: "Lesion diameter", min: 6, max: 60, step: 1, value: 10, fmt: v => v + " mm" },
  ],
  draw(v, out) {
    const e = v.e, f = { shift: d => { const r = d / 2; return e >= 2 * r ? 0 : 1 - 3 * e / (4 * r) + e ** 3 / (16 * r ** 3); }, large: d => { const r = d / 2; return 2 * r ** 3 / (r ** 3 + (r + e) ** 3); }, small: d => { const r = d / 2, s = Math.max(0, r - e); return 2 * s ** 3 / (r ** 3 + s ** 3); } };
    const ds = Array.from({ length: 109 }, (_, i) => 6 + i * 0.5), row = h("div", { class: "row" }, out), a = h("div", {}, row), b = h("div", {}, row);
    const svg = mk("svg", { viewBox: "0 0 330 290", role: "img", "aria-label": "lesion and prediction to scale" }, a), k = 4.4, R = v.d / 2 * k, cy = 150;
    mk("circle", { cx: 165, cy, r: R, style: `fill:${C.gray};opacity:.35` }, svg);
    mk("circle", { cx: 165, cy, r: Math.max(0.5, R - e * k), style: `fill:none;stroke:${C.red};stroke-width:2.4` }, svg);
    mk("line", { x1: 12, x2: 12 + 10 * k, y1: 262, y2: 262, style: `stroke:${C.fg};stroke-width:2` }, svg);
    mk("text", { x: 12, y: 255, "font-size": 12 }, svg, "10 mm");
    mk("text", { x: 165, y: 285, class: "lab", "text-anchor": "middle", "font-size": 12.5 }, svg, "gray: the lesion, red: a mask that is too small");
    xy(b, { width: 430, height: 300, xmin: 6, xmax: 60, ymin: 0, ymax: 1, xlabel: "lesion diameter (mm)", ylabel: "Dice", vlines: [{ x: v.d, color: C.fg }],
      series: [{ name: "too small", color: C.red, points: ds.map(d => [d, f.small(d)]) }, { name: "too large", color: C.blue, points: ds.map(d => [d, f.large(d)]) }, { name: "shifted", color: C.orange, points: ds.map(d => [d, f.shift(d)]) }] });
    const vol = (Math.max(0, v.d / 2 - e) / (v.d / 2)) ** 3 - 1;
    say(out, `<b>A border error of ${e} mm on a ${v.d} mm lesion: Dice ${f.small(v.d).toFixed(2)} if the mask is too small, ${f.large(v.d).toFixed(2)} if it is too large, ${f.shift(v.d).toFixed(2)} if it is shifted.</b> The Hausdorff distance is ${e} mm in all three cases, at every size. The mask that is too small loses ${pct(-vol)} of the volume.`);
    illus(out, "Perfect spheres in 3D. Keep the error at 1 mm and move the diameter from 10 to 60 mm: Dice of the mask that is too small goes from 0.68 to 0.95, and the person who drew it was equally careful.");
  },
});

// ---- 3. two masks with the same Dice
{
  const n = 16, near = (r, c, y, x, rad) => (r - y) ** 2 + (c - x) ** 2 <= rad * rad, S = f => shape(n, n, f);
  const big = (r, c) => near(r, c, 9, 5.5, 4.3), spot = (r, c) => r >= 2 && r <= 4 && c >= 11 && c <= 13;
  const tum = (r, c) => near(r, c, 7.5, 6.5, 4), cord = (r, c) => near(r, c, 7.5, 12.5, 1.6);
  const tubeRow = c => Math.round(7 + 2.6 * Math.sin(c / 2.6)), tube = (r, c) => c >= 1 && c <= 14 && (r === tubeRow(c) || r === tubeRow(c) + 1);
  const drop = (m, list) => { const o = m.slice(); for (const [r, c] of list) { if (!o[r * n + c]) throw new Error("not in the mask: " + r + "," + c); o[r * n + c] = 0; } return o; };
  const add = (m, list) => { const o = m.slice(); for (const [r, c] of list) { if (o[r * n + c]) throw new Error("already in the mask: " + r + "," + c); o[r * n + c] = 1; } return o; };
  const left = (m, k) => { const o = []; for (let c = 0; c < n && o.length < k; c++) for (let r = 0; r < n && o.length < k; r++) if (m[r * n + c]) o.push([r, c]); return o; };
  const two = S((r, c) => big(r, c) || spot(r, c)), one = S(tum), cordMask = S(cord), pipe = S(tube), spots = [];
  for (let r = 2; r <= 4; r++) for (let c = 11; c <= 13; c++) spots.push([r, c]);
  const inCord = m => m.reduce((s, x, i) => s + (x & cordMask[i]), 0), foundSpot = m => m[3 * n + 12] ? "2 of 2" : "1 of 2";
  const cases = {
    spot: { ref: two, a: drop(two, spots), b: drop(two, left(two, 9)), row: ["Tumours found", foundSpot], end: "Mask A misses a whole second tumour. For the patient this can change the stage of the disease and the treatment. Mask B only trims a border." },
    cord: { ref: one, extra: cordMask, a: add(one, [[7, 11], [8, 11], [7, 12], [8, 12], [7, 13], [8, 13]]), b: add(one, [[5, 2], [6, 2], [7, 2], [8, 2], [9, 2], [10, 2]]), row: ["Pixels inside the spinal cord", inCord], end: "Both masks are too large by the same amount. If the mask guides radiation, mask A puts part of the spinal cord (gray) under the full dose." },
    tube: { ref: pipe, a: drop(pipe, [[tubeRow(7), 7], [tubeRow(7) + 1, 7], [tubeRow(8), 8], [tubeRow(8) + 1, 8]]), b: drop(pipe, [[tubeRow(3), 3], [tubeRow(6) + 1, 6], [tubeRow(10), 10], [tubeRow(13) + 1, 13]]), row: ["Connected pieces", m => pieces(m, n, n)], end: "In mask A the vessel is cut in two. A simulation of blood flow would see a blocked artery. Not even HD notices. Mask B is thinner in places, but blood gets through." },
  };
  demo("twins", {
    controls: [
      { type: "select", key: "k", label: "Case", options: [["spot", "a large and a small tumour"], ["cord", "a tumour near the spinal cord"], ["tube", "a blood vessel"]], value: "spot" },
      { type: "check", key: "all", label: "Show more than Dice", value: false },
    ],
    draw(v, out) {
      const q = cases[v.k], ma = maskMetrics(q.ref, q.a, n, n), mb = maskMetrics(q.ref, q.b, n, n);
      legend(out, [{ name: "correct", color: C.blue }, { name: "missed", color: C.red }, { name: "too much", color: C.orange }].concat(v.k === "cord" ? [{ name: "spinal cord", color: C.gray }] : []));
      const row = h("div", { class: "row" }, out);
      for (const [name, m] of [["Mask A", q.a], ["Mask B", q.b]]) { const d = h("div", {}, row); h("p", {}, d, `<b>${name}</b>`); maskGrid(d, q.ref, m, n, n, 20, name, undefined, q.extra); }
      const rows = [["Dice", ma.dice.toFixed(3), mb.dice.toFixed(3)]];
      if (v.all) rows.push(["Volume error", pct(ma.vol), pct(mb.vol)], ["Worst border error (HD, pixels)", ma.hd.toFixed(1), mb.hd.toFixed(1)], [q.row[0], q.row[1](q.a), q.row[1](q.b)]);
      numberTable(out, ["Measure", "Mask A", "Mask B"], rows);
      say(out, v.all ? `<b>${q.end}</b>` : `<b>Same Dice, ${ma.dice.toFixed(3)}.</b> Which mask would you accept, and why? Decide first, then tick the box.`);
      illus(out, "In each case, the two masks have exactly the same number of wrong pixels. Go through all three.");
    },
  });
}

// ---- 4. five annotators and their votes
demo("votes", {
  controls: [
    { type: "range", key: "blur", label: "How blurred is the border?", min: 0.5, max: 6, step: 0.5, value: 3 },
    { type: "range", key: "k", label: "Votes needed", min: 1, max: 5, step: 1, value: 3, fmt: v => v + " of 5" },
    { type: "button", key: "again", label: "Ask five other people" },
  ],
  draw(v, out) {
    const n = 96, r = rng(509 + v.again), base = [[2, 0.10, 0.7], [3, 0.08, 2.1], [5, 0.05, 4.0]], ang = [], rad = [];
    for (let i = 0; i < n * n; i++) { const y = Math.floor(i / n) - n / 2 + 0.5, x = i % n - n / 2 + 0.5; ang.push(Math.atan2(y, x)); rad.push(Math.hypot(x, y)); }
    const R0 = t => 22 * (1 + base.reduce((s, [m, a, p]) => s + a * Math.cos(m * t + p), 0));
    const truth = Float64Array.from({ length: n * n }, (_, i) => 0.2 + 0.6 / (1 + Math.exp((rad[i] - R0(ang[i])) / v.blur)) + 0.045 * r.normal());
    const people = [];
    for (let k = 0; k < 5; k++) { // each person has an own idea where a blurred border lies, and an own wobble
      const bias = r.normal(0, 1) * v.blur, w = [2, 3, 4, 6].map(m => [m, r.normal(0, 0.35) * v.blur + r.normal(0, 0.25), r() * 6.283]);
      people.push(Uint8Array.from({ length: n * n }, (_, i) => rad[i] <= R0(ang[i]) + bias + w.reduce((s, [m, a, p]) => s + a * Math.cos(m * ang[i] + p), 0) ? 1 : 0));
    }
    const votes = Array.from({ length: n * n }, (_, i) => people.reduce((s, m) => s + m[i], 0)), area = [1, 2, 3, 4, 5].map(k => votes.filter(x => x >= k).length);
    const cols = [[217, 0, 18], [90, 130, 255], [242, 168, 0], [190, 190, 190], [255, 255, 255]];
    const edge = m => { const s = new Uint8Array(n * n); for (const [y, x] of borderPixels(m, n, n)) s[y * n + x] = 1; return s; }, edges = people.map(edge), fused = Uint8Array.from(votes, x => x >= v.k ? 1 : 0), fusedEdge = edge(fused);
    images(out, [{ w: n, h: n, data: truth, lo: 0, hi: 1, size: 290, label: "The image with five outlines, one colour per person", rgb: i => { const k = edges.findIndex(e => e[i]); return k < 0 ? null : cols[k]; } },
      { w: n, h: n, data: votes, lo: 0, hi: 5, size: 290, label: `Votes per pixel (black 0, white 5). Red: the mask with at least ${v.k} ${v.k === 1 ? "vote" : "votes"}`, rgb: i => fusedEdge[i] ? cols[0] : null }]);
    const dice = (a, b) => { let t = 0, s = 0; for (let i = 0; i < a.length; i++) { t += a[i] & b[i]; s += a[i] + b[i]; } return 2 * t / s; }, pair = [];
    for (let a = 0; a < 5; a++) for (let b = a + 1; b < 5; b++) pair.push(dice(people[a], people[b]));
    const mean = pair.reduce((s, x) => s + x, 0) / pair.length;
    bars(out, { height: 190, label: "area by votes needed", groups: ["1 vote (anyone)", "2 votes", "3 (majority)", "4 votes", "5 (everyone)"], series: [{ name: "area", color: C.gray, values: area }], colorOf: g => g === v.k - 1 ? C.red : C.gray, ylabel: "pixels in the mask" });
    say(out, `<b>Two people agree with Dice ${mean.toFixed(2)} on average (worst pair ${Math.min(...pair).toFixed(2)}).</b> The area is ${area[4]} pixels if all five must agree and ${area[0]} if one vote is enough, a factor of ${area[4] ? (area[0] / area[4]).toFixed(1) : "more than 100"}. A model that agrees much better than this with one of them has learned that person's habits, not the lesion.`);
    illus(out, "Move the first slider: with a sharp border (0.5) the five nearly agree, and the voting rule hardly matters. With a blurred one, the rule decides how large the lesion is.");
  },
});
