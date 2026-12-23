// Lesson 7 demos. Toy models with made-up numbers; the formulas are in the comments.
const Phi = z => { // normal distribution function (Abramowitz-Stegun 7.1.26, error below 2e-7)
  const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2), e = Math.exp(-z * z / 2);
  const v = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * e;
  return z >= 0 ? (1 + v) / 2 : (1 - v) / 2;
};
const illus = (out, text) => h("p", { class: "illus" }, out, "Illustrative numbers. " + (text || ""));

// ---------------------------------------------------------------- contrastive learning on a circle
// 9 patients, 3 diseases. Every patient has an image and a report, each one a point on a circle (an angle).
// Gradient descent on the symmetric InfoNCE loss, temperature 0.3. "known" is the share of same-disease pairs that we recognise
// and therefore no longer push apart; 0 is the standard loss.
const DISEASE = [0, 0, 0, 1, 1, 1, 2, 2, 2];
function contrast(known, steps, seed) {
  const n = 9, T = 0.3, r = rng(seed), base = DISEASE.map(d => (90 + 120 * d) * Math.PI / 180 + r.normal(0, 0.32));
  const a = base.map(x => x + r.normal(0, 0.12)), b = base.map(x => x + r.normal(0, 0.12)), start = a.slice();
  const same = (i, j) => DISEASE[i] === DISEASE[j];
  const luck = Array.from({ length: 81 }, () => r());
  const used = (i, j) => i === j || !same(i, j) || luck[9 * Math.max(i, j) + Math.min(i, j)] >= known;
  for (let s = 0; s < steps; s++) {
    const ga = new Float64Array(n), gb = new Float64Array(n);
    for (const [u, v, gu, gv] of [[a, b, ga, gb], [b, a, gb, ga]]) for (let i = 0; i < n; i++) {
      const e = v.map((x, j) => used(i, j) ? Math.exp(Math.cos(u[i] - x) / T) : 0), sum = e.reduce((p, q) => p + q, 0);
      for (let j = 0; j < n; j++) { const k = (e[j] / sum - (i === j ? 1 : 0)) / T, d = Math.sin(u[i] - v[j]); gu[i] -= k * d; gv[j] += k * d; }
    }
    for (let i = 0; i < n; i++) { a[i] -= 0.02 * ga[i]; b[i] -= 0.02 * gb[i]; }
  }
  return { start, a, b };
}
function spread(p) { // mean angle in degrees between patients with the same and with a different disease
  let s = 0, sn = 0, d = 0, dn = 0;
  for (let i = 0; i < 9; i++) for (let j = 0; j < i; j++) {
    const g = Math.acos(clamp(Math.cos(p[i] - p[j]), -1, 1)) * 180 / Math.PI;
    if (DISEASE[i] === DISEASE[j]) { s += g; sn++; } else { d += g; dn++; }
  }
  return [s / sn, d / dn];
}
demo("pairs", {
  controls: [
    { type: "range", key: "known", label: "Same-disease pairs that we recognise and stop pushing", min: 0, max: 100, step: 10, value: 0, fmt: x => x + "%" },
    { type: "range", key: "steps", label: "Training steps", min: 0, max: 300, step: 10, value: 150 },
    { type: "button", key: "again", label: "New start" },
  ],
  draw(v, out) {
    const { start, a, b } = contrast(v.known / 100, v.steps, 509 + v.again), col = [C.red, C.blue, C.orange], names = ["pneumonia", "fluid around the lung", "no finding"];
    legend(out, names.map((name, i) => ({ name, color: col[i] })));
    const row = h("div", { class: "row" }, out);
    const ring = (parent, title, img, rep) => {
      const svg = mk("svg", { viewBox: "0 0 300 290", class: "chart", role: "img", "aria-label": title }, h("div", {}, parent)), cx = 150, cy = 152, R = 108;
      mk("text", { x: cx, y: 16, class: "lab", "text-anchor": "middle" }, svg, title);
      mk("circle", { cx, cy, r: R, fill: "none", style: "stroke:var(--border);stroke-width:1.5" }, svg);
      const at = (t, q) => [cx + q * Math.cos(t), cy - q * Math.sin(t)];
      img.forEach((t, i) => {
        const [x, y] = at(t, R), [x2, y2] = at(rep[i], R - 20);
        mk("line", { x1: x, y1: y, x2, y2, style: `stroke:${col[DISEASE[i]]};stroke-width:1.4;opacity:.6` }, svg);
        mk("rect", { x: x2 - 4.5, y: y2 - 4.5, width: 9, height: 9, style: `fill:var(--card);stroke:${col[DISEASE[i]]};stroke-width:2` }, svg);
        tip(mk("circle", { cx: x, cy: y, r: 7.5, style: `fill:${col[DISEASE[i]]};opacity:.85` }, svg), `patient ${i + 1}: ${names[DISEASE[i]]}`);
      });
    };
    const zero = contrast(0, 0, 509 + v.again);
    ring(row, "before training", zero.a, zero.b);
    ring(row, `after ${v.steps} steps`, a, b);
    const s0 = spread(start), s1 = spread(a);
    bars(out, { height: 190, groups: ["two patients with the same disease", "two patients with different diseases"], fmt: x => x.toFixed(0) + "\u00b0", max: 145, barMax: 90, label: "mean angle between patients",
      series: [{ name: "mean angle before", color: C.gray, values: s0 }, { name: "mean angle after training", color: C.blue, values: s1 }] });
    say(out, v.steps === 0 ? "<b>Not trained yet.</b> The three diseases already form loose groups." : s1[0] > s0[0] * 1.15
      ? `<b>Patients with the same disease were pushed apart: from ${s0[0].toFixed(0)} to ${s1[0].toFixed(0)} degrees.</b> The loss was told that they are different.`
      : `<b>Patients with the same disease are ${s1[0].toFixed(0)} degrees apart</b> (${s0[0].toFixed(0)} before), and the groups stay separate.`);
    illus(out, "Dots are images, squares are reports, a line joins the two of one patient. Move the first slider to 100% and the three diseases become three tight groups. But to recognise the pairs, somebody or something has to know who shares a disease.");
  },
});

// ---------------------------------------------------------------- label-efficiency curves
// Two classes, unit noise, squared distance D2 between them (best possible AUC 0.95). A classifier built from n labels
// uses the difference of the two class means; its AUC is Phi(sqrt(E/2)) with E = S^2 / (S + 4p/n), S = usable signal, p = features.
// From scratch: all signal, 3000 features. Frozen: a share of the signal, 30 features. Fine-tuned: the frozen part plus the rest,
// where the new part gets the square root of its ideal weight (it is trusted a little too early, as in practice).
const D2 = 2 * 1.6449 ** 2, P_ALL = 3000, P_FROZEN = 30;
const curves = {
  scratch: n => Phi(Math.sqrt(D2 * D2 / (D2 + 4 * P_ALL / n) / 2)),
  frozen: (n, share) => { const s = share * D2; return Phi(Math.sqrt(s * s / (s + 4 * P_FROZEN / n) / 2)); },
  tuned: (n, share) => {
    const s = share * D2, q = D2 - s, noise = 4 * (P_ALL - P_FROZEN) / n, w = q > 0 ? Math.sqrt(q / (q + noise)) : 0;
    return Phi(Math.sqrt((s + w * q) ** 2 / (s + 4 * P_FROZEN / n + w * w * (q + noise)) / 2));
  },
};
demo("labels", {
  controls: [
    { type: "range", key: "x", label: "Labelled scans", min: 1.4, max: 5, step: 0.1, value: 2, fmt: x => String(+Math.pow(10, x).toPrecision(2)) },
    { type: "range", key: "share", label: "Disease signal that the pretrained features kept", min: 10, max: 100, step: 5, value: 60, fmt: v => v + "%" },
  ],
  draw(v, out) {
    const xs = Array.from({ length: 73 }, (_, i) => 1.4 + i * 0.05), share = v.share / 100, n = Math.pow(10, v.x);
    const f = [["frozen features + linear probe", C.red, m => curves.frozen(m, share)], ["fine-tuned", C.blue, m => curves.tuned(m, share)], ["trained from scratch", C.orange, curves.scratch]];
    xy(out, { height: 320, right: 34, xmin: 1.4, xmax: 5, ymin: 0.5, ymax: 1, xlabel: "labelled scans (each step to the right is ten times more)", ylabel: "AUC", xticks: [2, 3, 4, 5], xfmt: x => Math.round(Math.pow(10, x)).toLocaleString("en-US"), yfmt: y => y.toFixed(2),
      vlines: [{ x: v.x, color: C.fg, label: "you are here" }], hlines: [{ y: 0.95, label: "best possible" }],
      series: f.map(([name, color, g]) => ({ name, color, points: xs.map(x => [x, g(Math.pow(10, x))]) })), marks: f.map(([, color, g]) => ({ x: v.x, y: g(n), color })) });
    const now = f.map(([name, , g]) => [name, g(n)]).sort((p, q) => q[1] - p[1]);
    say(out, `<b>With about ${+n.toPrecision(2)} labels: ${now.map(([name, y]) => `${name} ${y.toFixed(2)}`).join(", ")}.</b>`);
    illus(out, "With 60% of the signal kept, the frozen features win up to about 1,200 labels, then fine-tuning passes them. Now set the second slider to 15%: the frozen curve goes flat at 0.74, and no number of labels can lift it.");
  },
});

// ---------------------------------------------------------------- a lesion in the average of all patches
// The scan covers 320 mm in each direction. Every patch gives one number: noise (SD 1) plus contrast times the covered share of the patch.
// Average pooling: AUC = Phi(shift / (SD sqrt 2)), SD^2 = 1/N + 0.03^2 (people differ). Strongest patch: integral of F0 dF1.
// Told where to look: the average of the k lesion patches only.
function lesion(mm, contrastValue, patch, dims) {
  const N = Math.round(320 / patch) ** dims, size = dims === 3 ? Math.PI * mm ** 3 / 6 : Math.PI * mm * mm / 4, cover = size / patch ** dims;
  const k = cover < 1 ? 1 : Math.round(cover), shift = contrastValue * Math.min(1, cover);
  const mean = Phi(contrastValue * cover / N / Math.sqrt(1 / N + 0.0009) / Math.SQRT2), F = x => Math.max(Phi(x), 1e-300);
  let max = 0, prev = 0;
  for (let x = -2; x <= 14; x += 0.02) {
    const g0 = Math.pow(F(x), N), g1 = Math.pow(F(x), N - k) * Math.pow(F(x - shift), k);
    max += Math.pow(F(x - 0.01), N) * (g1 - prev); prev = g1;
  }
  return { N, cover, k, mean, max: Math.max(0.5, max), told: Phi(shift * Math.sqrt(k) / Math.SQRT2) };
}
demo("dilute", {
  controls: [
    { type: "range", key: "mm", label: "Lesion diameter", min: 4, max: 140, step: 2, value: 20, fmt: v => v + " mm" },
    { type: "range", key: "c", label: "Contrast to its surroundings", min: 0.5, max: 6, step: 0.5, value: 4, fmt: v => v + " x noise" },
    { type: "select", key: "patch", label: "Patch size", options: [["8", "8 mm"], ["16", "16 mm"], ["32", "32 mm"]], value: "16" },
    { type: "select", key: "dims", label: "Input", options: [["2", "one slice"], ["3", "whole 3D scan"]], value: "3" },
  ],
  draw(v, out) {
    const patch = +v.patch, L = lesion(v.mm, v.c, patch, +v.dims), n = 160, m = 320 / patch, r = rng(509), px = new Float64Array(n * n), map = new Float64Array(m * m);
    const cx = (Math.floor(206 / patch) + 0.5) * patch, cy = (Math.floor(125 / patch) + 0.5) * patch; // lesion in the middle of a patch
    const inside = (x, y) => (x - cx) ** 2 + (y - cy) ** 2 <= (v.mm / 2) ** 2;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const x = 2 * j + 1, y = 2 * i + 1, body = ((x - 160) / 142) ** 2 + ((y - 160) / 112) ** 2 <= 1;
      px[i * n + j] = body ? 0.4 + 0.055 * r.normal() + (inside(x, y) ? 0.055 * v.c : 0) : 0.05;
    }
    for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) {
      let hit = 0;
      for (let p = 0; p < 8; p++) for (let q = 0; q < 8; q++) hit += inside((j + (q + 0.5) / 8) * patch, (i + (p + 0.5) / 8) * patch);
      map[i * m + j] = r.normal() + v.c * hit / 64;
    }
    images(out, [{ w: n, h: n, data: px, lo: 0, hi: 0.85, label: "One slice through the lesion", size: 260 }, { w: m, h: m, data: map, lo: -3, hi: 6, label: `What each ${patch} mm patch of this slice reports`, size: 260 }]);
    const fmt = x => x.toFixed(2);
    hbars(out, { labelWidth: 300, min: 0.5, max: 1, fmt, label: "AUC for finding the lesion by three ways to read the patches", items: [
      { name: "average of all patches", value: L.mean, color: C.red }, { name: "strongest patch only", value: L.max, color: C.blue }, { name: "somebody says where to look", value: L.told, color: C.orange }] });
    const share = L.cover / L.N;
    say(out, `<b>The lesion fills ${L.cover < 1 ? pct(L.cover) + " of one patch" : "about " + L.k + (L.k === 1 ? " patch" : " patches")} out of ${L.N.toLocaleString("en-US")}.</b> In the average, its signal is multiplied by ${share < 1e-4 ? (share * 1e6).toFixed(1) + " millionths" : pct(share, 2)}.`);
    illus(out, "Bars show the AUC for \"is there a lesion?\", 0.50 is guessing. Start values: a clear 20 mm nodule is invisible in the average. Then try 8 mm patches, or make it a large, faint shadow of 120 mm with contrast 1: now the average beats the strongest patch.");
  },
});
