// Lesson 12 demos. All pictures and numbers are made up; every model is a known formula, so we know what it uses.
const note = (out, text) => h("p", { class: "illus" }, out, "Illustrative numbers. " + text);

// Mean over a (2r+1) x (2r+1) window of an n x n image, clipped at the border.
function boxMean(d, n, r) {
  const I = new Float64Array((n + 1) * (n + 1)), o = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) I[(i + 1) * (n + 1) + j + 1] = d[i * n + j] + I[i * (n + 1) + j + 1] + I[(i + 1) * (n + 1) + j] - I[i * (n + 1) + j];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const a = Math.max(0, i - r), b = Math.min(n, i + r + 1), c = Math.max(0, j - r), e = Math.min(n, j + r + 1);
    o[i * n + j] = (I[b * (n + 1) + e] - I[a * (n + 1) + e] - I[b * (n + 1) + c] + I[a * (n + 1) + c]) / ((b - a) * (e - c));
  }
  return o;
}

const SLICE = (() => { // one made-up organ slice with and without a spot of disease
  const n = 64, r = rng(509), noise = boxMean(Float64Array.from({ length: n * n }, () => r.normal()), n, 2);
  const healthy = new Float64Array(n * n), spot = new Uint8Array(n * n), inner = new Uint8Array(n * n);
  const vessels = [[20, 22, 2], [44, 24, 2.4], [36, 50, 1.8], [16, 40, 1.7]];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const k = i * n + j, e = ((i - 32) / 28) ** 2 + ((j - 32) / 25) ** 2;
    if (e > 1) continue;
    healthy[k] = 0.5 + 0.16 * noise[k];
    for (const [a, b, s] of vessels) if ((i - a) ** 2 + (j - b) ** 2 <= s * s) healthy[k] = 0.72;
    if (e < 0.5) inner[k] = 1;
    if ((i - 38) ** 2 / 30 + (j - 37) ** 2 / 22 <= 1) spot[k] = 1;
  }
  const sick = { dark: healthy.slice(), bright: healthy.slice() };
  for (let k = 0; k < n * n; k++) if (spot[k]) { sick.dark[k] = 0.06 + 0.05 * Math.abs(noise[k]); sick.bright[k] = 0.95 + 0.05 * noise[k]; }
  return { n, healthy, spot, inner, sick };
})();

// The model: "is there a spot that differs from its surroundings?" (soft maximum over all places inside the organ).
// contrast() is linear in the image, so along a straight path it only has to be computed at both ends.
const SOFT = 0.04;
function contrast(d, sign) {
  const A = boxMean(d, SLICE.n, 4), B = boxMean(d, SLICE.n, 9);
  return B.map((v, k) => sign * (v - A[k]));
}
function soften(q, w) { // soft maximum of q inside the organ; w receives the weight of every place
  let sum = 0, count = 0;
  for (let k = 0; k < q.length; k++) if (SLICE.inner[k]) { w[k] = Math.exp(q[k] / SOFT); sum += w[k]; count++; }
  for (let k = 0; k < q.length; k++) w[k] /= sum;
  return SOFT * Math.log(sum / count);
}

function integratedGradients(x, b, sign, steps = 40) {
  const m = x.length, qx = contrast(x, sign), qb = contrast(b, sign), w = new Float64Array(m), avg = new Float64Array(m), q = new Float64Array(m);
  for (let s = 0; s < steps; s++) {
    const a = (s + 0.5) / steps;
    for (let k = 0; k < m; k++) q[k] = qb[k] + a * (qx[k] - qb[k]);
    soften(q, w);
    for (let k = 0; k < m; k++) avg[k] += w[k] / steps;
  }
  const g = contrast(avg, sign); // the organ's places are far from the border, so the averaging is its own transpose
  return { ig: g.map((v, k) => v * (x[k] - b[k])), gap: soften(qx, w) - soften(qb, w) };
}

function absentCase(kind, base) {
  const { n, healthy, spot, sick } = SLICE, x = sick[kind], sign = kind === "dark" ? 1 : -1;
  const mean = x.reduce((s, v) => s + v, 0) / x.length;
  const b = { black: () => x.map(() => 0), white: () => x.map(() => 1), mean: () => x.map(() => mean), blur: () => boxMean(boxMean(x, n, 8), n, 8), healthy: () => healthy }[base]();
  const { ig, gap } = integratedGradients(x, b, sign);
  let all = 0, inside = 0, net = 0;
  ig.forEach((v, k) => { all += Math.abs(v); net += v; if (spot[k]) inside += Math.abs(v); });
  return { x, b, ig, share: inside / all, net, gap };
}

demo("absent", {
  controls: [
    { type: "select", key: "base", label: "Compare the patient with", options: [["black", "a black image"], ["white", "a white image"], ["mean", "a flat gray image"], ["blur", "a blurred copy"], ["healthy", "the same patient, healthy"]], value: "black" },
    { type: "select", key: "kind", label: "The disease is", options: [["dark", "a dark hole"], ["bright", "a bright spot"]], value: "dark" },
  ],
  draw(v, out) {
    const r = absentCase(v.kind, v.base), top = r.ig.map(Math.abs).sort()[Math.floor(r.ig.length * 0.995)];
    const paint = i => { // red raises the score, blue lowers it
      const a = clamp(Math.abs(r.ig[i]) / top, 0, 1), c = r.ig[i] > 0 ? [217, 0, 18] : [0, 51, 160];
      return c.map(q => Math.round(245 + (q - 245) * a));
    };
    images(out, [{ w: 64, h: 64, data: r.x, lo: 0, hi: 1, size: 200, label: "The patient" }, { w: 64, h: 64, data: r.b, lo: 0, hi: 1, size: 200, label: "What counts as 'nothing'" }, { w: 64, h: 64, data: r.ig, lo: 0, hi: 1, size: 200, rgb: paint, label: "Where the score comes from" }]);
    legend(out, [{ name: "raises the disease score", color: "#D90012" }, { name: "lowers it", color: "#0033A0" }]);
    say(out, `<b>${pct(r.share)} of the attribution lies on the diseased spot</b> (which covers ${pct(SLICE.spot.reduce((s, q) => s + q, 0) / 4096, 1)} of the image). The model and the patient never change, only the comparison.`);
    note(out, "The model asks one thing: is there a spot that differs from its surroundings? So the red ring around the hole is no mistake, the model does use it. But with a black baseline the hole itself is almost silent, or even blue. Compare black with white. Then switch to the bright spot and compare them again: now black works and white fails.");
  },
});

// Three diagnoses, two features. The model knows the true distributions, so its probabilities are perfectly calibrated.
function conformalCase(rare, promise, perClass, n = 6000) {
  const r = rng(509), mu = [0, 1, 2].map(c => [1.25 * Math.cos(2 * Math.PI * c / 3), 1.25 * Math.sin(2 * Math.PI * c / 3)]);
  const prior = [0.6 * (1 - rare), 0.4 * (1 - rare), rare];
  const draw = () => {
    const u = r(), y = u < prior[0] ? 0 : u < prior[0] + prior[1] ? 1 : 2, x = [mu[y][0] + r.normal(), mu[y][1] + r.normal()];
    const e = mu.map((m, c) => prior[c] * Math.exp(x[0] * m[0] + x[1] * m[1])), s = e[0] + e[1] + e[2];
    return { y, p: e.map(q => q / s) };
  };
  const cut = scores => { // the k-th smallest score, k = ceil((n + 1) * promise); "everything" if there are too few patients
    const s = Float64Array.from(scores).sort(), k = Math.ceil((s.length + 1) * promise - 1e-9);
    return k > s.length ? Infinity : s[k - 1];
  };
  const cal = Array.from({ length: n }, draw), test = Array.from({ length: n }, draw), score = q => 1 - q.p[q.y];
  const all = cut(cal.map(score)), q = [0, 1, 2].map(c => perClass ? cut(cal.filter(z => z.y === c).map(score)) : all);
  const kept = [0, 0, 0], total = [0, 0, 0], size = [0, 0, 0];
  for (const z of test) {
    total[z.y]++;
    if (1 - z.p[z.y] <= q[z.y]) kept[z.y]++;
    size[z.y] += z.p.filter((p, c) => 1 - p <= q[c]).length;
  }
  const sum = a => a[0] + a[1] + a[2];
  return { cover: [sum(kept) / n].concat(kept.map((k, c) => k / total[c])), size: [sum(size) / n].concat(size.map((k, c) => k / total[c])) };
}

demo("conformal", {
  controls: [
    { type: "range", key: "promise", label: "Promise", min: 80, max: 98, step: 1, value: 90, fmt: v => v + "%" },
    { type: "range", key: "rare", label: "Patients with the rare disease", min: 2, max: 33, step: 1, value: 5, fmt: v => v + "%" },
    { type: "check", key: "per", label: "A separate threshold for each diagnosis", value: false },
  ],
  draw(v, out) {
    const r = conformalCase(v.rare / 100, v.promise / 100, v.per), groups = ["everyone", "common disease A", "common disease B", "rare disease C"];
    const row = h("div", { class: "row" }, out), a = h("div", {}, row), b = h("div", {}, row), colorOf = g => [C.gray, C.blue, C.blue, C.red][g], short2 = ["everyone", "A", "B", "C (rare)"];
    h("p", {}, a, "<b>How often is the true diagnosis in the set?</b>");
    bars(a, { width: 420, height: 230, groups: short2, series: [{ name: "covered", color: C.blue, values: r.cover }], colorOf, min: 0, max: 1.12, ticks: [0, 0.5, 1], fmt: q => pct(q), label: "coverage by disease" });
    h("p", {}, b, "<b>How many diagnoses are in the set?</b>");
    bars(b, { width: 420, height: 230, groups: short2, series: [{ name: "diagnoses per patient", color: C.blue, values: r.size }], colorOf, min: 0, max: 3.3, ticks: [0, 1, 2, 3], fmt: q => q.toFixed(2), tickFmt: q => String(q), label: "set size by disease" });
    say(out, `<b>Promised: ${v.promise}%. Kept on average: ${pct(r.cover[0])}. For the ${groups[3]}: ${pct(r.cover[3])}.</b> ${v.per ? "Every group now gets the promise. The price is a longer list." : r.cover[3] < v.promise / 100 - 0.05 ? "The promise is true, and the rare patients pay for it." : "With so many of them, they are hardly worse off."}`);
    note(out, "The model's probabilities are perfectly calibrated here, so the gap is not an error of the model. Raise the share of the rare disease to 33%, or tick the box.");
  },
});

// Risk-coverage: all models are wrong for 15% of the patients. "sure" is the share of these errors made with high confidence.
const upper = z => { // 1 - Phi(z), Abramowitz-Stegun 7.1.26
  const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2), v = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z / 2) / 2;
  return z >= 0 ? v : 1 - v;
};
function riskCurve(sure, err = 0.15) {
  const pts = [];
  for (let t = 6; t >= -5; t -= 0.05) { // threshold on confidence: right N(1.8,1), unsure errors N(0,1), sure errors N(3,0.6)
    const good = (1 - err) * upper(t - 1.8), bad = err * ((1 - sure) * upper(t) + sure * upper((t - 3) / 0.6)), c = good + bad;
    if (c > 0.02) pts.push([c, bad / c]);
  }
  return pts;
}
const riskAt = (pts, c) => { const i = pts.findIndex(p => p[0] >= c); return i < 0 ? pts[pts.length - 1][1] : i === 0 ? pts[0][1] : pts[i - 1][1] + (c - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0]) * (pts[i][1] - pts[i - 1][1]); };

demo("silence", {
  controls: [
    { type: "range", key: "c", label: "The model answers", min: 5, max: 100, step: 5, value: 50, fmt: v => v + "% of the patients" },
    { type: "range", key: "sure", label: "Errors made with full confidence", min: 0, max: 60, step: 5, value: 30, fmt: v => v + "% of all errors" },
  ],
  draw(v, out) {
    const err = 0.15, pts = riskCurve(v.sure / 100), honest = riskCurve(0), c = v.c / 100, now = riskAt(pts, c);
    const ideal = Array.from({ length: 50 }, (_, i) => 0.02 + i * 0.02).map(q => [q, Math.max(0, (q - (1 - err)) / q)]);
    xy(out, { height: 300, xmin: 0, xmax: 1, ymin: 0, ymax: 0.35, xlabel: "coverage: share of patients who get an answer", ylabel: "wrong among the answers", xfmt: q => pct(q), yfmt: q => pct(q), right: 34,
      hlines: [{ y: err, label: "", color: C.muted }],
      series: [{ name: "this model", color: C.red, points: pts }, { name: "same error rate, but unsure when wrong", color: C.blue, points: honest }, { name: "perfect silence", color: C.gray, dash: true, points: ideal }],
      marks: [{ x: c, y: now, color: C.fg }] });
    const verdict = now > err + 0.0005 ? "That is worse than answering everybody." : now > err * 0.75 ? "Silence helps little." : "Silence helps.";
    say(out, `<b>It answers ${v.c}% of the patients, and ${pct(now, 1)} of these answers are wrong.</b> If it answered everybody, it would be 15%. ${verdict}`);
    note(out, "The dashed horizontal line is a model that is silent at random. All curves meet it on the right, because all models have the same accuracy. Set the first slider to 20% and move the second: from 30% on, the patients with the most confident answers are in more danger than the average patient.");
  },
});
