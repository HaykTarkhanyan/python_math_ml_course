// Lesson 9 demos: a shortcut that breaks in the next hospital, a hidden subgroup, confounding by indication, a feedback loop.
// All numbers are made up. Everything is computed exactly (no simulation), so the hints can be checked by hand.
const Phi = z => { // normal distribution function (Abramowitz-Stegun 7.1.26, error below 2e-7)
  const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2), e = Math.exp(-z * z / 2);
  const v = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * e;
  return z >= 0 ? (1 + v) / 2 : (1 - v) / 2;
};
const illus = (out, text) => h("p", { class: "illus" }, out, "Illustrative numbers. " + (text || ""));

// Real sign: N(d,1) in the sick, N(0,1) in the healthy. Marker: matches the disease state with probability q ("link").
// The model weighs both as an ideal classifier would in the training hospital, where the link is a.
function markerAuc(d, weight, q) {
  let s = 0;
  for (const [s1, p1] of [[1, q], [-1, 1 - q]]) for (const [s0, p0] of [[1, 1 - q], [-1, q]]) s += p1 * p0 * Phi((d * d + weight * (s1 - s0)) / (d * Math.SQRT2));
  return s;
}

demo("shortcut", {
  controls: [
    { type: "range", key: "a", label: "Marker matches the disease in training", min: 50, max: 98, step: 1, value: 90, fmt: v => v + "%" },
    { type: "range", key: "b", label: "and in the new hospital", min: 5, max: 98, step: 1, value: 50, fmt: v => v + "%" },
    { type: "range", key: "d", label: "Strength of the real sign", min: 0.4, max: 2.4, step: 0.1, value: 1.2, fmt: v => v.toFixed(1) },
  ],
  draw(v, out) {
    const a = v.a / 100, b = v.b / 100, w = Math.log(a / (1 - a)), honest = Phi(v.d / Math.SQRT2), qs = Array.from({ length: 95 }, (_, i) => 0.04 + i * 0.01);
    const train = markerAuc(v.d, w, a), fresh = markerAuc(v.d, w, b);
    xy(out, { height: 270, xmin: 0.04, xmax: 0.98, ymin: 0, ymax: 1, xlabel: "how often the marker matches the disease in the test hospital", ylabel: "AUC", xfmt: x => pct(x), yfmt: y => y.toFixed(1),
      vlines: Math.abs(a - b) < 0.005 ? [{ x: a, color: C.fg, label: "both hospitals" }] : [{ x: a, color: C.muted, label: "training", dy: 150 }, { x: b, color: C.fg, label: "new hospital", dy: 170 }],
      hlines: [{ y: 0.5, label: "" }],
      series: [{ name: "model that uses the marker", color: C.red, points: qs.map(q => [q, markerAuc(v.d, w, q)]) }, { name: "model that never saw the marker", color: C.blue, points: qs.map(q => [q, honest]) }],
      marks: [{ x: a, y: train, color: C.red }, { x: b, y: fresh, color: C.red }] });
    bars(out, { height: 190, barMax: 70, groups: ["test set of the training hospital", "new hospital"], min: 0, max: 1.1, ticks: [0, 0.5, 1], fmt: x => x.toFixed(2), label: "AUC by hospital and model",
      series: [{ name: "model that uses the marker", color: C.red, values: [train, fresh] }, { name: "model that never saw the marker", color: C.blue, values: [honest, honest] }] });
    say(out, `<b>In the paper: ${train.toFixed(2)}. In the next hospital: ${fresh.toFixed(2)}${fresh < 0.495 ? ", worse than a coin" : ""}.</b> The model without the marker looks ${train > honest + 0.005 ? "weaker" : "the same"} in the paper and has ${honest.toFixed(2)} in both places.`);
    illus(out, "At 50% the marker means nothing in the new hospital, at 30% it points the wrong way. With the start values, the red model wins there only if the marker still matches in more than 66% of the patients.");
  },
});

function wilson(k, n) {
  const z = 1.96, p = k / n, m = 1 + z * z / n, c = (p + z * z / (2 * n)) / m, r = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / m;
  return [Math.max(0, c - r), Math.min(1, c + r)];
}

demo("subgroup", {
  controls: [
    { type: "range", key: "share", label: "Share of sick patients in the hidden group", min: 5, max: 50, step: 1, value: 20, fmt: v => v + "%" },
    { type: "range", key: "se", label: "Model finds, in the hidden group", min: 0, max: 95, step: 1, value: 50, fmt: v => v + "%" },
    { type: "range", key: "n", label: "Sick patients in the test set", min: 40, max: 1000, step: 20, value: 200 },
  ],
  draw(v, out) {
    const nh = Math.max(1, Math.round(v.n * v.share / 100)), ne = v.n - nh, ke = Math.round(0.95 * ne), kh = Math.round(nh * v.se / 100);
    const rows = [["all sick patients", ke + kh, v.n, C.gray], ["the easy majority", ke, ne, C.blue], ["the hidden group", kh, nh, C.red]];
    const W = 760, L = 150, R = 130, H = 158, X = p => L + p * (W - L - R), svg = mk("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": "sensitivity with 95% intervals" }, out);
    for (const t of [0, 0.25, 0.5, 0.75, 1]) { mk("line", { x1: X(t), x2: X(t), y1: 6, y2: 122, class: "grid" }, svg); mk("text", { x: X(t), y: 138, class: "tick", "text-anchor": "middle" }, svg, pct(t)); }
    mk("text", { x: X(0.5), y: 154, class: "lab", "text-anchor": "middle" }, svg, "sensitivity with its 95% interval");
    rows.forEach(([name, k, n, color], i) => {
      const y = 24 + i * 38, [lo, hi] = wilson(k, n);
      mk("text", { x: L - 12, y: y + 4, class: "lab", "text-anchor": "end" }, svg, name);
      mk("line", { x1: X(lo), x2: X(hi), y1: y, y2: y, style: `stroke:${color};stroke-width:4;stroke-linecap:round;opacity:.55` }, svg);
      mk("circle", { cx: X(k / n), cy: y, r: 7, style: `fill:${color}` }, svg);
      mk("text", { x: W - R + 14, y: y + 4, class: "val" }, svg, `${pct(k / n)} (${k} of ${n})`);
    });
    const [lo, hi] = wilson(kh, nh);
    say(out, `<b>The paper prints ${pct((ke + kh) / v.n)}.</b> In the hidden group it is ${pct(kh / nh)}, and with ${nh} patients there, the interval goes from ${pct(lo)} to ${pct(hi)}.`);
    illus(out, "The easy majority is found in 95% of the cases. Shrink the hidden group to 5%: even if the model misses every one of them, the total is still about 90%.");
  },
});

demo("indication", {
  controls: [
    { type: "range", key: "s", label: "Severe patients who get the drug", min: 50, max: 95, step: 1, value: 80, fmt: v => v + "% (mild: " + (100 - v) + "%)" },
    { type: "range", key: "rr", label: "True effect: deaths become", min: 0.4, max: 1.4, step: 0.01, value: 0.67, fmt: v => "x" + v.toFixed(2) },
    { type: "check", key: "coin", label: "a coin decides who gets the drug (trial)" },
  ],
  draw(v, out) {
    const s = v.coin ? 0.5 : v.s / 100, sev = 0.30, mild = 0.06; // half of the patients are severe
    const drug = (0.5 * s * sev + 0.5 * (1 - s) * mild) * v.rr / 0.5, none = (0.5 * (1 - s) * sev + 0.5 * s * mild) / 0.5; // both arms hold half of all patients
    const crude = drug / none;
    bars(out, { height: 260, groups: ["all patients together", "only severe patients", "only mild patients"], min: 0, max: Math.max(0.35, sev * v.rr * 1.1), fmt: x => pct(x, 1), tickFmt: x => pct(x), ylabel: "patients who die", label: "deaths with and without the drug",
      series: [{ name: "with the drug", color: C.red, values: [drug, sev * v.rr, mild * v.rr] }, { name: "without the drug", color: C.gray, values: [none, sev, mild] }] });
    const word = r => r > 1.02 ? "looks harmful" : r < 0.98 ? "looks helpful" : "looks useless";
    say(out, `<b>All together, the drug ${word(crude)}: ${crude.toFixed(2)} times the deaths.</b> Inside each group it is ${v.rr.toFixed(2)} times, which is the truth.`);
    illus(out, "Without treatment, 30% of the severe and 6% of the mild patients die. Move the first slider down: at 65% the good drug looks useless, below that it starts to look good. Then switch on the coin.");
  },
});

demo("feedback", {
  controls: [
    { type: "range", key: "e", label: "The treatment prevents", min: 0, max: 90, step: 5, value: 70, fmt: v => v + "% of events" },
    { type: "range", key: "t", label: "Doctors act from a risk of", min: 5, max: 60, step: 1, value: 20, fmt: v => v + "%" },
  ],
  draw(v, out) {
    // True untreated risk: logit(p) ~ N(-2, 1.2). The model is perfect: it reports exactly this risk.
    const zs = Array.from({ length: 161 }, (_, i) => -4 + i * 0.05), raw = zs.map(z => Math.exp(-z * z / 2)), W = raw.reduce((a, b) => a + b, 0), w = raw.map(x => x / W);
    const p = zs.map(z => 1 / (1 + Math.exp(-(-2 + 1.2 * z)))), t = v.t / 100, seen = p.map(q => q >= t ? q * (1 - v.e / 100) : q);
    const total = o => 1000 * o.reduce((a, q, i) => a + q * w[i], 0);
    const auc = o => { let c = 0, s = 0, P = 0, N = 0; o.forEach((q, i) => { const a = w[i] * q, b = w[i] * (1 - q); s += a * (c + b / 2); c += b; P += a; N += b; }); return s / (P * N); };
    const row = h("div", { class: "row" }, out), left = h("div", {}, row), right = h("div", {}, row);
    xy(left, { width: 400, height: 300, xmin: 0, xmax: 0.8, ymin: 0, ymax: 0.8, xlabel: "risk the model reports", ylabel: "share who had the event", xfmt: x => pct(x), yfmt: y => pct(y), xticks: [0, 0.2, 0.4, 0.6, 0.8], yticks: [0, 0.2, 0.4, 0.6, 0.8],
      series: [{ name: "before launch", color: C.gray, dash: true, points: p.map((q, i) => [q, p[i]]) }, { name: "after launch", color: C.red, points: p.map((q, i) => [q, seen[i]]) }] });
    bars(right, { width: 360, height: 300, groups: ["events per 1,000", "AUC x 100"], min: 0, max: 200, fmt: x => x.toFixed(0), label: "events and AUC before and after launch",
      series: [{ name: "before launch", color: C.gray, values: [total(p), 100 * auc(p)] }, { name: "after launch", color: C.red, values: [total(seen), 100 * auc(seen)] }] });
    say(out, `<b>${(total(p) - total(seen)).toFixed(0)} of 1,000 patients are spared the event. On paper, the AUC falls from ${auc(p).toFixed(2)} to ${auc(seen).toFixed(2)}</b>, and only ${pct(total(seen) / total(p))} of the predicted events happen.`);
    illus(out, "The model never changes and is perfect about the risk without treatment. Make the treatment better and watch the monitoring numbers get worse.");
  },
});
