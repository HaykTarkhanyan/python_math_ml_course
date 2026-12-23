// Lesson 8 demos. Made-up patients; the model behind each demo is described in the comments.
const Phi = z => { // normal distribution function (Abramowitz-Stegun 7.1.26, error below 2e-7)
  const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2), e = Math.exp(-z * z / 2);
  const v = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * e;
  return z >= 0 ? (1 + v) / 2 : (1 - v) / 2;
};
const expit = x => 1 / (1 + Math.exp(-x));
const illus = (out, text) => h("p", { class: "illus" }, out, "Illustrative numbers. " + (text || ""));
const average = a => a.reduce((s, x) => s + x, 0) / a.length;
function aucOf(score, sick) { // ties count half
  const m = score.map((s, i) => [s, sick[i] ? 1 : 0]).sort((a, b) => a[0] - b[0]);
  let below = 0, sum = 0, n1 = 0;
  for (let i = 0; i < m.length;) {
    let j = i, pos = 0, neg = 0;
    while (j < m.length && m[j][0] === m[i][0]) { if (m[j][1]) pos++; else neg++; j++; }
    sum += pos * (below + neg / 2); below += neg; n1 += pos; i = j;
  }
  return sum / (n1 * below);
}

// ---------------------------------------------------------------- a treatment that gives the answer away
// Vital signs at hour t are one number x: N(d, 1) for patients who will get sepsis, d = 0.4 + 0.025 t, and N(0, 1) for the others.
// Doctors start antibiotics at N(m, 3) hours for the later sepsis patients; 12% of the others get them at some hour between 0 and 30.
// The best score is d x plus the log likelihood ratio of "antibiotics yes/no". Its AUC is exact: a sum over the four yes/no pairs.
function leakAuc(t, m, withOrders) {
  const d = 0.4 + 0.025 * t, p1 = clamp(Phi((t - m) / 3), 0.001, 0.999), p0 = clamp(0.12 * t / 30, 0.0005, 0.999);
  if (!withOrders) return Phi(d / Math.SQRT2);
  const yes = Math.log(p1 / p0), no = Math.log((1 - p1) / (1 - p0)), win = (a, b) => Phi((d * d + a - b) / (d * Math.SQRT2));
  return p1 * p0 * win(yes, yes) + p1 * (1 - p0) * win(yes, no) + (1 - p1) * p0 * win(no, yes) + (1 - p1) * (1 - p0) * win(no, no);
}
demo("leak", {
  controls: [
    { type: "range", key: "t", label: "Prediction time", min: 0, max: 24, step: 1, value: 5, fmt: x => "hour " + x },
    { type: "range", key: "m", label: "Doctors usually start antibiotics at", min: 6, max: 18, step: 1, value: 10, fmt: x => "hour " + x },
  ],
  draw(v, out) {
    const ev = [[0, "admission", C.blue], [v.m - 4, "fever measured", C.blue], [v.m - 1, "blood culture ordered", C.red], [v.m, "antibiotics started", C.red], [v.m + 4, "definition of sepsis fulfilled (the label)", C.fg], [24.6, "billing code \"sepsis\", written at discharge on day 6", C.red]];
    legend(out, [{ name: "about the patient", color: C.blue }, { name: "somebody already suspects it", color: C.red }, { name: "the label", color: C.fg }]);
    const W = 760, H = 170, X = t => 62 + t / 24 * (W - 62 - 18), svg = mk("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": "events of one patient over time" }, out);
    mk("rect", { x: X(0), y: 6, width: Math.max(1, X(v.t) - X(0)), height: H - 12, style: "fill:var(--c2);opacity:.09" }, svg);
    ev.forEach(([t, name, color], i) => {
      const y = 20 + i * 25, x = Math.min(X(t), W - 12), known = t <= v.t, right = x > W * 0.55;
      mk("line", { x1: X(0), x2: W - 18, y1: y, y2: y, class: "grid" }, svg);
      mk("circle", { cx: x, cy: y, r: 6, style: `fill:${known ? color : "var(--card)"};stroke:${color};stroke-width:2` }, svg);
      mk("text", { x: x + (right ? -12 : 12), y: y + 4.5, class: known ? "mark" : "lab", "text-anchor": right ? "end" : "start" }, svg, name);
    });
    mk("line", { x1: X(v.t), x2: X(v.t), y1: 4, y2: H - 4, style: "stroke:var(--fg);stroke-width:1.8" }, svg);
    const ts = Array.from({ length: 25 }, (_, i) => i), all = ts.map(t => [t, leakAuc(t, v.m, true)]), clean = ts.map(t => [t, leakAuc(t, v.m, false)]);
    xy(out, { height: 230, xmin: 0, xmax: 24, ymin: 0.5, ymax: 1, xticks: [0, 4, 8, 12, 16, 20, 24], xlabel: "prediction time (hours after admission)", ylabel: "AUC", yfmt: y => y.toFixed(1), vlines: [{ x: v.t, color: C.fg }],
      series: [{ name: "model sees vital signs and orders", color: C.red, points: all }, { name: "model sees vital signs only", color: C.blue, points: clean }] });
    const treated = Phi((v.t - v.m) / 3);
    say(out, `<b>At hour ${v.t}, ${pct(treated)} of the later sepsis patients already get antibiotics. AUC with orders ${all[v.t][1].toFixed(2)}, without ${clean[v.t][1].toFixed(2)}.</b> ${treated > 0.5 ? "The red model mostly reads what the doctors already know." : treated > 0.1 ? "A part of the gain is the doctors' own suspicion." : "Almost nobody has acted yet, and the task is hard."}`);
    illus(out, "One patient above, all patients below. Filled dots are known at the prediction time. Move it from hour 5 to hour 15: the AUC with orders climbs from 0.65 to 0.97, and at the same time the alarm becomes useless.");
  },
});

// ---------------------------------------------------------------- a value that is measured when somebody is worried
// Illness z ~ N(0,1). Lab value exp(0.3 + 0.45 z). Tested with probability expit(a + b z), a chosen so that the wanted share is tested.
// Death with probability expit(-3 + 1.3 z).
const WORRY = (() => {
  const r = rng(509), n = 3000, z = [], value = [], u = [], dead = [];
  for (let i = 0; i < n; i++) { const q = r.normal(); z.push(q); value.push(Math.exp(0.3 + 0.45 * q)); u.push(r()); dead.push(r() < expit(-3 + 1.3 * q)); }
  return { n, z, value, u, dead };
})();
function worry(b, share) {
  const { n, z, value, u, dead } = WORRY;
  let lo = -30, hi = 30;
  const some = z.filter((_, i) => i % 6 === 0);
  for (let k = 0; k < 24; k++) { const a = (lo + hi) / 2; if (average(some.map(q => expit(a + b * q))) < share) lo = a; else hi = a; }
  const tested = z.map((q, i) => share >= 1 || u[i] < expit(lo + b * q)), seen = value.filter((_, i) => tested[i]), m = average(seen);
  return { tested, seen, truth: average(value), m, normal: average(value.map((x, i) => tested[i] ? x : 1.2)), flag: aucOf(tested.map(Number), dead),
    filled: aucOf(value.map((x, i) => tested[i] ? x : m), dead) };
}
demo("worry", {
  controls: [
    { type: "range", key: "b", label: "How much worry decides who is tested", min: 0, max: 3, step: 0.5, value: 2, fmt: x => x === 0 ? "not at all" : "x" + x },
    { type: "range", key: "share", label: "Patients tested", min: 10, max: 100, step: 10, value: 30, fmt: x => x + "%" },
  ],
  draw(v, out) {
    const w = worry(v.b, v.share / 100), hist = q => { const k = Array(24).fill(0); q.forEach(x => k[clamp(Math.floor(x / 0.25), 0, 23)]++); return k.map((c, i) => [i * 0.25, c]).concat([[6, 0]]); };
    const all = hist(WORRY.value), some = hist(w.seen);
    xy(out, { height: 220, xmin: 0, xmax: 6, ymin: 0, ymax: Math.max(...all.map(p => p[1])) * 1.08, xlabel: "lab value", ylabel: "patients",
      series: [{ name: "all 3,000 patients (nobody ever sees this)", color: C.gray, step: true, points: all }, { name: "tested patients (this is your data)", color: C.red, step: true, points: some }] });
    hbars(out, { labelWidth: 280, min: 0, max: 3, fmt: x => x.toFixed(2), label: "average lab value by method", items: [
      { name: "true average of all patients", value: w.truth, color: C.gray }, { name: "average of the tested", value: w.m, color: C.red },
      { name: "gaps filled with that average", value: w.m, color: C.blue }, { name: "gaps filled with a normal value (1.2)", value: w.normal, color: C.orange }] });
    say(out, `<b>The tested patients have an average of ${w.m.toFixed(2)}, the truth is ${w.truth.toFixed(2)}.</b> ${v.share === 100 ? "Everybody is tested, so nothing is missing and nothing is hidden." : `And knowing only <i>whether</i> somebody was tested predicts death with an AUC of ${w.flag.toFixed(2)}. The lab value with its gaps filled by the average reaches ${w.filled.toFixed(2)}.`}`);
    illus(out, "Move the first slider to \"not at all\": the average is right again, and the AUC of \"was tested\" drops to about 0.50. Gaps are harmless when they are pure chance.");
  },
});

// ---------------------------------------------------------------- Kaplan-Meier by clicking
const KM_TIMES = [2, 4, 6, 8, 10, 12], KM_NAMES = ["A", "B", "C", "D", "E", "F"];
function kmCurve(times, died) { // times are different and sorted
  let s = 1;
  const points = [[0, 1]], steps = [];
  times.forEach((t, i) => { if (died[i]) { const risk = times.length - i; s *= (risk - 1) / risk; points.push([t, s]); steps.push([t, risk, s]); } });
  points.push([14, s]);
  return { points, steps };
}
const valueAt = (points, t) => points.filter(p => p[0] <= t).pop()[1];
demo("km", {
  controls: KM_NAMES.map((n, i) => ({ type: "check", key: n, label: `${n} left alive`, value: [1, 4, 5].includes(i) }))
    .concat([{ type: "range", key: "t", label: "Look at month", min: 1, max: 13, step: 1, value: 9 }]),
  draw(v, out) {
    const died = KM_NAMES.map(n => !v[n]), km = kmCurve(KM_TIMES, died), kept = KM_TIMES.filter((_, i) => died[i]);
    const W = 760, H = 150, X = t => 62 + t / 14 * (W - 62 - 18), svg = mk("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": "six patients over time" }, out);
    KM_TIMES.forEach((t, i) => {
      const y = 14 + i * 23, c = died[i] ? C.red : C.blue;
      mk("text", { x: 52, y: y + 4.5, class: "lab", "text-anchor": "end" }, svg, KM_NAMES[i]);
      mk("line", { x1: X(0), x2: X(t), y1: y, y2: y, style: `stroke:${c};stroke-width:4;opacity:.45` }, svg);
      mk("circle", { cx: X(t), cy: y, r: 6, style: `fill:${died[i] ? c : "var(--card)"};stroke:${c};stroke-width:2.4` }, svg);
      const right = t > 9;
      mk("text", { x: X(t) + (right ? -12 : 12), y: y + (right ? -6 : 4.5), class: "tick", "text-anchor": right ? "end" : "start" }, svg, died[i] ? `died in month ${t}` : `last seen alive in month ${t}`);
    });
    const n = kept.length, dropped = kept.map((t, i) => [t, (n - i - 1) / n]), alive = kept.map((t, i) => [t, (6 - i - 1) / 6]);
    const ends = q => [[0, 1], ...q, [14, q.length ? q[q.length - 1][1] : 1]], naive = ends(alive), drop = n ? ends(dropped) : null;
    xy(out, { height: 270, xmin: 0, xmax: 14, ymin: 0, ymax: 1.04, yticks: [0, 0.25, 0.5, 0.75, 1], xticks: [0, 2, 4, 6, 8, 10, 12, 14], xlabel: "months", ylabel: "share still alive", yfmt: y => pct(y), vlines: [{ x: v.t, color: C.fg }],
      series: [{ name: "Kaplan-Meier", color: C.red, step: true, width: 3.2, points: km.points }, ...(drop ? [{ name: "wrong: drop everybody who left", color: C.blue, step: true, dash: true, points: drop }] : []), { name: "wrong: count them as alive for ever", color: C.orange, step: true, dash: true, points: naive }] });
    const used = km.steps.filter(q => q[0] <= v.t), s = valueAt(km.points, v.t);
    say(out, `<b>Alive after month ${v.t}: ${used.length ? used.map(q => `${q[1] - 1}/${q[1]}`).join(" x ") + " = " : ""}${pct(s)}.</b> Dropping those who left gives ${drop ? pct(valueAt(drop, v.t)) : "no estimate at all"}, counting them as alive ${pct(valueAt(naive, v.t))}.`);
    illus(out, "Tick a box when a patient left the study alive; the others died. Each fraction is \"survivors of this month / patients still watched\". Try to push the red curve outside the two wrong ones.");
  },
});

// ---------------------------------------------------------------- competing risks with two constant hazards
function competing(p1, p2, t) { // yearly probabilities, each as if the other cause did not exist
  const a = -Math.log(1 - p1), b = -Math.log(1 - p2), all = 1 - Math.exp(-(a + b) * t);
  return { naive: 1 - Math.exp(-a * t), event: a / (a + b) * all, other: b / (a + b) * all };
}
demo("compete", {
  controls: [
    { type: "range", key: "p", label: "New hip needed, per year", min: 1, max: 15, step: 1, value: 5, fmt: x => x + "%" },
    { type: "range", key: "q", label: "Death from any cause, per year", min: 0, max: 30, step: 1, value: 12, fmt: x => x + "%" },
    { type: "range", key: "t", label: "Look at year", min: 1, max: 15, step: 1, value: 10 },
  ],
  draw(v, out) {
    const ts = Array.from({ length: 61 }, (_, i) => i / 4), g = k => ts.map(t => [t, competing(v.p / 100, v.q / 100, t)[k]]), c = competing(v.p / 100, v.q / 100, v.t);
    xy(out, { height: 290, xmin: 0, xmax: 15, ymin: 0, ymax: 1, xticks: [0, 3, 6, 9, 12, 15], xlabel: "years after the operation", ylabel: "share of patients", yfmt: y => pct(y), vlines: [{ x: v.t, color: C.fg }],
      series: [{ name: "1 - Kaplan-Meier, deaths treated as \"left the study\"", color: C.red, dash: true, points: g("naive") }, { name: "correct: needed a new hip (cumulative incidence)", color: C.blue, points: g("event") }, { name: "died before that", color: C.orange, points: g("other") }] });
    say(out, `<b>By year ${v.t}, ${pct(c.event)} of the patients really need a new hip. The Kaplan-Meier version says ${pct(c.naive)}.</b> ${pct(c.other)} have died before.`);
    illus(out, "Set the yearly death risk to 0% and the two estimates agree. At 30%, for very old patients, the wrong number at year 10 is three times the right one.");
  },
});
