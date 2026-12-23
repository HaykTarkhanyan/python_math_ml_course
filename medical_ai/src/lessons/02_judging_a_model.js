// Lesson 2 demos. All numbers are made up for illustration (binormal scores: healthy N(0,1), sick N(d,1)).
const Phi = z => { // normal distribution function (Abramowitz-Stegun 7.1.26, error below 2e-7)
  const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2), e = Math.exp(-z * z / 2);
  const v = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * e;
  return z >= 0 ? (1 + v) / 2 : (1 - v) / 2;
};
const logit = p => Math.log(p / (1 - p)), expit = x => 1 / (1 + Math.exp(-x));
const dens = (x, m) => Math.exp(-((x - m) ** 2) / 2) / Math.sqrt(2 * Math.PI);
const illus = (out, text) => h("p", { class: "illus" }, out, "Illustrative numbers. " + (text || ""));

demo("ppv", {
  controls: [
    { type: "range", key: "prev", label: "Sick people per 1,000", min: 1, max: 500, step: 1, value: 10 },
    { type: "range", key: "se", label: "Sensitivity", min: 50, max: 100, step: 1, value: 90, fmt: v => v + "%" },
    { type: "range", key: "sp", label: "Specificity", min: 50, max: 100, step: 1, value: 91, fmt: v => v + "%" },
  ],
  draw(v, out) {
    const sick = v.prev, tp = Math.round(sick * v.se / 100), fn = sick - tp, fp = Math.round((1000 - sick) * (1 - v.sp / 100)), tn = 1000 - sick - fp;
    const kind = i => i < tp ? "tp" : i < tp + fp ? "fp" : i < tp + fp + fn ? "fn" : "tn";
    const fill = { tp: C.red, fp: C.blue, fn: C.orange, tn: "var(--cell)" };
    legend(out, [{ name: `sick, alarm: ${tp}`, color: C.red }, { name: `healthy, alarm: ${fp}`, color: C.blue }, { name: `sick, missed: ${fn}`, color: C.orange }, { name: `healthy, silent: ${tn}`, color: "var(--cell)" }]);
    cells(out, { rows: 20, cols: 50, size: 15, label: "1,000 people by test result", cell: (r, c) => ({ fill: fill[kind(c * 20 + r)] }) });
    const alarms = tp + fp;
    say(out, alarms ? `<b>${alarms} alarms, ${tp} of them right: PPV = ${pct(tp / alarms)}.</b> A silent test is right in ${pct(tn / Math.max(1, tn + fn), 1)} of cases.` : "<b>No alarms at all.</b>");
    illus(out, "Each square is one person. Push the first slider from 10 to 300 and watch the PPV, with the same test.");
  },
});

demo("roc", {
  controls: [
    { type: "range", key: "d", label: "How different are sick and healthy?", min: 0, max: 3, step: 0.1, value: 1.5 },
    { type: "range", key: "t", label: "Threshold", min: -2.5, max: 4.5, step: 0.1, value: 1.2 },
    { type: "select", key: "p", label: "Prevalence", options: [["0.5", "50%"], ["0.1", "10%"], ["0.02", "2%"]], value: "0.1" },
  ],
  draw(v, out) {
    const p = parseFloat(v.p), xs = Array.from({ length: 81 }, (_, i) => -3 + i * 0.1), se = t => 1 - Phi(t - v.d), fpr = t => 1 - Phi(t);
    xy(out, { height: 200, xmin: -3, xmax: 5, ymin: 0, ymax: 0.45, yticks: [], xlabel: "score", label: "score distributions", vlines: [{ x: v.t, label: "threshold", color: C.fg }],
      series: [{ name: "healthy", color: C.blue, points: xs.map(x => [x, dens(x, 0)]) }, { name: "sick", color: C.red, points: xs.map(x => [x, dens(x, v.d)]) }] });
    const row = h("div", { class: "row" }, out), a = h("div", {}, row), b = h("div", {}, row), ts = Array.from({ length: 141 }, (_, i) => 6.5 - i * 0.075);
    const ppv = t => p * se(t) / (p * se(t) + (1 - p) * fpr(t));
    const base = { width: 380, height: 290, xmin: 0, xmax: 1, ymin: 0, ymax: 1, legend: false };
    xy(a, { ...base, xlabel: "false positive rate", ylabel: "sensitivity", series: [{ name: "chance", color: C.gray, dash: true, points: [[0, 0], [1, 1]] }, { name: "ROC curve", color: C.red, points: ts.map(t => [fpr(t), se(t)]) }], marks: [{ x: fpr(v.t), y: se(v.t), color: C.fg }] });
    xy(b, { ...base, xlabel: "sensitivity (recall)", ylabel: "PPV (precision)", hlines: [{ y: p, label: p > 0.4 ? "" : "useless model" }], series: [{ name: "precision-recall curve", color: C.orange, points: ts.filter(t => se(t) > 1e-4).map(t => [se(t), ppv(t)]) }], marks: [{ x: se(v.t), y: ppv(v.t), color: C.fg }] });
    say(out, `<b>AUC = ${Phi(v.d / Math.SQRT2).toFixed(2)}.</b> At this threshold: sensitivity ${pct(se(v.t))}, specificity ${pct(1 - fpr(v.t))}, PPV ${pct(ppv(v.t))}.`);
    illus(out, "Change only the prevalence: the ROC curve does not move, the precision-recall curve does.");
  },
});

demo("calib", {
  controls: [
    { type: "range", key: "a", label: "Shift all risks (intercept)", min: -2, max: 2, step: 0.1, value: 0.5, fmt: v => (v > 0 ? "+" : "") + v },
    { type: "range", key: "k", label: "Make risks more extreme", min: 0.4, max: 2.5, step: 0.1, value: 1.6, fmt: v => "x" + v },
  ],
  draw(v, out) {
    // True risks: logit(true) ~ N(-1.4, 1). The model reports logit = a + k*(logit(true)+1.4) - 1.4.
    const zs = Array.from({ length: 121 }, (_, i) => -3 + i * 0.05), w = zs.map(z => dens(z, 0)), W = w.reduce((s, x) => s + x, 0);
    const truth = zs.map(z => expit(z - 1.4)), said = zs.map(z => expit(v.a + v.k * z - 1.4)), mean = q => q.reduce((s, x, i) => s + x * w[i], 0) / W;
    const ece = mean(said.map((q, i) => Math.abs(q - truth[i])));
    xy(out, { height: 320, width: 620, xmin: 0, xmax: 1, ymin: 0, ymax: 1, xlabel: "risk the model reports", ylabel: "how often it really happens",
      series: [{ name: "perfect calibration", color: C.gray, dash: true, points: [[0, 0], [1, 1]] }, { name: "this model", color: C.red, points: said.map((q, i) => [q, truth[i]]) }] });
    say(out, `Average reported risk ${pct(mean(said), 1)}, average true risk ${pct(mean(truth), 1)}. Average gap (ECE) ${(100 * ece).toFixed(1)} points. Calibration slope ${(1 / v.k).toFixed(2)}.`);
    say(out, "<b>AUC = 0.74, whatever you do here.</b> The order of the patients never changes, only the numbers they are given.");
    illus(out, "Below the diagonal: risks are overstated. Above it: understated.");
  },
});

demo("dca", {
  controls: [
    { type: "range", key: "pt", label: "Doctor acts from risk", min: 1, max: 60, step: 1, value: 10, fmt: v => v + "%" },
    { type: "range", key: "a", label: "Model A overstates risk by", min: 0, max: 2.5, step: 0.1, value: 0, fmt: v => v === 0 ? "nothing" : "x" + Math.exp(v).toFixed(1) + " (odds)" },
  ],
  draw(v, out) {
    const prev = 0.1, dA = 1.9, dB = 1.2;
    const nb = (d, shift, pt) => { // act when the reported log-odds (true + shift) reach logit(pt)
      const s = (logit(pt) - shift - logit(prev)) / d + d / 2;
      return prev * (1 - Phi(s - d)) - (1 - prev) * (1 - Phi(s)) * pt / (1 - pt);
    };
    const pts = Array.from({ length: 120 }, (_, i) => 0.005 + i * 0.005), all = pt => prev - (1 - prev) * pt / (1 - pt), t = v.pt / 100;
    xy(out, { height: 330, xmin: 0, xmax: 0.6, ymin: -0.05, ymax: 0.1, xlabel: "threshold probability (risk from which the doctor acts)", ylabel: "net benefit", xfmt: x => pct(x), yfmt: y => y.toFixed(2),
      vlines: [{ x: t, color: C.fg, label: "this doctor", dy: 4 }],
      series: [{ name: "treat everyone", color: C.gray, points: pts.map(p => [p, all(p)]) }, { name: "treat no one", color: C.fg, dash: true, width: 1.6, points: [[0, 0], [0.6, 0]] },
        { name: "model A (AUC 0.91)", color: C.red, points: pts.map(p => [p, nb(dA, v.a, p)]) }, { name: "model B (AUC 0.80, calibrated)", color: C.blue, points: pts.map(p => [p, nb(dB, 0, p)]) }] });
    const opts = [["treating everyone", all(t)], ["treating no one", 0], ["model A", nb(dA, v.a, t)], ["model B", nb(dB, 0, t)]].sort((x, y) => y[1] - x[1]);
    say(out, `<b>At ${v.pt}% the best choice is ${opts[0][0]}</b> (net benefit ${opts[0][1].toFixed(3)}), then ${opts[1][0]} (${opts[1][1].toFixed(3)}).`);
    illus(out, "Prevalence 10%. Set the threshold to 30% and overstate model A's risks: from about x4.5 on, the model with the lower AUC is the better one to use. From about x6 on, model A is worse than doing nothing.");
  },
});

demo("ci", {
  controls: [
    { type: "range", key: "n", label: "Sick patients in the test set", min: 10, max: 300, step: 10, value: 30 },
    { type: "button", key: "again", label: "Draw new test sets" },
  ],
  draw(v, out) {
    const r = rng(509 + v.again), sims = 200, dA = 1.55, dB = 1.42, sh = 0.8, wins = [], ptsA = [], ptsB = [];
    // Both models read the same patients: scores share a component, so errors are correlated (0.64).
    const auc = (pos, neg) => { const m = pos.map(x => [x, 1]).concat(neg.map(x => [x, 0])).sort((a, b) => a[0] - b[0]); let c = 0, s = 0; for (const [, y] of m) { if (y) s += c; else c++; } return s / (pos.length * neg.length); };
    for (let i = 0; i < sims; i++) {
      const pA = [], pB = [], nA = [], nB = [];
      for (let j = 0; j < v.n; j++) { const a = r.normal(), b = r.normal(); const e = () => 0.6 * r.normal(); pA.push(dA + sh * a + e()); pB.push(dB + sh * a + e()); nA.push(sh * b + e()); nB.push(sh * b + e()); }
      const A = auc(pA, nA), B = auc(pB, nB);
      wins.push(A > B); ptsA.push(A); ptsB.push(B);
    }
    const hist = q => { const k = Array(26).fill(0); q.forEach(a => k[clamp(Math.floor((a - 0.7) / 0.012), 0, 25)]++); return k.map((c, i) => [0.7 + i * 0.012, c]).concat([[1.012, 0]]); };
    const a = hist(ptsA), b = hist(ptsB), top = Math.max(...a.concat(b).map(p => p[1])) * 1.08;
    xy(out, { height: 250, xmin: 0.7, xmax: 1, ymin: 0, ymax: top, xlabel: "AUC measured on one test set", ylabel: "test sets", xfmt: x => x.toFixed(2),
      series: [{ name: "model A, true AUC 0.86", color: C.red, step: true, points: a }, { name: "model B, true AUC 0.84", color: C.blue, step: true, points: b }] });
    const s = ptsA.slice().sort((x, y) => x - y), lose = wins.filter(w => !w).length / sims;
    say(out, `The better model A is measured anywhere from <b>${s[4].toFixed(2)} to ${s[194].toFixed(2)}</b> (95% of the test sets). In <b>${pct(lose)}</b> of the test sets, the worse model B gets the higher score or a tie.`);
    illus(out, "200 made-up test sets with as many healthy as sick patients. How many sick patients do you need before the right model wins almost always?");
  },
});
