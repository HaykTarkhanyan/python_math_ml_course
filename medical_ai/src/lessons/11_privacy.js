// Lesson 11 demos. All people are invented. Seeded random numbers only in the coin survey.
const Pnorm = z => { // normal distribution function (Abramowitz-Stegun 7.1.26, error below 2e-7)
  const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2), e = Math.exp(-z * z / 2);
  const v = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * e;
  return z >= 0 ? (1 + v) / 2 : (1 - v) / 2;
};
const remark = (out, text) => h("p", { class: "illus" }, out, "Illustrative numbers. " + text);

// Basic membership inference: confidence of the model, strangers N(0,1), members N(d,1). The attack is judged like a diagnostic test.
demo("mia", {
  controls: [
    { type: "range", key: "d", label: "How much more confident is the model about members?", min: 0, max: 3, step: 0.1, value: 1 },
    { type: "range", key: "t", label: "Attacker says 'member' from", min: -1, max: 4.5, step: 0.1, value: 1.5, fmt: v => v.toFixed(1) },
    { type: "select", key: "p", label: "Members among the people tried", options: [["0.5", "500 of 1,000"], ["0.1", "100 of 1,000"], ["0.01", "10 of 1,000"]], value: "0.1" },
  ],
  draw(v, out) {
    const p = parseFloat(v.p), g = (x, m) => Math.exp(-((x - m) ** 2) / 2) / Math.sqrt(2 * Math.PI), xs = Array.from({ length: 91 }, (_, i) => -3.5 + i * 0.1);
    const tpr = 1 - Pnorm(v.t - v.d), fpr = 1 - Pnorm(v.t);
    xy(out, { height: 230, xmin: -3.5, xmax: 5.5, ymin: 0, ymax: 0.45, yticks: [], xlabel: "confidence of the model (standardised)", label: "confidence for members and strangers", vlines: [{ x: v.t, label: "threshold", color: C.fg }],
      series: [{ name: "strangers", color: C.blue, points: xs.map(x => [x, g(x, 0)]) }, { name: "members (in the training data)", color: C.red, points: xs.map(x => [x, g(x, v.d)]) }] });
    const right = 1000 * p * tpr, wrong = 1000 * (1 - p) * fpr, n1 = x => x >= 9.95 ? Math.round(x) : x.toFixed(1);
    say(out, `<b>AUC of the attack: ${Pnorm(v.d / Math.SQRT2).toFixed(2)}.</b> It finds ${pct(tpr, 1)} of the members, with false alarms for ${pct(fpr, fpr < 0.01 ? 2 : 1)} of the strangers.`);
    say(out, `On the attacker's list are on average ${n1(right)} members and ${n1(wrong)} strangers. <b>${pct(right / (right + wrong))} of the accusations are right.</b>`);
    remark(out, "The attacker tries 1,000 people. Raise the threshold from 1.5 to 3: the list becomes much shorter, but the share of right accusations rises from 34% to 65%. Then change only the last control to 10 of 1,000: the same attack is right in 15%.");
  },
});

// Randomised response with budget eps: tell the truth with probability e^eps / (1 + e^eps). eps = 1.1 is the two-coin version of the text.
demo("coin", {
  controls: [
    { type: "range", key: "eps", label: "Privacy budget epsilon", min: 0.2, max: 5, step: 0.1, value: 1.1, fmt: v => v.toFixed(1) },
    { type: "range", key: "share", label: "True share of 'yes'", min: 0, max: 60, step: 5, value: 30, fmt: v => v + "%" },
    { type: "select", key: "n", label: "People asked", options: [["100", "100"], ["1000", "1,000"], ["10000", "10,000"]], value: "1000" },
    { type: "button", key: "again", label: "Ask new people" },
  ],
  draw(v, out) {
    const r = rng(509 + v.again), n = parseInt(v.n, 10), P = Math.exp(v.eps) / (1 + Math.exp(v.eps)), s = v.share / 100, real = Math.round(n * s);
    let yes = 0;
    for (let i = 0; i < n; i++) if ((r() < P) === (i < real)) yes += 1;
    const heard = yes / n, back = (heard - (1 - P)) / (2 * P - 1), exp = s * P + (1 - s) * (1 - P), half = 1.96 * Math.sqrt(exp * (1 - exp) / n) / (2 * P - 1);
    bars(out, { height: 260, min: -0.4, max: 1, ticks: [-0.25, 0, 0.25, 0.5, 0.75, 1], fmt: x => pct(x, 1), tickFmt: x => pct(x), label: "true, heard and recovered share", groups: ["true share (secret)", "'yes' answers heard", "recovered from the answers"], colorOf: g => [C.gray, C.blue, C.red][g], series: [{ name: "", color: C.red, values: [real / n, heard, back] }] });
    say(out, `<b>The group:</b> the truth is ${pct(real / n)}, recovered ${pct(back, 1)}. In 95 of 100 such surveys, the result is within ${(100 * half).toFixed(1)} points of the truth.`);
    say(out, `<b>One person:</b> an answer is honest with probability ${pct(P)}. Somebody who said "yes" really means it with ${pct(exp > 0 ? s * P / exp : 0)} (before: ${pct(s)}). The odds changed by a factor of ${Math.exp(v.eps).toFixed(1)}.`);
    remark(out, "Lower epsilon to 0.2: nobody learns much about a person, but 1,000 people are no longer enough for the group (about 31 points in each direction). With 10,000 people it is about 10 points. Privacy is paid with uncertainty, and more people make it cheaper.");
  },
});

// Private mean of hospital stays: clip at C, add Laplace noise of scale C / (n * eps). One patient stays 200 days, the others 2 to 12.
demo("clip", {
  controls: [
    { type: "range", key: "C", label: "Cut stays off at", min: 2, max: 200, step: 1, value: 60, fmt: v => v + " days" },
    { type: "range", key: "eps", label: "Privacy budget epsilon", min: 0.1, max: 3, step: 0.1, value: 0.5, fmt: v => v.toFixed(1) },
    { type: "select", key: "n", label: "Patients", options: [["50", "50"], ["200", "200"], ["1000", "1,000"]], value: "50" },
  ],
  draw(v, out) {
    const n = parseInt(v.n, 10), x = Array.from({ length: n - 1 }, (_, i) => 2 + 10 * ((i + 0.5) / (n - 1)) ** 2).concat([200]);
    const m = x.reduce((a, b) => a + b, 0) / n, cut = c => x.reduce((a, b) => a + Math.min(b, c), 0) / n, scale = c => c / (n * v.eps);
    const pts = Array.from({ length: 199 }, (_, i) => i + 2).map(c => { const bias = m - cut(c), sd = Math.SQRT2 * scale(c); return [c, bias, sd, Math.hypot(bias, sd)]; });
    const best = pts.reduce((a, b) => b[3] < a[3] ? b : a), now = pts[v.C - 2], top = 1.15 * pts[0][1];
    xy(out, { height: 300, right: 34, xmin: 0, xmax: 200, ymin: 0, ymax: top, xlabel: "limit for one patient (days)", ylabel: "error of the average (days)", vlines: [{ x: v.C, label: "your limit", color: C.fg }],
      series: [{ name: "lost by cutting", color: C.blue, points: pts.map(p => [p[0], p[1]]) }, { name: "typical noise", color: C.orange, points: pts.map(p => [p[0], p[2]]) }, { name: "both together", color: C.red, points: pts.map(p => [p[0], p[3]]) }] });
    const mid = cut(v.C), w = Math.log(20) * scale(v.C); // 95% of Laplace noise lies within ln(20) times its scale
    say(out, `The true average is ${m.toFixed(1)} days. After cutting it is ${mid.toFixed(1)}. <b>With the noise, the published number lies between ${(mid - w).toFixed(1)} and ${(mid + w).toFixed(1)} days</b> (in 95% of the cases).`);
    say(out, `Your typical error is ${now[3].toFixed(2)} days. The best limit here would be ${best[0]} days, with ${best[3].toFixed(2)}.`);
    remark(out, "One patient stayed 200 days, all others 2 to 12. Lower epsilon from 0.5 to 0.1: the best limit falls from 22 to 9 days, because less noise becomes more important than the one long stay. Then take 1,000 patients: with the best limit, the error is 0.25 days instead of 4.79.");
  },
});
