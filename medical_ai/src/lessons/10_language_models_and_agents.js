// Lesson 10 demos. All numbers are made up for illustration; the formulas are exact, nothing is simulated.
const note = (out, text) => h("p", { class: "illus" }, out, "Illustrative numbers. " + text);

// A judge with fixed abilities (share of bad answers it finds, share of good answers it accepts) on test sets with more and more good answers.
demo("kappa", {
  controls: [
    { type: "range", key: "good", label: "Good answers in the test set", min: 50, max: 99, step: 1, value: 90, fmt: v => v + "%" },
    { type: "range", key: "finds", label: "Judge finds bad answers", min: 0, max: 100, step: 5, value: 30, fmt: v => v + "%" },
    { type: "range", key: "accepts", label: "Judge accepts good answers", min: 60, max: 100, step: 1, value: 97, fmt: v => v + "%" },
  ],
  draw(v, out) {
    const se = v.finds / 100, sp = v.accepts / 100;
    const agree = g => g * sp + (1 - g) * se;
    const kappa = g => { // agreement beyond chance; 0 for a judge who gives the same grade to everything
      const j = g * sp + (1 - g) * (1 - se), pe = g * j + (1 - g) * (1 - j);
      return pe > 1 - 1e-12 ? 0 : (agree(g) - pe) / (1 - pe);
    };
    const xs = Array.from({ length: 50 }, (_, i) => 0.5 + i * 0.01), g = v.good / 100;
    xy(out, { height: 310, right: 34, xmin: 0.5, xmax: 1, ymin: -0.2, ymax: 1, yticks: [-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1], xfmt: x => pct(x), xlabel: "share of good answers in the test set", ylabel: "agreement",
      vlines: [{ x: g, label: "this test set", color: C.fg, dy: 186 }],
      series: [{ name: "raw agreement of judge and doctor", color: C.red, points: xs.map(x => [x, agree(x)]) }, { name: "Cohen's kappa", color: C.blue, points: xs.map(x => [x, kappa(x)]) },
        { name: "raw agreement of a judge who always says 'good'", color: C.gray, dash: true, points: xs.map(x => [x, x]) }],
      marks: [{ x: g, y: agree(g), color: C.red }, { x: g, y: kappa(g), color: C.blue }] });
    const bad = Math.round(1000 * (1 - g)), found = Math.round(bad * se), a = agree(g), lazy = g > a + 0.0005 ? "more" : g < a - 0.0005 ? "less" : "just as much";
    say(out, `<b>Raw agreement ${pct(a, 1)}, kappa ${kappa(g).toFixed(2)}.</b> Of ${bad} bad answers in 1,000, the judge finds ${found}. A judge who always says "good" agrees ${lazy}: ${pct(g, 1)}.`);
    note(out, "Move only the first slider from 50% to 95%: the raw agreement climbs from 64% to 94%, and the judge is still the same. Then build a good judge (90% and 90%): its kappa falls from 0.80 at 50% to 0.43 at 95%.");
  },
});

// Reports with 10 regions. Normal scan: all regions normal. Other scans: 2 of 10 regions have a finding.
demo("template", {
  controls: [
    { type: "range", key: "n", label: "Normal scans", min: 0, max: 95, step: 5, value: 70, fmt: v => v + "%" },
    { type: "range", key: "s", label: "Model finds a finding", min: 0, max: 100, step: 5, value: 60, fmt: v => v + "%" },
    { type: "range", key: "e", label: "Model invents one, per normal region", min: 0, max: 15, step: 1, value: 5, fmt: v => v + "%" },
  ],
  draw(v, out) {
    const n = v.n / 100, s = v.s / 100, e = v.e / 100, p = (1 - n) * 0.2; // p: chance that a region has a finding
    const text = [n + (1 - n) * 0.8, (1 - p) ** 2 + p * p, n * (1 - e) + (1 - n) * (0.8 * (1 - e) + 0.2 * s)];
    const tp = (1 - n) * 2 * s, fn = (1 - n) * 2 * (1 - s), fp = e * (10 * n + 8 * (1 - n));
    const f1 = [0, p, tp > 0 ? 2 * tp / (2 * tp + fn + fp) : 0];
    bars(out, { height: 280, min: 0, max: 1.1, ticks: [0, 0.25, 0.5, 0.75, 1], fmt: x => pct(x, 1), tickFmt: x => pct(x), label: "two scores for three kinds of reports", groups: ["normal template", "report of another patient", "the real model"],
      series: [{ name: "right sentences (like a text score)", color: C.blue, values: text }, { name: "findings (F1)", color: C.red, values: f1 }] });
    const wins = text[2] > text[0] + 1e-9;
    say(out, `<b>${wins ? "By sentences, the model wins" : "By sentences, the normal template wins"}</b> (${pct(text[2], 1)} for the model, ${pct(text[0], 1)} for the template). By findings, the template has 0% and the model ${pct(f1[2])}.`);
    note(out, "A report has 10 sentences, one per region. In a scan that is not normal, 2 of the 10 regions have a finding. At the start values, the model beats the template by sentences only when 60% of the scans or fewer are normal, or when it invents a finding in 3% of the regions or fewer.");
  },
});

// One yes/no decision. Doctor (right in 80%) and machine make independent errors. When they disagree, the doctor changes sides with a probability that depends on who is right.
demo("team", {
  controls: [
    { type: "range", key: "a", label: "Machine is right in", min: 55, max: 99, step: 1, value: 88, fmt: v => v + "%" },
    { type: "range", key: "g", label: "Doctor gives in when the machine is right", min: 0, max: 100, step: 5, value: 60, fmt: v => v + "%" },
    { type: "range", key: "w", label: "Doctor gives in when the machine is wrong", min: 0, max: 100, step: 5, value: 40, fmt: v => v + "%" },
  ],
  draw(v, out) {
    const d = 0.8, a = v.a / 100, g = v.g / 100, w = v.w / 100;
    const team = d * a + d * (1 - a) * (1 - w) + (1 - d) * a * g, ideal = d + (1 - d) * a;
    hbars(out, { min: 0, max: 1, labelWidth: 250, rowHeight: 36, fmt: x => pct(x, 1), label: "share of right decisions", items: [{ name: "doctor alone", value: d, color: C.gray }, { name: "machine alone", value: a, color: C.blue },
      { name: "doctor with machine", value: team, color: C.red }, { name: "perfect team: always picks the right one", value: ideal, color: C.orange }] });
    const best = Math.max(a, d), who = a >= d ? "machine" : "doctor", diff = 100 * (team - best);
    say(out, Math.abs(diff) < 0.05 ? `<b>The team is exactly as good as the ${who} alone.</b>` : diff < 0 ? `<b>The team is worse than the ${who} alone</b>, by ${(-diff).toFixed(1)} points.` : `<b>The team is better than either alone</b>, by ${diff.toFixed(1)} points.`);
    say(out, `In 1,000 cases, the machine saves ${Math.round(1000 * (1 - d) * a * g)} wrong decisions of the doctor and spoils ${Math.round(1000 * d * (1 - a) * w)} right ones.`);
    note(out, "At the start, lower the last slider step by step: from 25% on, the team beats the machine. The doctor doesn't have to follow the machine less often in general. The doctor has to notice when it is wrong. With the last two sliders at 100%, the team is just the machine.");
  },
});
