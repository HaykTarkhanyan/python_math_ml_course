// P6 demo: invented patients. Most have a small distance between the "seen" and "not seen" confidence, a few a large one.
demo("tail", {
  controls: [
    { type: "range", key: "f", label: "Unusual patients per 1,000", min: 0, max: 100, step: 5, value: 10 },
    { type: "range", key: "d", label: "How much the model memorises them", min: 0.5, max: 4, step: 0.1, value: 3 },
  ],
  draw(v, out) {
    const r = rng(509), N = 5000, k = Math.round(N * v.f / 1000), P = z => { // normal distribution function
      const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2), e = Math.exp(-z * z / 2);
      const q = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * e;
      return z >= 0 ? (1 + q) / 2 : (1 - q) / 2;
    };
    const auc = Array.from({ length: N }, (_, i) => P(Math.max(0, i < k ? r.normal(v.d, 0.5) : r.normal(0.12, 0.12)) / Math.SQRT2)).sort((a, b) => a - b);
    const mean = auc.reduce((s, a) => s + a, 0) / N, share = x => auc.filter(a => a >= x).length / N, pts = [];
    for (let x = 0.5; x <= 1.0001; x += 0.01) { const s = share(x); if (s > 0) pts.push([x, Math.log10(s)]); }
    xy(out, { height: 300, xmin: 0.5, xmax: 1, ymin: -4, ymax: 0, xlabel: "attack AUC for one patient", ylabel: "share of patients with at least this", yticks: [0, -1, -2, -3, -4], yfmt: y => +(100 * 10 ** y).toPrecision(1) + "%",
      width: 780, vlines: [{ x: mean, label: "average", color: C.blue }, { x: 0.9, label: "almost certain", color: C.red, dy: 16 }], series: [{ name: "patients", color: C.red, points: pts }] });
    const n9 = auc.filter(a => a >= 0.9).length;
    say(out, `<b>The average is ${mean.toFixed(2)}.</b> Of 5,000 patients, <b>${n9}</b> have an attack AUC of 0.9 or more.`);
    h("p", { class: "illus" }, out, "Illustrative patients. Set the first slider to 0 and back to 10: the average hardly moves, the right side of the curve does. The report of an average is the same in both worlds.");
  },
});
