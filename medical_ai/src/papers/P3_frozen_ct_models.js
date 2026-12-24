// P3 demo: signal of a finding in the average over all pieces against the random variation between patients.
// Signal in the average = contrast * share of pieces it fills. Between patients the average varies by "sd". AUC = Phi(signal / (sd * sqrt 2)).
demo("physics", {
  controls: [
    { type: "range", key: "d", label: "Diameter of the finding", min: 5, max: 150, step: 5, value: 10, fmt: v => v + " mm" },
    { type: "range", key: "c", label: "Contrast to its surroundings", min: 5, max: 100, step: 5, value: 60, fmt: v => v + " of 100" },
  ],
  draw(v, out) {
    const chest = 300 * 300 * 300 * 0.5, sd = 0.35, share = d => Math.min(1, Math.PI / 6 * d ** 3 / chest), P = z => {
      const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2), e = Math.exp(-z * z / 2);
      const q = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * e;
      return z >= 0 ? (1 + q) / 2 : (1 - q) / 2;
    };
    const auc = (d, c) => P(c * share(d) / sd / Math.SQRT2), xs = Array.from({ length: 30 }, (_, i) => 5 + 5 * i);
    const known = [[8, 15, "faint 8 mm nodule", 2, 19, "start"], [30, 60, "solid 30 mm mass", -8, -9, "end"], [120, 40, "large effusion", 0, 20, "middle"]];
    xy(out, { height: 310, xmin: 0, xmax: 155, ymin: 0.45, ymax: 1.02, xlabel: "diameter in mm", ylabel: "AUC from the average of the scan", yticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1],
      hlines: [{ y: 0.5, label: "guessing" }],
      series: [{ name: `contrast ${v.c} (yours)`, color: C.red, points: xs.map(d => [d, auc(d, v.c)]) }, { name: "contrast 15 (faint)", color: C.gray, dash: true, points: xs.map(d => [d, auc(d, 15)]) }],
      marks: known.map(([d, c, label, dx, dy, anchor]) => ({ x: d, y: auc(d, c), label, color: C.blue, dx, dy, anchor })).concat([{ x: v.d, y: auc(v.d, v.c), color: C.red }]) });
    const s = share(v.d);
    say(out, `<b>A finding of ${v.d} mm fills ${s >= 0.001 ? pct(s, 1) : "1 part in " + Math.round(1 / s).toLocaleString("en-US")} of the chest.</b> In the average of the whole scan, its AUC is ${auc(v.d, v.c).toFixed(2)}.`);
    h("p", { class: "illus" }, out, "A simple model with made-up numbers, not data from the paper. Volume grows with the third power: twice the diameter fills eight times as much. Set the contrast to its maximum and find out from which size on the average notices anything.");
  },
});
