// P8 demo: a made-up pressure map of a swallow (across: time, down: the food pipe) and a model that we wrote ourselves,
// so its true reasons are known. It is the three-spot example of the text, with regions instead of single spots.
const SWALLOW = (() => {
  const w = 72, h0 = 48, m = w * h0, twin = new Float64Array(m), patient = new Float64Array(m), region = new Array(m).fill("");
  const r = rng(509), raw = Float64Array.from({ length: m }, () => r.normal()), noise = new Float64Array(m);
  let ss = 0;
  for (let i = 0; i < h0; i++) for (let j = 0; j < w; j++) { // noise averaged over 3 x 3 pixels, then scaled to standard deviation 1
    let s = 0, c = 0;
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) if (i + a >= 0 && i + a < h0 && j + b >= 0 && j + b < w) { s += raw[(i + a) * w + j + b]; c++; }
    noise[i * w + j] = s / c;
    ss += (s / c) ** 2;
  }
  for (let k = 0; k < m; k++) noise[k] /= Math.sqrt(ss / m);
  for (let i = 0; i < h0; i++) for (let j = 0; j < w; j++) {
    const k = i * w + j, ridge = Math.abs(j - (14 + (i - 9) * 1.05)) < 3.2 && i >= 9 && i < 41;
    let healthy = 0.14, sick = 0.14;
    if (i >= 41 && i < 45) healthy = sick = 0.45; // the muscle at the end of the food pipe: never used by the model
    if (i >= 4 && i < 9 && j >= 7 && j < 17) { healthy = sick = 0.8; region[k] = "start"; } // the swallow begins
    if (ridge) { healthy = 0.9; sick = i < 15 ? 0.6 : 0.1; if (i >= 15) region[k] = "wave"; } // the wave that is missing in the patient
    if (i >= 3 && i < 8 && j >= 62 && j < 68) { healthy = sick = 1; region[k] = "mark"; } // a mark in the corner
    twin[k] = healthy;
    patient[k] = sick;
  }
  const size = { start: 0, wave: 0, mark: 0 };
  region.forEach(q => { if (q) size[q]++; });
  return { w, h: h0, twin, patient, region, noise, size };
})();

// score = start * (1 - wave) + weight * mark, where each word is the mean pressure of that region
function swallowCase(base, error, weight) {
  const { twin, patient, region, noise, size } = SWALLOW;
  const b = patient.map((v, k) => base === "black" ? 0 : clamp((base === "steered" && region[k] === "mark" ? 0 : twin[k]) + 0.3 * error * noise[k], 0, 1));
  const means = d => { const s = { start: 0, wave: 0, mark: 0 }; region.forEach((q, k) => { if (q) s[q] += d[k] / size[q]; }); return s; };
  const x1 = means(patient), b1 = means(b), score = s => s.start * (1 - s.wave) + weight * s.mark;
  // Along the straight path the regional means are linear, so the average gradient is the gradient at the middle.
  const slope = { start: 1 - (x1.wave + b1.wave) / 2, wave: -(x1.start + b1.start) / 2, mark: weight };
  const ig = patient.map((v, k) => region[k] ? (v - b[k]) * slope[region[k]] / size[region[k]] : 0), diff = patient.map((v, k) => v - b[k]);
  const share = (d, test) => { let all = 0, part = 0; d.forEach((v, k) => { all += Math.abs(v); if (test(region[k])) part += Math.abs(v); }); return part / all; };
  return { b, ig, diff, sum: ig.reduce((s, v) => s + v, 0), gap: score(x1) - score(b1), truth: weight * x1.mark / score(x1),
    outside: share(ig, q => q !== "wave"), outsideDiff: share(diff, q => q !== "wave"), mark: share(ig, q => q === "mark") };
}

demo("twin", {
  controls: [
    { type: "select", key: "base", label: "Baseline", options: [["black", "a black image"], ["free", "healthy twin, made without asking the model"], ["steered", "healthy twin, steered by the model"]], value: "free" },
    { type: "range", key: "err", label: "Errors of the generator", min: 0, max: 100, step: 5, value: 20, fmt: v => v + "%" },
    { type: "check", key: "mark", label: "The model also reads the mark in the corner", value: true },
  ],
  draw(v, out) {
    const r = swallowCase(v.base, v.err / 100, v.mark ? 0.5 : 0), { w, h: hh } = SWALLOW;
    const paint = d => { // red raises the score, blue lowers it; the strongest 0.5% are cut off
      const top = Float64Array.from(d.map(Math.abs)).sort()[Math.floor(d.length * 0.995)] || 1;
      return i => { const a = Math.sqrt(clamp(Math.abs(d[i]) / top, 0, 1)), c = d[i] > 0 ? [217, 0, 18] : [0, 51, 160]; return c.map(q => Math.round(245 + (q - 245) * a)); };
    };
    const im = (data, label, rgb) => ({ w, h: hh, data, lo: 0, hi: 1, size: 178, label, rgb });
    images(out, [im(SWALLOW.patient, "Patient: the diagonal wave is missing"), im(r.b, "Baseline"), im(r.diff, "Plain difference (red: more pressure than the baseline)", paint(r.diff)), im(r.ig, "Integrated Gradients (red: raises the score)", paint(r.ig))]);
    say(out, `<b>Outside the missing wave: ${pct(r.outside)} of the attribution</b> (the paper's FPAR, lower counts as better). For the plain difference it is ${pct(r.outsideDiff)}.`);
    say(out, v.mark ? `<b>The truth: ${pct(r.truth)} of this score comes from the mark in the corner. The map gives the mark ${pct(r.mark)}.</b> ${r.mark < 0.2 ? "The clean map hides the fault." : "The map is less clean, and it shows the fault."}` : v.base === "black" ? "The truth: this model reads the start of the swallow and the missing wave. Compared with black, the missing wave gets almost nothing." : "The truth: this model reads only the swallow. Now the clean map is also a true one.");
    h("p", { class: "illus" }, out, "Illustrative numbers. The model is a formula that we wrote, so we know its reasons. Compare the three baselines with the mark switched on, and look at which one gets the best FPAR. Then raise the errors of the generator: the plain difference suffers first, because it can't tell which changes matter for the model.");
  },
});
