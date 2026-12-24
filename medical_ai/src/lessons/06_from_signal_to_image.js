// Lesson 6 demos: undersampled k-space, a total-variation reconstruction, image scores, and a prior that answers for the data.
const note = (out, text) => h("p", { class: "illus" }, out, "Illustrative numbers. " + (text || ""));
// A round spot of radius r (pixels) and height v, with soft edges (each pixel holds the average of 16 points).
function spot(n, cx, cy, r, v) {
  const d = new Float64Array(n * n);
  for (let y = Math.max(0, Math.floor(cy - r - 1)); y < Math.min(n, cy + r + 2); y++) for (let x = Math.max(0, Math.floor(cx - r - 1)); x < Math.min(n, cx + r + 2); x++) {
    let a = 0;
    for (let i = 0; i < 16; i++) a += Math.hypot(x + ((i % 4) + 0.5) / 4 - cx, y + ((i >> 2) + 0.5) / 4 - cy) <= r;
    d[y * n + x] = v * a / 16;
  }
  return d;
}
const plus = (a, ...more) => { const o = Float64Array.from(a); for (const b of more) for (let i = 0; i < o.length; i++) o[i] += b[i]; return o; };
const mse = (a, b) => { let e = 0; for (let i = 0; i < a.length; i++) e += (a[i] - b[i]) ** 2; return e / a.length; };
const psnr = (a, b) => -10 * Math.log10(Math.max(mse(a, b), 1e-12)); // brightest possible value is 1
// Enlarge an image f times with straight-line interpolation, for display only.
function enlarge(d, n, f) {
  const m = n * f, o = new Float64Array(m * m);
  for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) {
    const u = clamp((x + 0.5) / f - 0.5, 0, n - 1), v = clamp((y + 0.5) / f - 0.5, 0, n - 1), x0 = Math.min(n - 2, Math.floor(u)), y0 = Math.min(n - 2, Math.floor(v)), a = u - x0, b = v - y0, i = y0 * n + x0;
    o[y * m + x] = (1 - b) * ((1 - a) * d[i] + a * d[i + 1]) + b * ((1 - a) * d[i + n] + a * d[i + n + 1]);
  }
  return o;
}

// ---------------------------------------------------------------- Undersampling k-space
const KN = 128;
const kTruth = plus(phantom(KN), spot(KN, 93, 64, 2, 0.25), spot(KN, 64, 86, 5, 0.12));
const kData = (() => { const re = Float64Array.from(kTruth), im = new Float64Array(KN * KN); fft2(re, im, KN); return { re, im }; })();
// Which k-space points are measured? Rows are the slow direction. fx, fy are frequencies from -64 to 63.
const freq = i => i < KN / 2 ? i : i - KN;
function kMask(type, R) {
  const m = new Uint8Array(KN * KN), want = Math.round(KN / R), row = new Uint8Array(KN);
  if (R === 1) return m.fill(1);
  if (type === "spokes") { // straight lines through the centre, as many as rows in the other patterns
    for (let s = 0; s < want; s++) for (let t = -64; t < 64; t += 0.5) {
      const a = Math.PI * s / want, x = Math.round(t * Math.cos(a)), y = Math.round(t * Math.sin(a));
      if (x >= -64 && x < 64 && y >= -64 && y < 64) m[((y + KN) % KN) * KN + (x + KN) % KN] = 1;
    }
    return m;
  }
  if (type === "regular") for (let i = 0; i < KN; i += R) row[i] = 1;
  if (type === "centre") for (let k = -Math.floor(want / 2); k < want - Math.floor(want / 2); k++) row[(k + KN) % KN] = 1;
  if (type === "random") {
    const mid = Math.max(4, Math.round(want * 0.3)), r = rng(); // 30% of the lines go to the centre
    let left = want;
    for (let k = -Math.floor(mid / 2); k < mid - Math.floor(mid / 2); k++) { row[(k + KN) % KN] = 1; left--; }
    while (left > 0) { const i = r.int(KN); if (!row[i]) { row[i] = 1; left--; } }
  }
  for (let y = 0; y < KN; y++) if (row[y]) m.fill(1, y * KN, (y + 1) * KN);
  return m;
}
function kImage(m) { // fill the gaps with zeros and transform back
  const re = kData.re.map((v, i) => v * m[i]), im = kData.im.map((v, i) => v * m[i]);
  fft2(re, im, KN, true);
  return re.map((v, i) => Math.hypot(v, im[i]));
}

demo("kspace", {
  controls: [
    { type: "select", key: "p", label: "Measure", value: "regular", options: [["regular", "every R-th line"], ["random", "random lines, more in the centre"], ["centre", "only the centre"], ["spokes", "spokes through the centre"]] },
    { type: "range", key: "R", label: "Acceleration R", min: 1, max: 10, step: 1, value: 3, fmt: v => "x" + v },
  ],
  draw(v, out) {
    const m = kMask(v.p, v.R), img = kImage(m), show = fftshift(kData.re.map((x, i) => m[i] ? Math.log10(1 + Math.hypot(x, kData.im[i])) : 0), KN);
    const got = m.reduce((a, b) => a + b, 0) / m.length;
    images(out, [{ w: KN, h: KN, data: show, lo: 0, hi: 3.4, size: 225, label: `k-space: measured points (${pct(got)})` }, { w: KN, h: KN, data: img, lo: 0, hi: 0.6, size: 225, label: "Image, gaps filled with zeros" }, { w: KN, h: KN, data: kTruth, lo: 0, hi: 0.6, size: 225, label: "Image from all of k-space" }]);
    const text = v.R === 1 ? "Everything is measured, so the image is perfect." : { regular: `${v.R} copies of the head lie on top of each other.`, random: "The error looks like streaky noise. No clear copies.", centre: "The image is blurred, and the small spot fades. No copies.", spokes: v.R < 4 ? "Hardly any damage yet: the spokes are dense in the centre." : "Fine streaks run through the whole image." }[v.p];
    say(out, `<b>${text}</b> The scan is ${v.R} times as fast. PSNR ${v.R === 1 ? "is without limit" : psnr(img, kTruth).toFixed(1) + " dB"}.`);
    note(out, "The same number of measurements, four kinds of damage. Look at the PSNR too: the blurred image from the centre alone gets the best score.");
  },
});

// ---------------------------------------------------------------- A prior with a strength slider (total variation)
// 64 x 64 image, half of the k-space lines, noise. Minimise 1/2 |measured - predicted|^2 + strength * (sum of all edge heights), by ADMM.
const TN = 64, TT = TN * TN, SMALL = [47.7, 32, 1.5], LARGE = [32, 43.2, 3.4];
const tvTruth = plus(phantom(TN), spot(TN, ...SMALL, 0.2), spot(TN, ...LARGE, 0.2));
const tvLine = (() => { // 32 of 64 lines: the centre and random pairs
  const m = new Uint8Array(TN), q = rng(1), half = 6;
  for (let k = -half; k <= half; k++) m[(k + TN) % TN] = 1;
  for (let left = TN / 2 - 2 * half - 1; left > 1;) { const k = half + 1 + q.int(TN / 2 - half - 1); if (!m[k]) { m[k] = m[TN - k] = 1; left -= 2; } }
  return m;
})();
const tvData = (() => {
  const re = Float64Array.from(tvTruth), im = new Float64Array(TT), r = rng(1001), s = 0.08 * TN / Math.SQRT2;
  fft2(re, im, TN);
  for (let i = 0; i < TT; i++) { const on = tvLine[Math.floor(i / TN)]; re[i] = on ? re[i] + r.normal(0, s) : 0; im[i] = on ? im[i] + r.normal(0, s) : 0; }
  return { re, im };
})();
function tvSolve(lam) {
  const n = TN, a = Float64Array.from(tvData.re), b = Float64Array.from(tvData.im);
  if (!lam) { fft2(a, b, n, true); return a; }
  const ux = new Float64Array(TT), uy = new Float64Array(TT), dx = new Float64Array(TT), dy = new Float64Array(TT), lap = Float64Array.from({ length: n }, (_, k) => 2 - 2 * Math.cos(2 * Math.PI * k / n));
  for (let it = 0; it < 50; it++) {
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const i = y * n + x, l = x ? i - 1 : i + n - 1, u = y ? i - n : i + TT - n; a[i] = dx[l] - ux[l] - dx[i] + ux[i] + dy[u] - uy[u] - dy[i] + uy[i]; b[i] = 0; }
    fft2(a, b, n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const i = y * n + x, w = tvLine[y] + lap[x] + lap[y] + 1e-9; a[i] = (tvData.re[i] + a[i]) / w; b[i] = (tvData.im[i] + b[i]) / w; }
    fft2(a, b, n, true);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = y * n + x, gx = a[x < n - 1 ? i + 1 : i - n + 1] - a[i] + ux[i], gy = a[y < n - 1 ? i + n : i - TT + n] - a[i] + uy[i], g = Math.sqrt(gx * gx + gy * gy), q = g > lam ? 1 - lam / g : 0;
      dx[i] = gx * q; dy[i] = gy * q; ux[i] = gx - dx[i]; uy[i] = gy - dy[i];
    }
  }
  return a;
}
function spotContrast(d, [cx, cy, r]) { // mean inside the spot minus mean in a ring around it, as a share of the truth
  const one = a => { let p = 0, np = 0, q = 0, nq = 0; for (let y = 0; y < TN; y++) for (let x = 0; x < TN; x++) { const e = Math.hypot(x + 0.5 - cx, y + 0.5 - cy); if (e <= Math.max(1, r * 0.7)) { p += a[y * TN + x]; np++; } else if (e > r + 1 && e < r + 2.6) { q += a[y * TN + x]; nq++; } } return p / np - q / nq; };
  return one(d) / one(tvTruth);
}
const LAM = [0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15];
// PSNR, small spot, large spot at each strength: the output of tvSolve, stored so that the curves are there at once.
const CURVE = [[18.53, 1.071, 0.932], [20.19, 1.041, 0.958], [21.56, 0.956, 0.96], [22.64, 0.878, 0.948], [23.37, 0.8, 0.927], [23.92, 0.682, 0.886], [23.65, 0.576, 0.848],
  [22.98, 0.479, 0.812], [22.18, 0.373, 0.78], [20.67, 0.152, 0.717], [19.53, 0.025, 0.652], [18.75, 0.02, 0.586], [17.95, 0.015, 0.485]];

demo("tv", {
  controls: [{ type: "range", key: "k", label: "Strength of the prior", min: 0, max: LAM.length - 1, step: 1, value: 0, fmt: k => k === 0 ? "off" : String(LAM[k]) }],
  draw(v, out) {
    const x = tvSolve(LAM[v.k]), p = psnr(x, tvTruth), s = spotContrast(x, SMALL), l = spotContrast(x, LARGE), best = CURVE.reduce((b, c, i) => c[0] > CURVE[b][0] ? i : b, 0);
    images(out, [{ w: 192, h: 192, data: enlarge(x, TN, 3), lo: 0, hi: 0.6, size: 230, label: "Reconstruction from half of the lines, with noise" }, { w: 192, h: 192, data: enlarge(tvTruth, TN, 3), lo: 0, hi: 0.6, size: 230, label: "The truth: a small spot (right) and a large one (below the centre)" }]);
    const row = h("div", { class: "row" }, out), a = h("div", {}, row), b = h("div", {}, row), at = { xmin: 0, xmax: 0.15, width: 400, height: 230, xlabel: "strength of the prior", vlines: [{ x: LAM[v.k], color: C.fg, label: "you" }] };
    xy(a, { ...at, ymin: 16, ymax: 26, ylabel: "PSNR in dB", series: [{ color: C.gray, dots: true, points: CURVE.map((c, i) => [LAM[i], c[0]]) }] });
    xy(b, { ...at, ymin: 0, ymax: 1.2, ylabel: "contrast that is left", yfmt: y => pct(y), series: [{ name: "small spot", color: C.red, dots: true, points: CURVE.map((c, i) => [LAM[i], Math.min(1.2, c[1])]) }, { name: "large spot", color: C.blue, dots: true, points: CURVE.map((c, i) => [LAM[i], c[2]]) }] });
    const text = v.k === 0 ? "Without a prior: noise and shadows, but both spots are in the data." : v.k < best ? "The noise goes down." : v.k === best ? "The best PSNR. The small spot has already paid for it." : s > 0.15 ? "The image gets flatter, and the small spot fades." : p > CURVE[0][0] ? "A clean image with a better PSNR than at the start. And the small spot is gone." : "Too strong: even the large spot fades.";
    say(out, `<b>${text}</b> PSNR ${p.toFixed(1)} dB. Contrast left: small spot ${pct(Math.max(0, s))}, large spot ${pct(l)}.`);
    note(out, "Move the slider from left to right, slowly. In 12 simulated scans with other noise and other lines, the small spot kept on average 46% of its contrast at the best PSNR, the large one 81%.");
  },
});

// ---------------------------------------------------------------- What the scores see
function ssim(a, b, n) { // mean structural similarity with 8 x 8 windows
  const w = 8, c1 = 1e-4, c2 = 9e-4, sum = f => { const s = new Float64Array((n + 1) * (n + 1)); for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) s[(y + 1) * (n + 1) + x + 1] = f(y * n + x) + s[y * (n + 1) + x + 1] + s[(y + 1) * (n + 1) + x] - s[y * (n + 1) + x]; return (y, x) => (s[(y + w) * (n + 1) + x + w] - s[y * (n + 1) + x + w] - s[(y + w) * (n + 1) + x] + s[y * (n + 1) + x]) / (w * w); };
  const A = sum(i => a[i]), B = sum(i => b[i]), AA = sum(i => a[i] * a[i]), BB = sum(i => b[i] * b[i]), AB = sum(i => a[i] * b[i]);
  let t = 0, k = 0;
  for (let y = 0; y <= n - w; y++) for (let x = 0; x <= n - w; x++) { const p = A(y, x), q = B(y, x), va = AA(y, x) - p * p, vb = BB(y, x) - q * q, co = AB(y, x) - p * q; t += (2 * p * q + c1) * (2 * co + c2) / ((p * p + q * q + c1) * (va + vb + c2)); k++; }
  return t / k;
}
const scBase = phantom(KN), scNoise = (() => { const r = rng(); return Float64Array.from({ length: KN * KN }, () => r.normal()); })();

demo("score", {
  controls: [
    { type: "range", key: "s", label: "Noise in image A", min: 0.5, max: 8, step: 0.5, value: 3, fmt: v => v + "%" },
    { type: "range", key: "r", label: "Lesion diameter", min: 3, max: 16, step: 1, value: 8, fmt: v => v + " pixels" },
  ],
  draw(v, out) {
    const lesion = spot(KN, 93, 62, v.r / 2, 0.2), truth = plus(scBase, lesion);
    const list = [["A: noisy, nothing missing", truth.map((x, i) => x + scNoise[i] * v.s / 100)], ["B: clean, lesion erased", scBase], ["C: clean, second lesion invented", plus(truth, spot(KN, 35, 62, v.r / 2, 0.2))], ["D: everything 5% brighter", truth.map(x => x * 1.05)]];
    images(out, list.map(([label, data]) => ({ w: KN, h: KN, data, lo: 0, hi: 0.6, size: 172, label })));
    const P = list.map(l => psnr(l[1], truth)), S = list.map(l => ssim(l[1], truth, KN)), row = h("div", { class: "row" }, out), a = h("div", {}, row), b = h("div", {}, row), color = i => [C.gray, C.red, C.orange, C.blue][i];
    bars(a, { width: 400, height: 220, groups: ["A", "B", "C", "D"], series: [{ values: P }], min: 0, max: 60, fmt: x => x.toFixed(1), ylabel: "PSNR in dB", colorOf: color });
    bars(b, { width: 400, height: 220, groups: ["A", "B", "C", "D"], series: [{ values: S }], min: 0, max: 1.1, ticks: [0, 0.25, 0.5, 0.75, 1], fmt: x => x.toFixed(3), tickFmt: x => x.toFixed(2), ylabel: "SSIM", colorOf: color });
    const winP = P.indexOf(Math.max(...P)), winS = S.indexOf(Math.max(...S)), name = i => ["A, the noisy image with nothing missing", "B, the image without the lesion", "C, the image with an invented lesion", "D, the image that is only brighter"][i];
    say(out, `<b>Best PSNR: ${name(winP)}. Best SSIM: ${name(winS)}.</b> Erasing the lesion costs ${mse(scBase, truth) > 0 ? pct(mse(scBase, truth) / mse(list[0][1], truth), 1) : "0%"} of the squared error that the noise in A costs.`);
    note(out, "B and C always get the same PSNR: to the score, removing a tumour and inventing one are the same mistake. Lower the noise in A: with a lesion of 8 pixels, the complete image wins on PSNR only at 1% or less.");
  },
});

// ---------------------------------------------------------------- A generative prior that answers for the data
// The lesion is either there or not. The scan gives evidence with separation d (d^2 = 40 / R); the training data gives the prior.
const priorOdds = p => Math.log(p / (1 - p)), squash = x => 1 / (1 + Math.exp(-x));
const evidence = R => 40 / R;
// How often does a sample show the lesion? Average over the noise of the scan.
function shown(there, R, p) {
  const e = evidence(R), d = Math.sqrt(e);
  let s = 0, w = 0;
  for (let z = -4; z <= 4.001; z += 0.1) { const g = Math.exp(-z * z / 2); s += g * squash(priorOdds(p) + (there ? e : -e) / 2 + d * z); w += g; }
  return s / w;
}
const spBase = phantom(KN), spLesion = spot(KN, 93, 62, 5, 0.22);

demo("samples", {
  controls: [
    { type: "select", key: "p", label: "Patients with such a lesion in the training data", value: "0.5", options: [["0.02", "2 of 100"], ["0.1", "10 of 100"], ["0.5", "50 of 100"]] },
    { type: "range", key: "R", label: "Acceleration", min: 1, max: 30, step: 1, value: 14, fmt: v => "x" + v },
    { type: "check", key: "t", label: "This patient has the lesion", value: false },
    { type: "button", key: "again", label: "Scan again" },
  ],
  draw(v, out) {
    const p = parseFloat(v.p), e = evidence(v.R), r = rng(506 + 7 * v.again), z = r.normal(), post = squash(priorOdds(p) + (v.t ? e : -e) / 2 + Math.sqrt(e) * z);
    const has = Array.from({ length: 6 }, () => r() < post), n = has.filter(Boolean).length;
    images(out, has.map((b, i) => ({ w: KN, h: KN, data: b ? plus(spBase, spLesion) : spBase, lo: 0, hi: 0.6, size: 112, label: `Sample ${i + 1}${b ? ": lesion" : ""}` })));
    const Rs = Array.from({ length: 59 }, (_, i) => 1 + i * 0.5);
    xy(out, { height: 270, xmin: 1, xmax: 30, ymin: 0, ymax: 1.02, xlabel: "acceleration", ylabel: "samples that show the lesion", yfmt: y => pct(y), xticks: [1, 5, 10, 15, 20, 25, 30], vlines: [{ x: v.R, color: C.fg, label: "you" }], hlines: [{ y: p, label: p > 0.4 ? "share in the training data" : "" }],
      series: [{ name: "patients who have the lesion", color: C.red, points: Rs.map(x => [x, shown(true, x, p)]) }, { name: "patients who don't", color: C.blue, points: Rs.map(x => [x, shown(false, x, p)]) }] });
    const right = v.t ? n : 6 - n;
    say(out, `<b>${n} of 6 samples show the lesion. This patient ${v.t ? "has it" : "doesn't have it"}, so ${6 - right} of 6 are ${v.t ? "missing a real lesion" : "showing an invented one"}.</b> Every sample fits the measured data and looks perfect. The average of many samples would show the lesion at ${pct(post)} of its strength.`);
    note(out, "Set the acceleration to 1, then to 30. With little data, both curves run towards the share of lesions in the training data: the prior answers, not the patient.");
  },
});
