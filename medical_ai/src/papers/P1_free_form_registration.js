// P1 demo: the cost function of the 1999 paper on a made-up 2D breast, in the browser.
// A picture before contrast agent (fixed) is matched to one after it (moving, the patient has moved). 1 pixel = 2 mm.
// Model: affine map plus cubic B-spline free-form deformation. Cost: -NMI (or squared differences) + lambda * bending. Optimiser: Adam.
// The patient's true movement is known here, so the error and the size of the tumour can be measured.
{
  const n = 64, N = n * n, mm = 2, bins = 24;
  const spot = { x: 38, y: 33, a: 5.2, b: 4.4 }; // the tumour, in pixels
  const cubic = t => { const a = Math.abs(t); return a >= 2 ? 0 : a >= 1 ? (2 - a) ** 3 / 6 : (4 - 6 * a * a + 3 * a ** 3) / 6; };
  const soft = (d, w) => 1 / (1 + Math.exp(d / w)); // 1 inside, 0 outside, a soft border of width w pixels
  const inTumour = (x, y) => Math.hypot((x - spot.x) / spot.a, (y - spot.y) / spot.b) < 1;
  const strands = [[32, 12, 22, 34, 2.2], [32, 12, 30, 40, 2.4], [32, 12, 44, 26, 2], [30, 24, 16, 38, 1.8], [30, 32, 26, 46, 1.8], [40, 22, 50, 38, 1.7], [44, 30, 46, 46, 1.8]]; // gland tissue
  // Gray value of the tissue at a position. "after" = with contrast agent: the tumour lights up, the gland a little.
  function tissue(x, y, after) {
    const inBreast = soft(Math.hypot((x - 32) / 25, (y - 48) / 40) * 30 - 30, 0.8) * soft(y - 56, 0.8), muscle = soft(48.5 + 0.012 * (x - 32) ** 2 - y, 0.8) * soft(y - 56, 0.8);
    let gland = 0;
    for (const [x0, y0, x1, y1, w] of strands) {
      const dx = x1 - x0, dy = y1 - y0, t = clamp(((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy), 0, 1);
      gland = Math.max(gland, soft(Math.hypot(x - x0 - t * dx, y - y0 - t * dy) - w, 0.5));
    }
    const t = soft((Math.hypot((x - spot.x) / spot.a, (y - spot.y) / spot.b) - 1) * 4.8, 0.45);
    let v = 0.72 + 0.05 * Math.sin(x / 5) * Math.cos(y / 6);
    v += gland * ((after ? 0.44 : 0.38) - v);
    v += t * ((after ? 0.95 : 0.38) - v);
    v += muscle * (0.25 - v);
    return 0.04 + inBreast * (v - 0.04);
  }
  // The patient's movement: what is at (x, y) after the movement was at (x, y) - move(x, y) before it. It comes from swirls around
  // three centres (x, y, strength, width), so it bends the tissue without squeezing it.
  const swirl = [[20, 26, -9, 11], [46, 22, 8, 10], [40, 44, 7, 11]];
  function move(x, y, s) {
    let u = 0.55, v = 0.3;
    for (const [a, b, k, w] of swirl) { const dx = (x - a) / w, dy = (y - b) / w, e = k / w * Math.exp(-(dx * dx + dy * dy) / 2); u -= e * dy; v += e * dx; }
    return [s * u, s * v];
  }

  function pictures(shift) {
    const r = rng(509), F = new Float64Array(N), M = new Float64Array(N), truth = new Float64Array(2 * N), breast = new Uint8Array(N);
    for (let i = 0; i < N; i++) {
      const x = i % n, y = (i - x) / n, d = move(x, y, shift);
      F[i] = tissue(x, y, false) + 0.02 * r.normal();
      M[i] = tissue(x - d[0], y - d[1], true) + 0.02 * r.normal();
      let u = d; // the true partner q of (x, y) satisfies q = p + move(q)
      for (let k = 0; k < 12; k++) u = move(x + u[0], y + u[1], shift);
      truth[2 * i] = u[0]; truth[2 * i + 1] = u[1];
      breast[i] = Math.hypot((x - 32) / 25, (y - 48) / 40) < 0.97 && y < 55 ? 1 : 0;
    }
    return { F, M, truth, breast };
  }
  function blur(d) {
    const o = new Float64Array(N), w = [1, 4, 6, 4, 1], a = new Float64Array(N);
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) { let s = 0; for (let k = -2; k < 3; k++) s += w[k + 2] * d[r * n + clamp(c + k, 0, n - 1)]; a[r * n + c] = s / 16; }
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) { let s = 0; for (let k = -2; k < 3; k++) s += w[k + 2] * a[clamp(r + k, 0, n - 1) * n + c]; o[r * n + c] = s / 16; }
    return o;
  }
  // Gray value and slopes of image m at (x, y), bilinear
  const got = new Float64Array(3);
  function sample(m, x, y) {
    x = clamp(x, 0, n - 1.001); y = clamp(y, 0, n - 1.001);
    const c = Math.floor(x), r = Math.floor(y), a = x - c, b = y - r, i = r * n + c, p = m[i], q = m[i + 1], s = m[i + n], t = m[i + n + 1];
    got[0] = (1 - b) * ((1 - a) * p + a * q) + b * ((1 - a) * s + a * t);
    got[1] = (1 - b) * (q - p) + b * (t - s); got[2] = (1 - a) * (s - p) + a * (t - q);
  }
  // Similarity and its slope for every pixel (as a cost: smaller is better)
  function similarity(F, W, how, g) {
    if (how === "ssd") { let s = 0; for (let i = 0; i < N; i++) { const e = W[i] - F[i]; s += e * e; g[i] = 2 * e / N; } return s / N; }
    const J = new Float64Array(bins * bins), pa = new Float64Array(bins), pb = new Float64Array(bins), D = new Float64Array(bins * bins), top = bins - 4;
    const lg = p => p > 1e-12 ? Math.log(p) : 0;
    for (let i = 0; i < N; i++) { // every pixel spreads over 4 bins of the moving image, so the histogram has a slope
      const o = (Math.floor(clamp(F[i], 0, 0.999) * top) + 1) * bins, m = clamp(W[i], 0, 0.999) * top + 1, k = Math.floor(m), t = m - k, r = 1 - t;
      J[o + k - 1] += r * r * r / 6; J[o + k] += (3 * t * t * t - 6 * t * t + 4) / 6; J[o + k + 1] += (3 * r * r * r - 6 * r * r + 4) / 6; J[o + k + 2] += t * t * t / 6;
    }
    let ha = 0, hb = 0, hj = 0;
    for (let a = 0; a < bins; a++) for (let b = 0; b < bins; b++) { const p = J[a * bins + b] /= N; pa[a] += p; pb[b] += p; hj -= p * lg(p); }
    for (let a = 0; a < bins; a++) { ha -= pa[a] * lg(pa[a]); hb -= pb[a] * lg(pb[a]); }
    for (let a = 0; a < bins; a++) for (let b = 0; b < bins; b++) { const p = J[a * bins + b]; D[a * bins + b] = ((ha + hb) * (p > 1e-12 ? Math.log(p) + 1 : -8) - (lg(pb[b]) + 1) * hj) / (hj * hj); }
    for (let i = 0; i < N; i++) {
      const o = (Math.floor(clamp(F[i], 0, 0.999) * top) + 1) * bins, m = clamp(W[i], 0, 0.999) * top + 1, k = Math.floor(m), t = m - k, r = 1 - t;
      g[i] = -(-r * r / 2 * D[o + k - 1] + (1.5 * t * t - 2 * t) * D[o + k] + (2 * r - 1.5 * r * r) * D[o + k + 1] + t * t / 2 * D[o + k + 2]) * top / N;
    }
    return -(ha + hb) / hj;
  }
  // The model: 6 affine numbers and, with a spacing, control points. Returns the displacement of every pixel.
  function grid(sp) {
    const K = Math.ceil((n - 1) / sp) + 3, first = new Int32Array(n), w = new Float64Array(4 * n);
    for (let x = 0; x < n; x++) { first[x] = Math.floor(x / sp); for (let j = 0; j < 4; j++) w[4 * x + j] = cubic(x / sp - (first[x] + j - 1)); }
    return { sp, K, first, w };
  }
  function field(A, P, G, U = new Float64Array(2 * N)) {
    const line = G ? new Float64Array(2 * G.K) : null;
    for (let y = 0; y < n; y++) {
      if (G) { line.fill(0); for (let b = 0; b < 4; b++) { const wy = G.w[4 * y + b], o = 2 * (G.first[y] + b) * G.K; for (let k = 0; k < 2 * G.K; k++) line[k] += wy * P[o + k]; } }
      const Y = (y - 32) / 32;
      for (let x = 0; x < n; x++) {
        const i = 2 * (y * n + x), X = (x - 32) / 32;
        let u = A[0] + A[1] * X + A[2] * Y, v = A[3] + A[4] * X + A[5] * Y;
        if (G) { const f = 2 * G.first[x]; for (let a = 0; a < 4; a++) { const q = G.w[4 * x + a]; u += q * line[f + 2 * a]; v += q * line[f + 2 * a + 1]; } }
        U[i] = u; U[i + 1] = v;
      }
    }
    return U;
  }
  function bend(P, G, lam, g) { // squared second differences of the control points: the bending energy of the paper, on the grid
    const K = G.K, one = (i, j, k, w) => { for (let c = 0; c < 2; c++) { const e = P[2 * i + c] - 2 * P[2 * j + c] + P[2 * k + c]; g[2 * i + c] += 2 * w * e; g[2 * j + c] -= 4 * w * e; g[2 * k + c] += 2 * w * e; } };
    for (let r = 0; r < K; r++) for (let c = 0; c < K; c++) {
      const i = r * K + c, w = lam / (G.sp * G.sp);
      if (c > 0 && c < K - 1) one(i - 1, i, i + 1, w);
      if (r > 0 && r < K - 1) one(i - K, i, i + K, w);
      if (r < K - 1 && c < K - 1) for (let k = 0; k < 2; k++) { const e = P[2 * i + k] - P[2 * (i + 1) + k] - P[2 * (i + K) + k] + P[2 * (i + K + 1) + k]; for (const [q, s] of [[i, 1], [i + 1, -1], [i + K, -1], [i + K + 1, 1]]) g[2 * q + k] += 4 * w * s * e; }
    }
  }
  function descend(img, A, P, G, how, lam, steps, rate) {
    const Q = G ? P : A, L = Q.length, m1 = new Float64Array(L), m2 = new Float64Array(L), g = new Float64Array(N), W = new Float64Array(N), sx = new Float64Array(N), sy = new Float64Array(N);
    const U = new Float64Array(2 * N), z = new Float64Array(L), line = G ? new Float64Array(2 * G.K) : null;
    for (let it = 1; it <= steps; it++) {
      field(A, P, G, U); z.fill(0);
      for (let i = 0; i < N; i++) { const x = i % n; sample(img.M, x + U[2 * i], (i - x) / n + U[2 * i + 1]); W[i] = got[0]; sx[i] = got[1]; sy[i] = got[2]; }
      similarity(img.F, W, how, g);
      for (let y = 0; y < n; y++) {
        if (G) line.fill(0);
        const Y = (y - 32) / 32;
        for (let x = 0; x < n; x++) {
          const i = y * n + x, gx = g[i] * sx[i], gy = g[i] * sy[i];
          if (!G) { const X = (x - 32) / 32; z[0] += gx; z[1] += gx * X; z[2] += gx * Y; z[3] += gy; z[4] += gy * X; z[5] += gy * Y; continue; }
          const f = 2 * G.first[x];
          for (let a = 0; a < 4; a++) { const q = G.w[4 * x + a]; line[f + 2 * a] += q * gx; line[f + 2 * a + 1] += q * gy; }
        }
        if (G) for (let b = 0; b < 4; b++) { const wy = G.w[4 * y + b], o = 2 * (G.first[y] + b) * G.K; for (let k = 0; k < 2 * G.K; k++) z[o + k] += wy * line[k]; }
      }
      if (G && lam) bend(P, G, lam, z);
      const lr = rate * (it > steps * 0.7 ? 0.35 : 1);
      for (let k = 0; k < L; k++) { m1[k] = 0.85 * m1[k] + 0.15 * z[k]; m2[k] = 0.98 * m2[k] + 0.02 * z[k] * z[k]; Q[k] -= lr * (m1[k] / (1 - 0.85 ** it)) / (Math.sqrt(m2[k] / (1 - 0.98 ** it)) + 1e-9); }
    }
  }
  const kept = new Map(), keep = (key, make) => { if (!kept.has(key)) kept.set(key, make()); return kept.get(key); };
  function register(shift, model, how, lam) { // coarse to fine: blurred pictures first, affine before the control points
    const img = keep("p" + shift, () => { const p = pictures(shift); return Object.assign(p, { soft: { F: blur(p.F), M: blur(p.M) } }); }), none = new Float64Array(6);
    if (model === "none") return { img, U: field(none, null, null) };
    const A = keep("a" + shift + how, () => { const a = new Float64Array(6); descend(img.soft, a, null, null, how, 0, 35, 0.15); descend(img, a, null, null, how, 0, 15, 0.05); return a; });
    if (model === "affine") return { img, U: field(A, null, null) };
    const G = grid(parseFloat(model) / mm), P = new Float64Array(2 * G.K * G.K);
    descend(img.soft, A, P, G, how, lam, 30, 0.22);
    descend(img, A, P, G, how, lam, 40, 0.12);
    return { img, U: field(A, P, G) };
  }
  // What only we know: the mean error inside the breast (mm) and the size of the tumour after registration
  function judge(img, U, shift) {
    let e = 0, k = 0, seen = 0, real = 0;
    for (let i = 0; i < N; i++) if (img.breast[i]) { e += Math.hypot(U[2 * i] - img.truth[2 * i], U[2 * i + 1] - img.truth[2 * i + 1]); k++; }
    const at = (x, y) => { x = clamp(x, 0, n - 1.001); y = clamp(y, 0, n - 1.001); const c = Math.floor(x), r = Math.floor(y), a = x - c, b = y - r, i = 2 * (r * n + c), o = [0, 0]; for (let q = 0; q < 2; q++) o[q] = (1 - b) * ((1 - a) * U[i + q] + a * U[i + 2 + q]) + b * ((1 - a) * U[i + 2 * n + q] + a * U[i + 2 * n + 2 + q]); return o; };
    for (let y = 16; y < 54; y += 0.3) for (let x = 20; x < 60; x += 0.3) {
      const u = at(x, y), X = x + u[0], Y = y + u[1], d = move(X, Y, shift);
      if (inTumour(X - d[0], Y - d[1])) seen++;
      if (inTumour(x, y)) real++;
    }
    return { error: e / k * mm, size: seen / real };
  }
  const run = (shift, model, how, lam) => keep([shift, model, how, lam].join(), () => {
    const { img, U } = register(shift, model, how, lam), W = new Float64Array(N);
    for (let i = 0; i < N; i++) { const x = i % n; sample(img.M, x + U[2 * i], (i - x) / n + U[2 * i + 1]); W[i] = got[0]; }
    return { img, U, W, nmi: -similarity(img.F, W, "nmi", new Float64Array(N)), ...judge(img, U, shift) };
  });

  demo("subtract", {
    controls: [
      { type: "select", key: "mv", label: "The patient moved", options: [["0", "not at all"], ["1", "a little (1.5 mm on average)"], ["3", "4 mm on average"], ["5", "7 mm on average"]], value: "3" },
      { type: "select", key: "model", label: "Allowed movement", options: [["none", "none, just subtract"], ["affine", "affine"], ["20", "affine + a control point every 20 mm"], ["10", "affine + a control point every 10 mm"]], value: "10" },
      { type: "select", key: "lam", label: "Smoothness term", options: [["0", "off"], ["0.001", "weak"], ["0.01", "strong"]], value: "0" },
      { type: "select", key: "how", label: "Match by", options: [["nmi", "mutual information (normalised)"], ["ssd", "squared differences"]], value: "nmi" },
    ],
    draw(v, out) {
      const R = run(parseFloat(v.mv), v.model, v.how, parseFloat(v.lam)), { img, U, W } = R, det = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        const x = i % n, y = (i - x) / n, a = x < n - 1 ? i + 1 : i, b = x ? i - 1 : i, c = y < n - 1 ? i + n : i, d = y ? i - n : i, w = a - b, z = (c - d) / n;
        det[i] = (1 + (U[2 * a] - U[2 * b]) / w) * (1 + (U[2 * c + 1] - U[2 * d + 1]) / z) - (U[2 * c] - U[2 * d]) / z * (U[2 * a + 1] - U[2 * b + 1]) / w;
      }
      // In the picture before the contrast agent, tissue takes less room than in the one after it where det > 1. Show the after-picture's change: 1 / det.
      const paint = i => { if (!img.breast[i]) return [40, 42, 48]; const q = clamp((1 / Math.max(0.2, det[i]) - 1) / 0.6, -1, 1), k = Math.abs(q), to = q < 0 ? [0, 51, 160] : [242, 168, 0]; return to.map(z => Math.round(236 + k * (z - 236))); };
      images(out, [{ w: n, h: n, data: img.F, lo: 0, hi: 1, size: 178, label: "Before the contrast agent" }, { w: n, h: n, data: img.M, lo: 0, hi: 1, size: 178, label: "After it. The tumour lights up, and the patient has moved" },
        { w: n, h: n, data: W.map((q, i) => q - img.F[i]), lo: -0.35, hi: 0.6, size: 178, label: "What the doctor looks at: after minus before, once aligned" },
        { w: n, h: n, data: det, size: 178, label: "What the alignment did to the tissue. Blue: squeezed. Orange: stretched", rgb: paint }]);
      const row = (tag, r) => "<tr>" + r.map(q => `<${tag}>${q}</${tag}>`).join("") + "</tr>";
      h("table", {}, out, `<thead>${row("th", ["The program sees", "Only we know: mean error in the breast", "Only we know: size of the tumour in the result"])}</thead><tbody>${row("td", ["NMI " + R.nmi.toFixed(2), R.error.toFixed(1) + " mm", pct(R.size) + " of its true size"])}</tbody>`);
      say(out, R.size < 0.75 ? "<b>The tumour is being erased.</b> The program was told to make the pictures equal, and the tumour is the largest difference." : R.size < 0.93 ? "<b>The difference picture looks clean, but the tumour has become smaller.</b> A radiologist who sees only this picture can't notice it." : R.error > 1.6 ? "<b>Bright and dark edges remain.</b> They come from movement, not from contrast agent, and they can hide a small tumour." : "<b>The tumour stands out and has about its true size.</b>");
      h("p", { class: "illus" }, out, "Artificial pictures, 128 mm wide, with the cost function of the paper. You start with the finest grid. Go back to 20 mm: NMI gets a little worse (1.38 instead of 1.39), but the true error falls from 1.2 to 0.8 mm. With the affine map alone, bright and dark edges appear. Return to 10 mm and switch on the smoothness term. At last, turn it off and match by squared differences: about 13% of the tumour is left.");
    },
  });
}
