// Lesson 5 demos. All images, people and deformations are made up for illustration.
const illus = (out, text) => h("p", { class: "illus" }, out, "Illustrative numbers. " + (text || ""));
function numberTable(out, head, rows) {
  const row = (tag, r) => "<tr>" + r.map(x => `<${tag}>${x}</${tag}>`).join("") + "</tr>";
  return h("table", {}, out, `<thead>${row("th", head)}</thead><tbody>${rows.map(r => row("td", r)).join("")}</tbody>`);
}
// Cubic B-spline bump (width 4 spacings) and its slope; t is the distance to the control point in spacings.
const bspline = t => { const a = Math.abs(t); return a >= 2 ? 0 : a >= 1 ? (2 - a) ** 3 / 6 : (4 - 6 * a * a + 3 * a ** 3) / 6; };
const bslope = t => { const a = Math.abs(t), s = t < 0 ? -1 : 1; return a >= 2 ? 0 : a >= 1 ? -s * (2 - a) ** 2 / 2 : s * (-2 * a + 1.5 * a * a); };

// ---- 1. a grid of control points deforms an image
{
  const n = 96, head = phantom(n), pts = new Map(), root = "ffd"; // pts: "row,col" -> [dx, dy] in pixels
  let picked = "3,3", lastSpacing = "16", lastReset = 0, ffd = null;
  const key = (r, c) => r + "," + c, list = () => Array.from(pts, ([k, d]) => [...k.split(",").map(Number), ...d]).filter(p => p[2] || p[3]);
  pts.set(picked, [26, -12]);
  const sync = () => { // show the chosen point's shift on the sliders
    const d = pts.get(picked) || [0, 0], inputs = need(root).querySelectorAll(".controls input[type=range]");
    d.forEach((x, i) => { inputs[i].value = x; inputs[i].parentElement.querySelector("b").textContent = Math.round(x) + " px"; ffd.values[i ? "dy" : "dx"] = Math.round(x); });
  };
  const g = new Float64Array(6); // displacement and its slopes at one point: u, w, ux, uy, wx, wy
  const at = (x, y, s, moved) => {
    g.fill(0);
    for (const p of moved) {
      const tx = x / s - p[1], ty = y / s - p[0];
      if (Math.abs(tx) >= 2 || Math.abs(ty) >= 2) continue;
      const bx = bspline(tx), by = bspline(ty), gx = bslope(tx) * by / s, gy = bx * bslope(ty) / s;
      g[0] += p[2] * bx * by; g[1] += p[3] * bx * by; g[2] += p[2] * gx; g[3] += p[2] * gy; g[4] += p[3] * gx; g[5] += p[3] * gy;
    }
    return (1 + g[2]) * (1 + g[5]) - g[3] * g[4]; // the determinant
  };
  ffd = demo(root, {
    controls: [
      { type: "range", key: "dx", label: "Chosen point: right", min: -40, max: 40, step: 1, value: 26, fmt: v => v + " px" },
      { type: "range", key: "dy", label: "down", min: -40, max: 40, step: 1, value: -12, fmt: v => v + " px" },
      { type: "select", key: "s", label: "Space between control points", options: [["12", "12 px (fine)"], ["16", "16 px"], ["24", "24 px (coarse)"]], value: "16" },
      { type: "button", key: "reset", label: "Put all points back" },
    ],
    draw(v, out) {
      const s = parseFloat(v.s), k = Math.round(n / s) + 1;
      if (v.s !== lastSpacing) { const d = [v.dx, v.dy]; pts.clear(); picked = key(Math.round(n / 2 / s), Math.round(n / 2 / s)); pts.set(picked, d); lastSpacing = v.s; }
      else if (v.reset !== lastReset) { pts.clear(); lastReset = v.reset; if (ffd) { sync(); v.dx = 0; v.dy = 0; } }
      else pts.set(picked, [v.dx, v.dy]);
      const moved = list(), row = h("div", { class: "row" }, out), a = h("div", {}, row), b = h("div", {}, row), S = 3.4, off = 22, W = n * S + 2 * off;
      const svg = mk("svg", { viewBox: `0 0 ${W} ${W}`, role: "img", "aria-label": "deformed grid with control points" }, a);
      const step = 4, m = n / step, node = [], P = q => `${(off + q[0] * S).toFixed(1)},${(off + q[1] * S).toFixed(1)}`;
      for (let r = 0; r <= m; r++) for (let c = 0; c <= m; c++) { at(c * step, r * step, s, moved); node.push([c * step + g[0], r * step + g[1]]); }
      let lo = Infinity, hi = -Infinity, folded = 0;
      for (let r = 0; r < m; r++) for (let c = 0; c < m; c++) {
        const q = at((c + 0.5) * step, (r + 0.5) * step, s, moved), i = r * (m + 1) + c;
        lo = Math.min(lo, q); hi = Math.max(hi, q); if (q <= 0) folded++;
        const fill = q <= 0 ? C.red : q < 1 ? C.blue : C.orange, o = q <= 0 ? 0.95 : Math.min(0.75, Math.abs(q - 1) * 0.8);
        mk("polygon", { points: [node[i], node[i + 1], node[i + m + 2], node[i + m + 1]].map(P).join(" "), style: `fill:${fill};fill-opacity:${o.toFixed(2)};stroke:var(--muted);stroke-width:.5` }, svg);
      }
      for (let r = 0; r < k; r++) for (let c = 0; c < k; c++) {
        const d = pts.get(key(r, c)) || [0, 0], x = off + (c * s + d[0]) * S, y = off + (r * s + d[1]) * S, on = key(r, c) === picked;
        if (d[0] || d[1]) mk("line", { x1: off + c * s * S, y1: off + r * s * S, x2: x, y2: y, style: `stroke:${C.fg};stroke-width:1.6` }, svg);
        const dot = mk("circle", { cx: x, cy: y, r: on ? 8 : 5, style: `fill:${on ? C.fg : "var(--card)"};stroke:${C.fg};stroke-width:1.5;cursor:grab;touch-action:none` }, svg);
        dot.addEventListener("pointerdown", ev => {
          ev.preventDefault();
          picked = key(r, c);
          const f = W / svg.getBoundingClientRect().width / S, x0 = ev.clientX, y0 = ev.clientY, d0 = (pts.get(picked) || [0, 0]).slice();
          const go = e => { pts.set(picked, [clamp(Math.round(d0[0] + (e.clientX - x0) * f), -40, 40), clamp(Math.round(d0[1] + (e.clientY - y0) * f), -40, 40)]); sync(); ffd.redraw(); };
          const stop = () => { removeEventListener("pointermove", go); removeEventListener("pointerup", stop); removeEventListener("pointercancel", stop); };
          addEventListener("pointermove", go); addEventListener("pointerup", stop); addEventListener("pointercancel", stop);
          go(ev);
        });
      }
      // The picture is pushed along with the grid: every pixel is split into 3 x 3 parts that are carried to their new place.
      const sum = new Float64Array(n * n), hits = new Float64Array(n * n), fold = new Uint8Array(n * n);
      for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
        const det = at(c + 0.5, r + 0.5, s, moved), v0 = head[r * n + c];
        for (let q = 0; q < 9; q++) {
          const a1 = (q % 3 - 1) / 3, b1 = (Math.floor(q / 3) - 1) / 3, X = Math.floor(c + 0.5 + a1 + g[0] + g[2] * a1 + g[3] * b1), Y = Math.floor(r + 0.5 + b1 + g[1] + g[4] * a1 + g[5] * b1);
          if (X < 0 || Y < 0 || X >= n || Y >= n) continue;
          const j = Y * n + X; sum[j] += v0; hits[j]++; if (det <= 0) fold[j] = 1;
        }
      }
      images(b, [{ w: n, h: n, data: sum.map((x, i) => hits[i] ? x / hits[i] : 0), lo: 0, hi: 0.6, size: 330, label: "The image after the deformation (red: folded)", rgb: i => fold[i] ? [217, 0, 18] : null }]);
      legend(out, [{ name: "shrinks", color: C.blue }, { name: "grows", color: C.orange }, { name: "folds over", color: C.red }]);
      const free = 2 * (k + 2) ** 2; // the grid needs one extra row and column of control points on each side
      say(out, folded ? `<b>The grid folds: the smallest determinant is ${lo.toFixed(2)}.</b> In the red cells, tissue lies on top of other tissue. No body does this.`
        : `<b>Smallest determinant ${lo.toFixed(2)}, largest ${hi.toFixed(2)}.</b> ${moved.length ? `Somewhere the tissue shrinks to ${pct(lo)} of its area, elsewhere it grows to ${pct(hi)}.` : "Nothing has moved yet: every small piece keeps its size."}`);
      say(out, `With this spacing, the whole deformation is described by ${free} numbers. A free arrow for each of the ${n * n} pixels would need ${2 * n * n}.`);
      illus(out, "Drag any point, or click it and use the sliders. With 16 px between the points, a single point folds the grid when it is pushed sideways by more than 36 px. Two neighbours that are pushed towards each other fold it much earlier: try 22 px each. With 24 px between the points, one point needs both sliders at their limit.");
    },
  });
}

// ---- 2. three similarity measures over a shift
{
  const n = 64, inside = (x, y, a, b, x0 = 0, y0 = 0) => ((x - x0) / a) ** 2 + ((y - y0) / b) ** 2 <= 1;
  // Tissue map: 0 air, 1 bone, 2 brain, 3 fluid, 4 a small spot
  const tissue = Uint8Array.from({ length: n * n }, (_, i) => { const x = (2 * (i % n) + 1) / n - 1, y = 1 - (2 * Math.floor(i / n) + 1) / n; return !inside(x, y, 0.66, 0.86) ? 0 : !inside(x, y, 0.52, 0.72) ? 1 : inside(x, y, 0.09, 0.27, 0.17, 0.05) || inside(x, y, 0.09, 0.27, -0.17, 0.05) ? 3 : inside(x, y, 0.09, 0.08, 0.27, -0.42) ? 4 : 2; });
  const scores = (F, M, sh, bins = 16) => { // only where both images have pixels after the shift
    const from = Math.max(0, -sh), to = Math.min(n, n - sh), N = n * (to - from), J = new Float64Array(bins * bins), pa = new Float64Array(bins), pb = new Float64Array(bins), bin = x => clamp(Math.floor(x * bins), 0, bins - 1);
    let ssd = 0, a = 0, b = 0, aa = 0, bb = 0, ab = 0, mi = 0;
    for (let r = 0; r < n; r++) for (let c = from; c < to; c++) {
      const f = F[r * n + c], m = M[r * n + c + sh];
      ssd += (f - m) ** 2; a += f; b += m; aa += f * f; bb += m * m; ab += f * m; J[bin(f) * bins + bin(m)]++;
    }
    for (let i = 0; i < bins; i++) for (let j = 0; j < bins; j++) { J[i * bins + j] /= N; pa[i] += J[i * bins + j]; pb[j] += J[i * bins + j]; }
    for (let i = 0; i < bins; i++) for (let j = 0; j < bins; j++) if (J[i * bins + j]) mi += J[i * bins + j] * Math.log2(J[i * bins + j] / (pa[i] * pb[j]));
    return { ssd: ssd / N, cc: (ab / N - a * b / N / N) / Math.sqrt((aa / N - (a / N) ** 2) * (bb / N - (b / N) ** 2)), mi, J };
  };
  const scan = [0.05, 0.9, 0.4, 0.25, 0.55], look = { same: scan, inverted: scan.map(x => 0.95 - x), other: [0.05, 0.12, 0.6, 0.9, 0.3] }; // gray value of each tissue
  demo("shiftcurve", {
    controls: [
      { type: "select", key: "k", label: "Second image", options: [["same", "same kind of scan"], ["inverted", "inverted contrast"], ["other", "other scanner type (bone dark, brain bright)"]], value: "inverted" },
      { type: "range", key: "sh", label: "Shift", min: -16, max: 16, step: 1, value: 6, fmt: v => v + " px" },
      { type: "range", key: "noise", label: "Noise", min: 0, max: 0.3, step: 0.02, value: 0.04 },
    ],
    draw(v, out) {
      const r = rng(509), F = Float64Array.from(tissue, t => scan[t] + v.noise * r.normal()), M = Float64Array.from(tissue, t => look[v.k][t] + v.noise * r.normal());
      const xs = Array.from({ length: 33 }, (_, i) => i - 16), all = xs.map(x => scores(F, M, x)), now = scores(F, M, v.sh);
      images(out, [{ w: n, h: n, data: F, lo: 0, hi: 1, size: 170, label: "Fixed image" }, { w: n, h: n, data: M.map((_, i) => { const c = i % n + v.sh; return c < 0 || c >= n ? 0 : M[i - i % n + c]; }), lo: 0, hi: 1, size: 170, label: `Moving image, shifted by ${v.sh} px` },
        { w: 16, h: 16, data: now.J.map(x => Math.log10(1 + 3000 * x)), size: 170, label: "How often each pair of gray values meets (rows: fixed, columns: moving)" }]);
      const unit = (q, good) => { const lo = Math.min(...q), hi = Math.max(...q); return q.map(x => good > 0 ? (x - lo) / (hi - lo) : (hi - x) / (hi - lo)); };
      const S = [["squared differences", C.red, unit(all.map(a => a.ssd), -1)], ["correlation", C.blue, unit(all.map(a => a.cc), 1)], ["mutual information", C.orange, unit(all.map(a => a.mi), 1)]];
      xy(out, { height: 260, xmin: -16, xmax: 16, ymin: 0, ymax: 1.03, yticks: [0, 0.5, 1], xlabel: "shift of the moving image (pixels), 0 is correct", ylabel: "match (best = 1)", vlines: [{ x: v.sh, color: C.fg }], series: S.map(([name, color, q], j) => ({ name, color, width: j ? 2.5 : 7, opacity: j ? 1 : 0.5, points: xs.map((x, i) => [x, q[i]]) })) });
      const best = S.map(q => xs[q[2].indexOf(1)]);
      numberTable(out, ["", "Squared differences", "Correlation", "Mutual information"], [["value at this shift", now.ssd.toFixed(3), now.cc.toFixed(2), now.mi.toFixed(2) + " bit"], ["would stop at", ...best.map(b => (b > 0 ? "+" : "") + b + " px" + (b === 0 ? " (correct)" : ""))]]);
      const wrong = S.filter((_, i) => Math.abs(best[i]) > 1).map(q => q[0]);
      say(out, wrong.length ? `<b>${wrong.length === 3 ? "All three" : wrong.join(" and ")[0].toUpperCase() + wrong.join(" and ").slice(1)} would choose a wrong position.</b> ${best[2] === 0 ? "Mutual information finds the right one: it only asks whether one gray value predicts the other." : ""}` : "<b>All three find the right position.</b> When both images are of the same kind, the simplest measure is good enough.");
      illus(out, "Move the shift to 0 and watch the third picture: when the images fit, the pairs fall into a few bright cells. Then switch through the three kinds of images. The first two curves lie almost on top of each other: for a plain shift, they judge nearly the same way.");
    },
  });
}

// ---- 3. smoothness: matching the image is not the same as finding the truth (1D)
{
  const L = 121, sp = 4, K = (L - 1) / sp + 4, xs = Array.from({ length: L }, (_, i) => i);
  const g = (x, m, s) => Math.exp(-((x - m) ** 2) / (2 * s * s)), tissue = x => 0.9 * g(x, 24, 5) + 0.6 * g(x, 48, 4) + 0.8 * g(x, 92, 7), truth = x => 6 * g(x, 28, 16) - 5 * g(x, 90, 16);
  // Every position is reached by four control points: the first of them, the four weights and their slopes.
  const first = xs.map(x => Math.floor(x / sp)), wt = new Float64Array(4 * L), ws = new Float64Array(4 * L);
  for (const x of xs) for (let j = 0; j < 4; j++) { const t = x / sp - (first[x] + j) + 1; wt[4 * x + j] = bspline(t); ws[4 * x + j] = bslope(t) / sp; }
  const spread = (p, w) => { const o = new Float64Array(L); for (let i = 0; i < L; i++) for (let j = 0; j < 4; j++) o[i] += p[first[i] + j] * w[4 * i + j]; return o; };
  const smooth = (noise, r) => { const e = Array.from({ length: L + 8 }, () => r.normal()); return xs.map(i => noise * (e[i] + 2 * e[i + 1] + 3 * e[i + 2] + 2 * e[i + 3] + e[i + 4]) / 4.36); };
  const interp = (m, x) => { const q = clamp(x, 0, L - 1.001), i = Math.floor(q); return m[i] + (q - i) * (m[i + 1] - m[i]); };
  function register(F, M, lam) { // Adam on the control points: squared differences plus lam times the bending of u
    const p = new Float64Array(K), m1 = new Float64Array(K), m2 = new Float64Array(K);
    for (let it = 1; it <= 400; it++) {
      const u = spread(p, wt), G = new Float64Array(K);
      for (let i = 0; i < L; i++) { const x = i + u[i], e = interp(M, x) - F[i], d = (interp(M, x + 0.5) - interp(M, x - 0.5)); for (let j = 0; j < 4; j++) G[first[i] + j] += 2 * e * d * wt[4 * i + j]; }
      for (let k = 1; k < K - 1; k++) { const c = p[k - 1] - 2 * p[k] + p[k + 1]; G[k - 1] += 2 * lam * c; G[k] -= 4 * lam * c; G[k + 1] += 2 * lam * c; }
      for (let k = 0; k < K; k++) { m1[k] = 0.9 * m1[k] + 0.1 * G[k]; m2[k] = 0.99 * m2[k] + 0.01 * G[k] ** 2; p[k] -= 0.08 * (m1[k] / (1 - 0.9 ** it)) / (Math.sqrt(m2[k] / (1 - 0.99 ** it)) + 1e-9); }
    }
    return { u: Array.from(spread(p, wt)), slope: Array.from(spread(p, ws), x => 1 + x) };
  }
  demo("smooth", {
    controls: [
      { type: "range", key: "l", label: "Weight of smoothness", min: -5, max: 2, step: 0.25, value: -4, fmt: v => (10 ** v).toPrecision(1) },
      { type: "range", key: "noise", label: "Noise in both scans", min: 0, max: 0.12, step: 0.01, value: 0.05 },
      { type: "button", key: "again", label: "New noise" },
    ],
    draw(v, out) {
      const r = rng(509 + v.again), e1 = smooth(v.noise, r), e2 = smooth(v.noise, r); // fixed(x) = tissue(x + truth(x)): the moving scan holds the same tissue elsewhere
      const F = xs.map((x, i) => tissue(x + truth(x)) + e1[i]), M = xs.map((x, i) => tissue(x) + e2[i]), { u, slope } = register(F, M, 10 ** v.l), warped = xs.map(i => interp(M, i + u[i]));
      const mse = Math.sqrt(xs.reduce((s, i) => s + (F[i] - warped[i]) ** 2, 0) / L), before = Math.sqrt(xs.reduce((s, i) => s + (F[i] - M[i]) ** 2, 0) / L), err = xs.reduce((s, x, i) => s + Math.abs(u[i] - truth(x)), 0) / L, lo = Math.min(...slope);
      xy(out, { height: 210, xmin: 0, xmax: 120, ymin: -0.25, ymax: 1.25, yticks: [0, 0.5, 1], xlabel: "", ylabel: "brightness", series: [{ name: "first scan", color: C.gray, points: xs.map(i => [i, F[i]]) }, { name: "second scan", color: C.blue, dash: true, width: 1.8, points: xs.map(i => [i, M[i]]) }, { name: "second scan after registration", color: C.red, points: xs.map(i => [i, warped[i]]) }] });
      xy(out, { height: 230, xmin: 0, xmax: 120, ymin: -14, ymax: 14, xlabel: "position (mm)", ylabel: "displacement (mm)", series: [{ name: "true displacement", color: C.fg, dash: true, points: xs.map(i => [i, truth(i)]) }, { name: "found displacement", color: C.red, points: xs.map(i => [i, u[i]]) }] });
      numberTable(out, ["Difference between the scans", "Error of the displacement (needs the truth)", "Smallest determinant"], [[`${mse.toFixed(3)} (before: ${before.toFixed(3)})`, `${err.toFixed(1)} mm on average`, `${lo.toFixed(2)}${lo <= 0 ? " (folds)" : ""}`]]);
      say(out, lo <= 0 || (v.l <= -2.5 && v.noise > 0.02) ? `<b>The images match very well, and the displacement is wrong by ${err.toFixed(1)} mm on average.</b> With so little smoothness, the method also explains the noise by moving tissue.`
        : v.l >= 1 ? "<b>Too stiff: the displacement is almost a straight line,</b> so it can't follow two regions that move in opposite directions." : v.noise < 0.015 ? `<b>Clean scans: the average error is only ${err.toFixed(1)} mm.</b> Without noise, a good match does mean a good answer. Real scans have noise.` : `<b>A smooth displacement with an average error of ${err.toFixed(1)} mm.</b> The images match less well than with no smoothness, and still this is the better answer.`);
      illus(out, "Move the first slider slowly from left to right. The difference between the scans only gets worse. The error of the displacement first falls, then rises. In a real patient you see only the first number.");
    },
  });
}

// ---- 4. an average of many heads, and one new patient
{
  // The head model as a list of ellipses: value, half width, half height, centre x, centre y, angle
  const parts = [[1, .69, .92, 0, 0, 0], [-.7, .62, .85, 0, 0, 0], [-.22, .1, .3, .2, .05, -18], [-.22, .1, .3, -.2, .05, 18], [.2, .2, .13, 0, -.5, 0], [.15, .09, .09, .38, -.28, 0], [.15, .09, .09, -.38, -.28, 0]];
  const flat = parts.map(([A, a, b, x0, y0, deg]) => [A, 1 / a, 1 / b, x0, y0, Math.cos(deg * Math.PI / 180), Math.sin(deg * Math.PI / 180)]);
  const value = (x, y) => { let s = 0; if ((x / .69) ** 2 + (y / .92) ** 2 > 1) return 0; for (const q of flat) { const dx = x - q[3], dy = y - q[4], u = (dx * q[5] + dy * q[6]) * q[1], w = (dy * q[5] - dx * q[6]) * q[2]; if (u * u + w * w <= 1) s += q[0]; } return s; };
  const n = 64, spot = [0.42, 0.22, 0.09];
  const grain = (r => Float64Array.from({ length: 9973 }, () => 0.03 * r.normal()))(rng(510)); // a pool of noise, read from a new place for each person
  const soften = d => { const o = new Float64Array(n * n), w = [1, 2, 1]; for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) { let s = 0; for (let y = -1; y < 2; y++) for (let x = -1; x < 2; x++) s += w[y + 1] * w[x + 1] * d[clamp(r + y, 0, n - 1) * n + clamp(c + x, 0, n - 1)]; o[r * n + c] = s / 16; } return o; };
  demo("atlas", {
    controls: [
      { type: "select", key: "how", label: "Before averaging, align", options: [["none", "nothing"], ["affine", "position, angle and size"], ["full", "the local shape as well"]], value: "affine" },
      { type: "range", key: "people", label: "People", min: 3, max: 30, step: 1, value: 20 },
      { type: "range", key: "err", label: "Error of the registration", min: 0, max: 4, step: 0.5, value: 0.5, fmt: v => v + " px" },
    ],
    draw(v, out) {
      const r = rng(509), N = v.people + 1, sum = new Float64Array(n * n), sq = new Float64Array(n * n), img = new Float64Array(n * n);
      let last = img, one = img;
      for (let p = 0; p < N; p++) { // the last one is the new patient
        const q = p === N - 1 ? [.8, -.7, .6, -.8, .7, .8, .5, -.7, .8, 1, .8, -.7, 2, .3] : Array.from({ length: 14 }, () => r.normal()), on = v.how === "none" ? 1 : 0, loc = v.how === "full" ? 0 : 1, e = v.err * 2 / n * (v.how === "none" ? 0 : 1);
        const ang = on * 0.1 * q[0], sx = 1 + on * 0.06 * q[1], sy = 1 + on * 0.06 * q[2], tx = on * 0.05 * q[3] + e * q[10] * 0.7, ty = on * 0.05 * q[4] + e * q[11] * 0.7;
        for (let i = 0; i < n * n; i++) {
          const x = (2 * (i % n) + 1) / n - 1, y = 1 - (2 * Math.floor(i / n) + 1) / n;
          let X = (Math.cos(ang) * x - Math.sin(ang) * y) * sx + tx, Y = (Math.sin(ang) * x + Math.cos(ang) * y) * sy + ty;
          X += loc * 0.045 * (q[5] * Math.sin(3 * y + q[6]) + q[7] * Math.sin(5 * x + q[12])); Y += loc * 0.045 * (q[8] * Math.sin(3 * x + q[9]) + q[7] * Math.cos(4 * y + q[13]));
          let z = value(X, Y);
          if (p === N - 1 && Math.hypot(X - spot[0], Y - spot[1]) < spot[2]) z += 0.22;
          z += grain[(i + p * 1231) % 9973];
          img[i] = z;
        }
        const d = soften(img);
        if (p === N - 1) last = d; else for (let i = 0; i < n * n; i++) { sum[i] += d[i]; sq[i] += d[i] * d[i]; }
        if (!p) one = d;
      }
      const P = v.people, mean = sum.map(x => x / P), sd = sq.map((x, i) => Math.sqrt(Math.max(0, x / P - mean[i] ** 2) * P / Math.max(1, P - 1))), z = last.map((x, i) => (x - mean[i]) / Math.sqrt((sd[i] ** 2 + 0.03 ** 2) * (1 + 1 / P)));
      images(out, [{ w: n, h: n, data: one, lo: 0, hi: 0.75, size: 180, label: "One person" }, { w: n, h: n, data: mean, lo: 0, hi: 0.75, size: 180, label: `Average of ${P} people` }, { w: n, h: n, data: sd, lo: 0, hi: 0.3, size: 180, label: "Differences between the people (bright: large)" },
        { w: n, h: n, data: last, lo: 0, hi: 0.75, size: 180, label: "New patient. Red: more than 3 standard deviations from the average", rgb: i => Math.abs(z[i]) > 3 ? [217, 0, 18] : null }]);
      let hit = 0, area = 0, other = 0;
      for (let i = 0; i < n * n; i++) { const x = (2 * (i % n) + 1) / n - 1, y = 1 - (2 * Math.floor(i / n) + 1) / n, d = Math.hypot(x - spot[0], y - spot[1]); if (d < spot[2] * 0.9) { area++; if (z[i] > 3) hit++; } else if (d > spot[2] * 2.4 && Math.abs(z[i]) > 3) other++; }
      say(out, `<b>The new patient has a small bright lesion on the right. ${hit / area > 0.6 ? "The comparison finds it" : hit / area > 0.15 ? "The comparison finds a part of it" : "The comparison misses it"}: ${pct(hit / area)} of its pixels are marked,</b> and ${other} pixels elsewhere.`);
      say(out, v.how === "none" ? "Without alignment, the average is blurred. The spread between people is large everywhere near an edge, and it hides the lesion." : v.how === "affine" ? "The skull is sharper now. Inside, the folds and chambers of each person still lie in different places." : "The average looks like one real head. The spread is small, so a small lesion stands out.");
      illus(out, "Go through the three kinds of alignment. With the best one, make the registration worse with the last slider: at an error of 3 px, less than half of the lesion is still found. Here the true deformations are known. In real life, they have to be estimated.");
    },
  });
}
