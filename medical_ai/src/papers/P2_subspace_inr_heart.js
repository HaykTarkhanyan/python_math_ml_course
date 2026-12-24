// P2 demos: an artificial heart made of ellipses. Its size over time is known, so every picture can be compared with the truth.
{
  const TR = 0.0023, turn = 23.6 * Math.PI / 180; // seconds per spoke and the angle between two spokes, as in the paper
  // Beats: [start in s, strength]. Contraction 0.3 s, relaxation 0.2 s, then rest until the next beat.
  const rhythm = { even: Array.from({ length: 14 }, (_, i) => [0.8 * i, 1]), odd: [[0, 1], [0.92, 1.05], [1.44, 0.45], [2.62, 1.2], [3.38, 0.85], [3.92, 0.5], [5.02, 1.15], [5.8, 0.9], [6.34, 0.5], [7.5, 1.2], [8.3, 0.9], [8.86, 0.55], [10, 1.15], [10.8, 1]] };
  function squeeze(t, beats) { // 0: full heart, about 1: contracted
    let b = beats[0];
    for (const q of beats) if (q[0] <= t) b = q;
    const s = t - b[0];
    return b[1] * (s < 0 ? 0 : s < 0.3 ? (1 - Math.cos(Math.PI * s / 0.3)) / 2 : s < 0.5 ? (1 + Math.cos(Math.PI * (s - 0.3) / 0.2)) / 2 : 0);
  }
  // Ellipses [brightness, half width, half height, x, y] for a contraction q, a breath b and a flutter f. The image is 2 wide.
  const parts = (q, b = 0, f = 0) => [[0.35, 0.94, 0.8, 0, 0], [0.25, 0.34, 0.2, -0.35, -0.5 + 0.5 * b], [-0.2, 0.44 - 0.03 * q, 0.44 - 0.03 * q, 0.12, 0.1 + b], [0.7, 0.3 - 0.12 * q, 0.3 - 0.12 * q, 0.12, 0.1 + b],
    [0.4, 0.13 - 0.05 * q, 0.3 - 0.06 * q, -0.45 + 0.04 * q, 0.12 + b], ...(f === null ? [] : [[-0.45, 0.05, 0.05, 0.12 + 0.07 * f, 0.1 + b]])];

  // ---- 1. how many spokes for one picture?
  const n = 64, D = 96, ramp = i => i === 0 ? 0.25 : i % 2 ? -1 / (Math.PI * i) ** 2 : 0; // filter of the filtered back projection (Ram-Lak)
  const kernel = Float64Array.from({ length: D }, (_, i) => D / 2 * (0.5 * ramp(i) + 0.25 * (ramp(Math.abs(i - 1)) + ramp(i + 1)))); // slightly smoothed
  function addSpoke(img, angle, shapes) { // the shadow of the ellipses in one direction, filtered and smeared back
    const c = Math.cos(angle), s = Math.sin(angle), p = new Float64Array(D), g = new Float64Array(D + 1);
    for (const [A, a, b, x, y] of shapes) {
      const w = a * a * c * c + b * b * s * s, m = x * c + y * s, r = Math.sqrt(w), from = Math.max(0, Math.floor((m - r + 1) * D / 2)), to = Math.min(D - 1, Math.ceil((m + r + 1) * D / 2));
      for (let i = from; i <= to; i++) { const u = (2 * i + 1) / D - 1 - m; if (u * u < w) p[i] += 2 * A * a * b * Math.sqrt(w - u * u) / w; }
    }
    for (let i = 0; i < D; i++) { let q = 0; for (let j = 0; j < D; j++) q += p[j] * kernel[Math.abs(i - j)]; g[i] = q; }
    for (let r = 0, i = 0; r < n; r++) { const y = 1 - (2 * r + 1) / n; for (let k = 0; k < n; k++, i++) { const u = (((2 * k + 1) / n - 1) * c + y * s + 1) * D / 2 - 0.5, j = Math.floor(u); if (j >= 0 && j < D - 1) img[i] += g[j] + (u - j) * (g[j + 1] - g[j]); } }
  }
  const kept = new Map(), keep = (key, make) => { if (!kept.has(key)) kept.set(key, make()); return kept.get(key); };
  const steps = [10, 20, 40, 80, 160];
  function picture(count, how, kind, moment) { // "count" spokes around the moment, or the same number spread over ten beats
    return keep([count, how, kind, moment].join(), () => {
      const beats = rhythm[kind], img = new Float64Array(n * n), start = beats[3][0] + moment;
      for (let k = 0; k < count; k++) {
        const beat = beats[1 + k % 10][0], slot = Math.floor(k / 10) - (count / 10 - 1) / 2;
        const t = how === "live" ? start + (k - (count - 1) / 2) * TR : beat + moment + slot * TR;
        addSpoke(img, k * turn, parts(squeeze(t, beats)));
      }
      const scale = Math.PI / count;
      for (let i = 0; i < n * n; i++) img[i] *= scale;
      return img;
    });
  }
  const still = (kind, moment) => keep("still" + kind + moment, () => { const img = new Float64Array(n * n), q = parts(squeeze(rhythm[kind][3][0] + moment, rhythm[kind])); for (let k = 0; k < 240; k++) addSpoke(img, k * Math.PI / 240, q); return img.map(v => v * Math.PI / 240); });
  const heart = Array.from({ length: n * n }, (_, i) => Math.hypot((2 * (i % n) + 1) / n - 1 - 0.12, 1 - (2 * Math.floor(i / n) + 1) / n - 0.1) < 0.46);
  const miss = (a, b) => { let s = 0, k = 0; for (let i = 0; i < n * n; i++) if (heart[i]) { s += (a[i] - b[i]) ** 2; k++; } return Math.sqrt(s / k); };
  const errors = (how, kind, moment) => steps.map(c => miss(picture(c, how, kind, moment), still(kind, moment)));

  demo("spokes", {
    controls: [
      { type: "range", key: "c", label: "Spokes for one picture", min: 0, max: 4, step: 1, value: 1, fmt: i => `${steps[i]} (${Math.round(steps[i] * 2.3)} ms)` },
      { type: "select", key: "how", label: "Take them from", options: [["live", "one moment (real time)"], ["gated", "ten heartbeats, sorted (gated)"]], value: "live" },
      { type: "select", key: "kind", label: "Rhythm", options: [["even", "regular"], ["odd", "irregular"]], value: "odd" },
      { type: "select", key: "mo", label: "Moment in the beat", options: [["0.15", "while contracting"], ["0.3", "fully contracted"], ["0.6", "at rest"]], value: "0.3" },
    ],
    draw(v, out) {
      const mo = parseFloat(v.mo), count = steps[v.c], live = errors("live", v.kind, mo), gated = errors("gated", v.kind, mo), row = h("div", { class: "row" }, out), a = h("div", {}, row), b = h("div", {}, row);
      images(a, [{ w: n, h: n, data: still(v.kind, mo), lo: 0, hi: 0.95, size: 170, label: "The heart at this moment" }, { w: n, h: n, data: picture(count, v.how, v.kind, mo), lo: 0, hi: 0.95, size: 170, label: `Computed from ${count} spokes` }]);
      const top = 0.18, pts = e => e.map((y, i) => [i, y]), now = (v.how === "live" ? live : gated)[v.c];
      xy(b, { width: 420, height: 250, xmin: -0.2, xmax: 4.2, ymin: 0, ymax: top, xticks: [0, 1, 2, 3, 4], xfmt: i => String(steps[Math.round(i)]), yticks: [0, 0.05, 0.1, 0.15], xlabel: "spokes for one picture", ylabel: "error inside the heart",
        series: [{ name: "real time", color: C.red, points: pts(live), dots: true }, { name: "gated", color: C.blue, points: pts(gated), dots: true }], marks: [{ x: v.c, y: Math.min(now, top), color: C.fg, r: 7 }] });
      const best = steps[live.indexOf(Math.min(...live))], blur = v.how === "live" && count > best, thin = v.how === "live" && count < best;
      say(out, v.how === "gated" ? (v.kind === "even" ? "<b>Gated, regular rhythm:</b> all beats are equal, so ten beats together give one sharp picture. This is why the method became the standard." : mo > 0.5 ? "<b>Gated, irregular rhythm, at rest:</b> between the beats, all hearts look alike, so sorting still works." : "<b>Gated, irregular rhythm:</b> strong and weak beats are mixed into one picture. More spokes don't help, because the spokes don't belong together.")
        : thin ? `<b>Too few spokes:</b> ${Math.round(count * 2.3)} ms is short enough to freeze the heart, but the gaps between the spokes make streaks and noise.` : blur ? `<b>Too many spokes:</b> during ${Math.round(count * 2.3)} ms the heart moves on, and the border of the muscle gets blurred.` : `<b>The best compromise here is ${best} spokes.</b> Fewer make streaks, more make blur.`);
      h("p", { class: "illus" }, out, "An artificial heart, one spoke every 2.3 ms, and the simplest reconstruction, without any prior. Follow the red curve: in the contracted heart, 40 spokes are best, at rest 80, because nothing moves. Then compare with gating. With a regular rhythm, the blue curve falls almost to zero. With an irregular one, it stays above 0.11 at full contraction, no matter how many spokes you take.");
    },
  });

  // ---- 2. a film as a few pictures times a few curves
  const m = 40, T = 64, seconds = 3.2, names = { even: "regular rhythm", odd: "irregular rhythm", breath: "irregular rhythm and breathing", valve: "irregular rhythm and a small fluttering flap" };
  function film(kind) {
    return keep("film" + kind, () => {
      const F = Array.from({ length: T }, (_, k) => {
        const t = (k + 0.5) * seconds / T, q = squeeze(t, rhythm[kind === "even" ? "even" : "odd"]), b = kind === "breath" ? 0.06 * Math.sin(2 * Math.PI * t / 3.6) : 0, shapes = parts(q, b, kind === "valve" ? Math.sin(2 * Math.PI * t / 0.19) : null), d = new Float64Array(m * m);
        for (const [A, a, h0, x, y] of shapes) for (let r = 0; r < m; r++) for (let c = 0; c < m; c++) { const z = Math.hypot(((2 * c + 1) / m - 1 - x) / a, (1 - (2 * r + 1) / m - y) / h0); d[r * m + c] += A / (1 + Math.exp((z - 1) * Math.min(a, h0) * m / 1.1)); }
        return d;
      });
      // Best few curves: the leading eigenvectors of the T x T table of products between frames
      const G = Array.from({ length: T }, () => new Float64Array(T)), K = 8;
      for (let i = 0; i < T; i++) for (let j = i; j < T; j++) { let s = 0; for (let p = 0; p < m * m; p++) s += F[i][p] * F[j][p]; G[i][j] = G[j][i] = s; }
      const r = rng(509), V = Array.from({ length: K }, () => Float64Array.from({ length: T }, () => r.normal()));
      for (let it = 0; it < 60; it++) for (let k = 0; k < K; k++) {
        const w = V[k].map((_, i) => { let s = 0; for (let j = 0; j < T; j++) s += G[i][j] * V[k][j]; return s; });
        for (let l = 0; l < k; l++) { let s = 0; for (let i = 0; i < T; i++) s += w[i] * V[l][i]; for (let i = 0; i < T; i++) w[i] -= s * V[l][i]; }
        const len = Math.hypot(...w) || 1;
        for (let i = 0; i < T; i++) V[k][i] = w[i] / len;
      }
      const maps = V.map(v => { const d = new Float64Array(m * m); for (let i = 0; i < T; i++) for (let p = 0; p < m * m; p++) d[p] += v[i] * F[i][p]; return d; });
      return { F, V, maps };
    });
  }
  function rebuilt(kind, K, frame) { const { V, maps } = film(kind), d = new Float64Array(m * m); for (let k = 0; k < K; k++) for (let p = 0; p < m * m; p++) d[p] += V[k][frame] * maps[k][p]; return d; }
  const flap = Array.from({ length: m * m }, (_, p) => Math.hypot((2 * (p % m) + 1) / m - 1 - 0.12, 1 - (2 * Math.floor(p / m) + 1) / m - 0.1) < 0.13);
  // Share of the film's changes over time that K components show, in the whole picture or only around the flap
  const shown = (kind, K, near) => keep(["shown", kind, K, near].join(), () => {
    const { F } = film(kind), mean = new Float64Array(m * m);
    let a = 0, b = 0;
    for (const f of F) for (let p = 0; p < m * m; p++) mean[p] += f[p] / T;
    F.forEach((f, i) => { const d = rebuilt(kind, K, i); for (let p = 0; p < m * m; p++) if (!near || flap[p]) { a += (f[p] - d[p]) ** 2; b += (f[p] - mean[p]) ** 2; } });
    return 1 - a / b;
  });

  demo("lowrank", {
    controls: [
      { type: "select", key: "kind", label: "Film", options: Object.entries(names), value: "odd" },
      { type: "range", key: "K", label: "Components", min: 1, max: 8, step: 1, value: 2 },
      { type: "range", key: "i", label: "Time", min: 0, max: T - 1, step: 1, value: 23, fmt: i => ((i + 0.5) * seconds / T).toFixed(2) + " s" },
    ],
    draw(v, out) {
      const { F, V, maps } = film(v.kind), d = rebuilt(v.kind, v.K, v.i), k = Math.min(3, v.K), color = [C.red, C.blue, C.orange], share = shown(v.kind, v.K), sign = V.slice(0, 3).map(q => q.reduce((s, x) => s + x, 0) < 0 ? -1 : 1);
      images(out, [{ w: m, h: m, data: F[v.i], lo: 0, hi: 0.95, size: 170, label: "The film at this time" }, { w: m, h: m, data: d, lo: 0, hi: 0.95, size: 170, label: `Rebuilt from ${v.K} component${v.K > 1 ? "s" : ""}` },
        ...maps.slice(0, k).map((q, j) => { const z = q.map(x => x * sign[j]), hi = Math.max(...z.map(Math.abs)); return { w: m, h: m, data: z, lo: j ? -hi : 0, hi, size: 105, label: `Picture ${j + 1}` }; })]);
      xy(out, { height: 210, xmin: 0, xmax: seconds, ymin: -0.45, ymax: 0.45, yticks: [-0.4, 0, 0.4], xlabel: "time in seconds", ylabel: "curve", vlines: [{ x: (v.i + 0.5) * seconds / T, color: C.fg }],
        series: V.slice(0, k).map((q, j) => ({ name: `curve ${j + 1}`, color: color[j], points: Array.from(q, (y, i) => [(i + 0.5) * seconds / T, y * sign[j]]) })) });
      const full = m * m * T, small = v.K * (m * m + T);
      say(out, `<b>${v.K} component${v.K > 1 ? "s show" : " shows"} ${pct(Math.max(0, share), 1)} of all changes in the film,</b> with ${small.toLocaleString("en-US")} numbers instead of ${full.toLocaleString("en-US")}.` + (v.kind === "valve" ? ` Of the changes around the small flap, ${pct(Math.max(0, shown(v.kind, v.K, true)))} are shown.` : ""));
      h("p", { class: "illus" }, out, "An artificial film, and the best possible components, computed from the complete film. With 2 components, a regular rhythm reaches 97% and an irregular one 95%: only the curves differ. Breathing is a new movement: now you need 4 components for 95%. Then choose the fluttering flap: 2 components show 92% of all changes, but only 6% of the changes around the flap. From 4 on, it is there.");
    },
  });
}
