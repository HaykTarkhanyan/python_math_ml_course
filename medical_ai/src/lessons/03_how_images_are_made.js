// Lesson 3 demos. Drawn bodies with realistic Hounsfield values and approximate MRI constants; the lesions are invented.
const note = (out, text) => h("p", { class: "illus" }, out, "Illustrative numbers. " + (text || ""));
const inside = (x, y, cx, cy, a, b) => ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 <= 1;

// Buttons that set several sliders or checkboxes at once: presets("demo id", [["Text", {"Control label": value}]])
function presets(id, list) {
  const bar = need(id).querySelector(".controls");
  for (const [text, set] of list) {
    const b = h("button", { type: "button" }, bar);
    b.textContent = text;
    b.addEventListener("click", () => {
      for (const label in set) {
        const box = Array.from(bar.querySelectorAll("input")).find(i => i.getAttribute("aria-label") === label || (i.type === "checkbox" && i.parentElement.textContent.trim() === label));
        if (!box) throw new Error("No control called " + label);
        if (box.type === "checkbox") { box.checked = set[label]; box.dispatchEvent(new Event("change")); } else { box.value = set[label]; box.dispatchEvent(new Event("input")); }
      }
    });
  }
}

// ---------------------------------------------------------------- CT windows
// One axial slice at the height of the liver dome, 160 x 128 pixels, values in Hounsfield units.
const HU = { air: -1000, lung: -850, haze: -600, fat: -100, muscle: 50, liver: 110, spot: 75, blood: 170, bone: 800, hole: 350 };
const CTW = 160, CTH = 128;
const ctClean = (() => {
  const d = new Float64Array(CTW * CTH);
  for (let r = 0; r < CTH; r++) for (let c = 0; c < CTW; c++) {
    const x = (c + 0.5) / CTW * 2.5 - 1.25, y = (r + 0.5) / CTH * 2 - 1; // x to the right of the picture, y down
    let v = HU.air;
    if (inside(x, y, 0, 0, 1.18, 0.88)) v = HU.fat;
    if (inside(x, y, 0, 0, 1.08, 0.79)) v = HU.muscle;
    if (inside(x, y, 0.56, -0.02, 0.43, 0.6)) v = HU.lung;
    if (inside(x, y, -0.56, 0.02, 0.45, 0.62)) v = HU.lung;
    if (inside(x, y, -0.5, -0.08, 0.41, 0.5)) v = HU.liver;
    if (inside(x, y, -0.58, -0.2, 0.09, 0.09)) v = HU.spot;
    if (inside(x, y, 0.62, 0.12, 0.13, 0.13)) v = HU.haze;
    if (inside(x, y, 0.13, 0.32, 0.09, 0.09)) v = HU.blood;
    if (inside(x, y, 0, 0.55, 0.19, 0.16)) v = HU.bone;
    if (inside(x, y, 0.06, 0.55, 0.07, 0.07)) v = HU.hole;
    for (const [a, b] of [[-0.98, -0.3], [-1.02, 0.12], [0.98, -0.3], [1.02, 0.12], [-0.8, -0.56], [0.8, -0.56]]) if (inside(x, y, a, b, 0.035, 0.1)) v = HU.bone;
    d[r * CTW + c] = v;
  }
  return d;
})();
const ctNoisy = (() => { const r = rng(); return ctClean.map(v => v + (v > -990 ? r.normal(0, 14) : r.normal(0, 6))); })();
const grey = (hu, level, width) => clamp((hu - (level - width / 2)) / width, 0, 1) * 255;
const LESIONS = [["hazy spot in the lung", HU.haze, HU.lung], ["dark spot in the liver", HU.spot, HU.liver], ["hole in the bone", HU.hole, HU.bone]];

demo("window", {
  controls: [
    { type: "range", key: "l", label: "Level (centre)", min: -1000, max: 1500, step: 10, value: 1020, fmt: v => v + " HU" },
    { type: "range", key: "w", label: "Width", min: 50, max: 4100, step: 10, value: 4100, fmt: v => v + " HU" },
  ],
  draw(v, out) {
    const row = h("div", { class: "row" }, out), a = h("div", {}, row), b = h("div", {}, row), lo = v.l - v.w / 2, hi = v.l + v.w / 2;
    images(a, [{ w: CTW, h: CTH, data: ctNoisy, lo, hi, size: 350, label: `Black is ${lo} HU and below, white is ${hi} HU and above.` }]);
    const diff = LESIONS.map(([name, x, y]) => ({ name, value: Math.round(Math.abs(grey(x, v.l, v.w) - grey(y, v.l, v.w))) }));
    bars(b, { width: 400, height: 230, min: 0, max: Math.max(66, ...diff.map(d => d.value * 1.1)), groups: ["lung spot", "liver spot", "bone hole"], series: [{ values: diff.map(d => d.value) }], colorOf: g => [C.red, C.blue, C.orange][g], label: "grey levels between each lesion and its surroundings" });
    h("p", {}, b, "Difference between each lesion and the tissue around it, in grey levels (of 255).");
    const seen = diff.filter(d => d.value >= 20).map(d => d.name), gone = diff.filter(d => d.value < 5).map(d => d.name);
    say(out, `<b>${seen.length ? "Easy to see: " + seen.join(", ") + "." : "No lesion is easy to see."}</b> ${gone.length ? "Practically gone: " + gone.join(", ") + "." : ""} One grey level stands for ${(v.w / 255).toFixed(1)} HU.`);
    note(out, "The start position squeezes the whole CT range into 256 grey levels, like a careless export to PNG. Try the buttons: no single window shows all three lesions well.");
  },
});
presets("window", [["Lung window", { "Level (centre)": -600, "Width": 1500 }], ["Liver window", { "Level (centre)": 90, "Width": 150 }], ["Bone window", { "Level (centre)": 500, "Width": 2000 }]]);

// ---------------------------------------------------------------- MRI contrast
// Spin echo with approximate constants at 3 tesla (sources in the text). Lesion values are invented: more water, longer T1 and T2.
const TISSUE = [
  { name: "white matter", pd: 0.7, t1: 832, t2: 79 }, { name: "grey matter", pd: 0.8, t1: 1331, t2: 110 },
  { name: "brain fluid", pd: 1, t1: 4300, t2: 2030 }, { name: "lesion", pd: 0.85, t1: 1400, t2: 160 },
];
const nullTime = tr => TISSUE[2].t1 * (Math.LN2 - Math.log(1 + Math.exp(-tr / TISSUE[2].t1)));
function mrSignal(t, tr, te, flair) {
  const long = flair ? Math.abs(1 - 2 * Math.exp(-nullTime(tr) / t.t1) + Math.exp(-tr / t.t1)) : 1 - Math.exp(-tr / t.t1);
  return t.pd * long * Math.exp(-te / t.t2);
}
const MRN = 128;
const mrMap = (() => { // tissue at 256 x 256 points (four per pixel); 0 to 3: the tissues above, 4: air
  const m = 2 * MRN, d = new Uint8Array(m * m).fill(4);
  for (let r = 0; r < m; r++) for (let c = 0; c < m; c++) {
    const x = (c + 0.5) / m * 2 - 1, y = (r + 0.5) / m * 2 - 1, a = Math.atan2(y / 0.92, x / 0.74), q = Math.hypot(x / 0.74, y / 0.92), u = Math.abs(x), s = Math.abs(y);
    const groove = Math.sin(17 * a) + 0.4 * Math.sin(31 * a + 1); // folds of the brain surface
    let v = 4;
    if (q < 1) v = 2;
    if (q < 0.94) v = 1;
    if (q < 0.94 && q > 0.8 && groove > 1.16) v = 2;
    if (q < 0.77 - 0.045 * groove) v = 0;
    if (u < 0.012 && s > 0.45 && q < 0.95) v = 2;
    if (inside(u, y, 0.32, 0.03, 0.09, 0.15)) v = 1;
    if (s < 0.38 && Math.abs(u - 0.045 - 0.95 * s ** 1.7) < 0.03 + 0.05 * s) v = 2;                 // fluid spaces, a butterfly
    if (v !== 2 && inside(x, y, 0.235, -0.27, 0.07, 0.07)) v = 3;
    if (inside(x, y, -0.42, 0.42, 0.045, 0.045)) v = 3;
    d[r * m + c] = v;
  }
  return d;
})();
const mrNoise = (() => { const r = rng(); return Float64Array.from({ length: MRN * MRN }, () => r.normal(0, 0.006)); })();

demo("mrc", {
  controls: [
    { type: "range", key: "tr", label: "TR", min: 200, max: 9000, step: 100, value: 2500, fmt: v => v + " ms" },
    { type: "range", key: "te", label: "TE", min: 10, max: 150, step: 5, value: 80, fmt: v => v + " ms" },
    { type: "check", key: "fl", label: "Switch fluid off (FLAIR)", value: false },
  ],
  draw(v, out) {
    const s = TISSUE.map(t => mrSignal(t, v.tr, v.te, v.fl)), top = Math.max(...s);
    const row = h("div", { class: "row" }, out), a = h("div", {}, row), b = h("div", {}, row);
    const m = 2 * MRN, level = k => mrMap[k] === 4 ? 0 : s[mrMap[k]];
    const img = Array.from(mrNoise, (e, i) => { const k = 2 * (i % MRN) + 2 * m * Math.floor(i / MRN); return (level(k) + level(k + 1) + level(k + m) + level(k + m + 1)) / 4 + e; });
    images(a, [{ w: MRN, h: MRN, data: img, lo: 0, hi: top, size: 290, label: "Two lesions: one touches the fluid space (upper right of the centre), one lies alone (lower left)." }]);
    bars(b, { width: 400, height: 240, min: 0, max: 1, groups: TISSUE.map(t => t.name), series: [{ values: s }], colorOf: g => [C.gray, C.orange, C.blue, C.red][g], fmt: x => x.toFixed(2), label: "signal of each tissue" });
    h("p", {}, b, "Signal of each tissue (1 is the most that pure water could give). The scanner stretches the picture so that the strongest signal is white.");
    const dF = Math.abs(s[3] - s[2]) / top, dW = Math.abs(s[3] - s[0]) / top, word = d => d > 0.25 ? "clearly" : d > 0.1 ? "a little" : "hardly";
    say(out, `<b>The lesion stands out ${word(dW)} from white matter and ${word(dF)} from fluid</b> (${pct(dW)} and ${pct(dF)} of the grey scale). If each of 256 lines needs its own TR, the scan takes ${(v.tr * 256 / 60000).toFixed(1)} minutes.`);
    note(out, "In the start position the upper lesion melts into the fluid next to it. Press FLAIR, then T1, and watch which tissue is brightest.");
  },
});
presets("mrc", [["T1", { "TR": 500, "TE": 15, "Switch fluid off (FLAIR)": false }], ["T2", { "TR": 4000, "TE": 100, "Switch fluid off (FLAIR)": false }], ["FLAIR", { "TR": 9000, "TE": 100, "Switch fluid off (FLAIR)": true }]]);

// ---------------------------------------------------------------- Slice thickness (partial volume)
const PV = { n: 64, px: 0.75, liver: 110, spot: 75, sd1: 22 }; // 48 mm field of view; noise of a 1 mm slice in HU
const pvNoise = (() => { const r = rng(); return Float64Array.from({ length: 64 * 64 * 2 }, () => r.normal()); })();
const overlap = (a0, a1, b0, b1) => Math.max(0, Math.min(a1, b1) - Math.max(a0, b0));

demo("pv", {
  controls: [
    { type: "range", key: "t", label: "Slice thickness", min: 0.5, max: 12, step: 0.5, value: 10, fmt: v => v + " mm" },
    { type: "range", key: "d", label: "Lesion diameter", min: 3, max: 12, step: 0.5, value: 5, fmt: v => v + " mm" },
    { type: "check", key: "b", label: "Lesion sits on the border of two slices", value: false },
  ],
  draw(v, out) {
    const n = PV.n, R = v.d / 2, c0 = v.b ? 0 : -v.t / 2, sd = PV.sd1 / Math.sqrt(v.t), dip = PV.liver - PV.spot; // the slice of interest is [c0, c0 + t]; the lesion centre is at 0
    const share = q => q >= R ? 0 : overlap(-Math.sqrt(R * R - q * q), Math.sqrt(R * R - q * q), c0, c0 + v.t) / v.t;
    const axial = new Float64Array(n * n), side = new Float64Array(n * n);
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const x = (c + 0.5 - n / 2) * PV.px, y = (r + 0.5 - n / 2) * PV.px;
      axial[r * n + c] = PV.liver - dip * share(Math.hypot(x, y)) + sd * pvNoise[r * n + c];
      const k = Math.floor((y - c0) / v.t), z0 = c0 + k * v.t, half = Math.abs(x) < R ? Math.sqrt(R * R - x * x) : 0;
      side[r * n + c] = PV.liver - dip * overlap(-half, half, z0, z0 + v.t) / v.t + sd * pvNoise[n * n + ((k + 640) % 64) * n + c];
    }
    const at = t => { const s0 = v.b ? 0 : -t / 2; return dip * overlap(-R, R, s0, s0 + t) / t; }, con = at(v.t), row = h("div", { class: "row" }, out), a = h("div", {}, row), b = h("div", {}, row);
    images(a, [{ w: n, h: n, data: axial, lo: 40, hi: 180, size: 175, label: "The slice with the lesion, seen from the feet" }, { w: n, h: n, data: side, lo: 40, hi: 180, size: 175, label: "The same slices from the side: every band is one slice" }]);
    const ts = Array.from({ length: 47 }, (_, i) => 0.5 + i * 0.25), cnr = t => at(t) * Math.sqrt(t) / PV.sd1, best = ts.reduce((p, t) => cnr(t) > cnr(p) + 1e-9 ? t : p, ts[0]);
    xy(b, { width: 420, height: 270, xmin: 0, xmax: 12, ymin: 0, ymax: Math.max(3, cnr(best) * 1.15), xlabel: "slice thickness in mm", ylabel: "contrast divided by noise", vlines: [{ x: v.t, color: C.fg, label: "you" }], series: [{ color: C.red, points: ts.map(t => [t, cnr(t)]) }] });
    say(out, `<b>The lesion is really 35 HU darker than the liver. In this slice it is ${con.toFixed(1)} HU darker,</b> with noise of ${sd.toFixed(1)} HU per pixel: contrast divided by noise is ${cnr(v.t).toFixed(1)}. For this lesion, the best thickness is ${best} mm.`);
    note(out, "Thin slices are noisy, thick slices dilute the lesion. The best slice is about as thick as the lesion. If the lesion sits on a border, half as thick.");
  },
});

// ---------------------------------------------------------------- Loading mistakes
// Coronal view (from the front): 128 columns of 3 mm, 64 slices of 6 mm. The patient's right side is on the left of the picture.
const LD = { w: 128, h: 64 };
const ldTrue = (() => {
  const d = new Float64Array(LD.w * LD.h), noise = rng();
  for (let r = 0; r < LD.h; r++) for (let c = 0; c < LD.w; c++) {
    const x = (c + 0.5 - 64) * 3, z = (r + 0.5) * 6; // mm; z grows towards the feet
    const half = 150 + (z < 60 ? -95 * ((60 - z) / 60) ** 2 : 0) - 14 * Math.exp(-(((z - 290) / 60) ** 2));
    let v = HU.air;
    if (Math.abs(x) < half) v = HU.fat;
    if (Math.abs(x) < half - 14) v = HU.muscle;
    const dome = 205 - 45 * Math.sqrt(Math.max(0, 1 - ((Math.abs(x) - 72) / 60) ** 2));
    if (inside(x, z, -72, 130, 56, 105) && z < dome) v = HU.lung;
    if (inside(x, z, 74, 130, 54, 105) && z < dome + 10) v = HU.lung;
    if (inside(x, z, 26, 165, 52, 44)) v = 45;
    if (x < 40 && inside(x, z, -62, 225, 100, 55) && z > dome - 4 && x > -128) v = HU.liver;
    if (inside(x, z, 98, 225, 28, 40)) v = 120;
    if (inside(x, z, 40, 232, 34, 22)) v = z < 226 ? -900 : 20;
    if (Math.abs(x) < 17 && z > 24) v = z % 30 < 24 ? 260 : 90;
    if (inside(x, z, -80, 232, 13, 13)) v = HU.spot;
    d[r * LD.w + c] = v + noise.normal(0, 12);
  }
  return d;
})();
const ldOrder = Array.from({ length: LD.h }, (_, i) => i).sort((a, b) => String(a + 1) < String(b + 1) ? -1 : 1);

demo("load", {
  controls: [{ type: "select", key: "m", label: "Your loading code", value: "flip", options: [["ok", "does everything right"], ["flip", "ignores the orientation in the header"], ["space", "ignores the voxel spacing"], ["slope", "forgets rescale slope and intercept"], ["eight", "exports all values to 8 bit"], ["name", "sorts the slices by file name"]] }],
  draw(v, out) {
    const { w, h: H } = LD, d = new Float64Array(w * H);
    for (let r = 0; r < H; r++) for (let c = 0; c < w; c++) {
      let x = ldTrue[(v.m === "name" ? ldOrder[r] : r) * w + (v.m === "flip" ? w - 1 - c : c)];
      if (v.m === "slope") x = Math.max(0, x + 1024);
      if (v.m === "eight") x = Math.round(clamp((x + 1024) / 4095, 0, 1) * 255) * 4095 / 255 - 1024;
      d[r * w + c] = x;
    }
    // Draw in true proportions (6 mm slices take two rows of 3 mm), except when the spacing is ignored.
    const twice = a => { const o = new Float64Array(w * H * 2); for (let r = 0; r < 2 * H; r++) for (let c = 0; c < w; c++) o[r * w + c] = a[(r >> 1) * w + c]; return o; };
    const squashed = v.m === "space";
    images(out, [{ w, h: 2 * H, data: twice(ldTrue), lo: -160, hi: 240, size: 260, label: "The truth, seen from the front: liver on the left of the picture" },
      { w, h: squashed ? H : 2 * H, data: squashed ? d : twice(d), lo: v.m === "slope" ? 864 : -160, hi: v.m === "slope" ? 1264 : 240, size: 260, label: "What your code hands to the model" }]);
    // The numbers a careful person would print. Lung: values from -950 to -600 HU.
    const mm2 = squashed ? 9 : 18, px = d.filter(x => x >= -950 && x <= -600).length, lung = px * mm2 / 100;
    let lo = Infinity, hi = -Infinity, near = 0, all = 0, left = 0, right = 0;
    for (let r = 0; r < H; r++) for (let c = 0; c < w; c++) { const x = d[r * w + c]; lo = Math.min(lo, x); hi = Math.max(hi, x); if (r) { near += Math.abs(x - d[(r - 1) * w + c]) > 300; all++; } if (r > 32 && r < 44 && x > (v.m === "slope" ? 1114 : 90) && x < (v.m === "slope" ? 1154 : 130)) c < 64 ? left++ : right++; }
    const t = h("table", {}, h("div", { class: "table" }, out)), line = (cells, tag) => { const tr = h("tr", {}, t); cells.forEach(x => h(tag, {}, tr, x)); };
    const mark = (ok, x) => ok ? x : `<b>${x} (wrong)</b>`;
    line(["Check", "Expected", "Your data"], "th");
    line(["Lung area in this view", "about 250 cm&sup2;", mark(lung > 200 && lung < 300, `${lung.toFixed(0)} cm&sup2;`)], "td");
    line(["Smallest value", "about -1000", mark(lo < -900, lo.toFixed(0))], "td");
    line(["Jumps between neighbouring slices", "about 3% of pixels", mark(near / all < 0.06, pct(near / all))], "td");
    line(["Number of different values", "several hundred", mark(new Set(Array.from(d, x => Math.round(x))).size > 300, new Set(Array.from(d, x => Math.round(x))).size)], "td");
    line(["Larger organ below the lungs", "on the left of the picture", mark(left > right, left > right ? "left" : "right")], "td");
    const text = { ok: "All five checks pass.", flip: "The picture looks perfect, and the first four checks pass. Only the liver on the wrong side gives it away.", space: "The body is squashed to half its height, and every volume is wrong by a factor of two.", slope: "The picture looks perfect, because the window moved with the values. But the rule \"lung is below -600\" finds nothing.", eight: "The picture looks almost the same. But only 256 steps of 16 HU are left, and the dark spot in the liver (35 HU) is now two steps deep.", name: "File 10 comes before file 2, so the slices are shuffled." };
    say(out, `<b>${text[v.m]}</b>`);
    note(out, "Go through all six. Which mistakes would you notice from the picture alone, and which only from the numbers?");
  },
});
