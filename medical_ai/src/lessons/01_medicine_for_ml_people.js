// Lesson 1 demos: a reading list sorted by an AI (queueing formula), the size of the data types, and the MDR / AI Act class of a product.
const illus = (out, text) => h("p", { class: "illus" }, out, "Illustrative numbers. " + (text || ""));

// One reader, scans arrive at random (Poisson), reading times vary at random (exponential, 10 minutes on average).
// Mean waiting times are exact (M/M/1 queue with two priority classes, a scan being read is never interrupted).
function waits(load, se, sp, share) {
  const read = 10, flagged = share * se + (1 - share) * (1 - sp), base = load * read;
  const first = base / (1 - load * flagged), last = first / (1 - load);
  return { fifo: base / (1 - load), first, last, urgent: se * first + (1 - se) * last, other: sp * last + (1 - sp) * first };
}
const minutes = m => m.toFixed(0) + " min";

demo("worklist", {
  controls: [
    { type: "range", key: "load", label: "How busy is the radiologist?", min: 30, max: 97, step: 1, value: 90, fmt: v => v + "%" },
    { type: "range", key: "se", label: "AI finds urgent scans (sensitivity)", min: 50, max: 100, step: 1, value: 90, fmt: v => v + "%" },
    { type: "range", key: "sp", label: "AI leaves other scans alone (specificity)", min: 50, max: 100, step: 1, value: 90, fmt: v => v + "%" },
  ],
  draw(v, out) {
    const share = 0.1, at = l => waits(l, v.se / 100, v.sp / 100, share), loads = Array.from({ length: 68 }, (_, i) => 0.3 + i * 0.01), now = at(v.load / 100);
    xy(out, { height: 250, xmin: 0.3, xmax: 0.97, ymin: 0, ymax: 240, xlabel: "share of the day the radiologist is reading", ylabel: "wait of an urgent scan (min)", xfmt: x => pct(x), yfmt: y => y.toFixed(0),
      vlines: [{ x: v.load / 100, color: C.fg, label: "this hospital" }],
      series: [{ name: "first come, first served", color: C.gray, points: loads.map(l => [l, at(l).fifo]) }, { name: "AI puts flagged scans first", color: C.red, points: loads.map(l => [l, at(l).urgent]) }] });
    bars(out, { height: 210, groups: ["urgent, found by the AI", "urgent, missed by the AI", "not urgent (average)"], min: 0, max: Math.max(now.last, now.fifo) * 1.15, fmt: minutes, tickFmt: t => t.toFixed(0), label: "mean waiting time by group",
      series: [{ name: "first come, first served", color: C.gray, values: [now.fifo, now.fifo, now.fifo] }, { name: "AI puts flagged scans first", color: C.red, values: [now.first, now.last, now.other] }] });
    say(out, `<b>An urgent scan waits ${minutes(now.fifo)} without the AI and ${minutes(now.urgent)} with it, on average.</b> One that the AI misses waits ${minutes(now.last)}: longer than before, because flagged scans keep passing it.`);
    illus(out, "One scan in ten is urgent, reading takes 10 minutes on average. At 50% the AI saves 4 minutes, at 95% more than two and a half hours. Back at 90%, lower the sensitivity to 60%: the average wait of an urgent scan grows from 20 to 48 minutes, because more of them end up in the middle group.");
  },
});

const SIZES = [ // name, bytes as stored without compression, bytes of a usual network input (null: read as it is)
  ["one lab value", 8, null],
  ["discharge letter (1,000 words)", 6e3, null],
  ["ECG, 10 s, 12 leads", 10 * 500 * 12 * 2, null],
  ["chest X-ray", 2500 * 3000 * 2, 224 * 224],
  ["CT of the chest", 512 * 512 * 400 * 2, 128 * 128 * 128 * 2],
  ["one week of ICU curves", 5 * 250 * 604800 * 2, 5 * 250 * 3600 * 2],
  ["one tissue slide", 100000 * 80000 * 3, 256 * 256 * 3],
  ["one genome, raw reads", 3.1e9 * 30 * 2, null],
];
const bytes = b => { const u = ["B", "kB", "MB", "GB", "TB", "PB"]; let i = 0; while (b >= 999.5 && i < 5) { b /= 1000; i++; } return (b < 10 && i ? b.toFixed(1) : b.toFixed(0)) + " " + u[i]; };

demo("sizes", {
  controls: [
    { type: "range", key: "n", label: "Patients in the study", min: 0, max: 5, step: 1, value: 0, fmt: v => Math.pow(10, v).toLocaleString("en-US") },
    { type: "check", key: "net", label: "show what a network usually reads at once" },
  ],
  draw(v, out) {
    const n = Math.pow(10, v.n), items = SIZES.map(([name, raw, crop]) => ({ name, value: Math.log10(n * (v.net && crop ? crop : raw)), color: v.net && crop ? C.red : C.blue }));
    hbars(out, { items, min: 0, max: 17, fmt: x => bytes(Math.pow(10, x)), labelWidth: 230, rowHeight: 28, label: "size of the data types on a logarithmic scale" });
    say(out, v.net ? `<b>Red: a piece or a shrunk copy.</b> One tile of 256 x 256 pixels is 1/${Math.round(SIZES[6][1] / SIZES[6][2]).toLocaleString("en-US")} of the slide. Somebody has to decide how the pieces are put together again.`
      : `<b>From a lab value to a tissue slide the size grows by a factor of three billion.</b> With ${n.toLocaleString("en-US")} patient${n > 1 ? "s" : ""}, the slides alone need ${bytes(n * SIZES[6][1])}.`);
    illus(out, "Each step of the bar is a power of ten. The sizes come from typical dimensions (for example 100,000 x 80,000 pixels x 3 colours for a slide), without compression. A lab value of 8 bytes can still decide more than 24 GB of pixels.");
  },
});

// Table 1 of MDCG 2019-11 rev. 1 (rows: how serious the situation is, columns: what the information is for).
const CLASSES = [["IIa", "IIa", "IIa"], ["IIa", "IIa", "IIb"], ["IIa", "IIb", "III"]];
const EXAMPLES = { "2,2": "image analysis that decides about treatment in acute stroke", "2,1": "an app that finds abnormal heartbeats and guides the doctor in the diagnosis", "2,0": "software that ranks chemotherapies for a cancer patient", "1,2": "software that scores depression from reported symptoms", "1,1": "therapy software whose result a specialist uses to choose the next therapy" };

demo("mdrclass", {
  controls: [
    { type: "select", key: "use", label: "What is its output for?", value: "2", options: [["none", "only stores or shows data"], ["aid", "aid for daily life (speech aid)"], ["0", "informs, one hint of many"], ["1", "drives the next step"], ["2", "diagnoses or treats"]] },
    { type: "select", key: "sit", label: "How serious is the situation?", value: "2", options: [["0", "not serious"], ["1", "serious"], ["2", "critical"]] },
    { type: "select", key: "who", label: "Who uses it?", value: "sold", options: [["sold", "sold or given to hospitals"], ["own", "built and used in one hospital"], ["study", "research only, no effect on care"]] },
  ],
  draw(v, out) {
    const col = parseInt(v.use), row = parseInt(v.sit), graded = !Number.isNaN(col), W = 760, L = 150, w = (W - L) / 3, svg = mk("svg", { viewBox: `0 0 ${W} 172`, class: "chart", role: "img", "aria-label": "MDR class by situation and purpose" }, out);
    ["informs", "drives the next step", "diagnoses or treats"].forEach((t, c) => mk("text", { x: L + (c + 0.5) * w, y: 18, class: "lab", "text-anchor": "middle" }, svg, t));
    ["not serious", "serious", "critical"].forEach((t, r) => {
      mk("text", { x: L - 12, y: 28 + r * 48 + 27, class: "lab", "text-anchor": "end" }, svg, t);
      CLASSES[r].forEach((k, c) => {
        const here = graded && r === row && c === col;
        mk("rect", { x: L + c * w + 3, y: 28 + r * 48 + 2, width: w - 6, height: 42, rx: 4, style: `fill:${here ? "var(--c1)" : "var(--cell)"};stroke:var(--border)` }, svg);
        mk("text", { x: L + (c + 0.5) * w, y: 28 + r * 48 + 28, class: "val", "text-anchor": "middle", style: here ? "fill:#fff" : "" }, svg, "class " + k);
      });
    });
    const cls = graded ? CLASSES[row][col] : v.use === "aid" ? "I" : null, high = graded && v.who === "sold";
    let mdr, ai;
    if (v.who === "study") {
      mdr = "No class yet. A study with no effect on care needs ethics advice and a legal basis for the data, not a CE mark.";
      ai = "Outside the AI Act: systems made only for scientific research are excluded (Article 2(6)).";
    } else if (cls === null) {
      mdr = "Not a medical device. Storing, sending and showing data is no medical purpose of its own.";
      ai = "Not high-risk through the device route.";
    } else if (v.who === "own") {
      mdr = `Would be class ${cls} on the market. Inside one hospital the exception of Article 5(5) can apply: no CE mark, but quality management, documentation, and proof that no product on the market does the job.`;
      ai = "Not high-risk through the device route, because no notified body is involved.";
    } else {
      mdr = cls === "I" ? "Class I. The maker declares the conformity alone, no outside check." : `Class ${cls}. A notified body has to check it before the CE mark.`;
      ai = high ? "High-risk. These duties apply from 2 August 2028." : "Not high-risk through the device route.";
    }
    say(out, `<b>MDR:</b> ${mdr}`);
    say(out, `<b>AI Act:</b> ${ai}`);
    const ex = graded && EXAMPLES[`${row},${col}`];
    h("p", { class: "illus" }, out, (ex ? `Official example for this cell: ${ex}. ` : "") + "A simplified reading of the guidance MDCG 2019-11 (rev. 1) and MDCG 2025-6, as of December 2026. Not legal advice. Change only the purpose and see how one sentence on the label moves the class.");
  },
});
