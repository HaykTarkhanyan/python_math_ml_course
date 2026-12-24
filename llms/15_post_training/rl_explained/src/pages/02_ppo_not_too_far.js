// Static figures. The same numbers are printed by src/check_numbers.py ("reusing one lucky sample", "clip").
(() => {
  const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b); return e.map(v => v / s); };
  const run = clip => {                                   // answer 3 = "I don't know", advantage 0.95, step size 0.1
    let p = [0.30, 0.50, 0.15, 0.05];
    const track = [[0, p[3]]];
    for (let k = 1; k <= 20; k++) {
      const r = p[3] / 0.05, on = !clip || r < 1.2;
      p = softmax(p.map((v, i) => Math.log(v) + (on ? 0.1 * r * 0.95 * ((i === 3 ? 1 : 0) - v) : 0)));
      track.push([k, p[3]]);
    }
    return track;
  };
  xy(need("fig-reuse"), { xmin: 0, xmax: 20, ymin: 0, ymax: 1, height: 260, xticks: [0, 5, 10, 15, 20], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: v => pct(v), xlabel: "how often the same answer was used", ylabel: "probability of \"I don't know\"",
    series: [{ name: "without a limit", color: C.red, points: run(false), dots: true, r: 3 }, { name: "with the clip (PPO)", color: C.blue, points: run(true), dots: true, r: 3 }] });

  const objective = A => Array.from({ length: 141 }, (_, i) => 0.3 + i * 0.01).map(r => [r, Math.min(r * A, clamp(r, 0.8, 1.2) * A)]);
  xy(need("fig-clip"), { xmin: 0.3, xmax: 1.7, ymin: -0.6, ymax: 1, height: 280, xticks: [0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6], yticks: [-0.5, 0, 0.5, 1], xlabel: "ratio: how much more likely than when it was written", ylabel: "objective",
    vlines: [{ x: 0.8, label: "0.8", color: C.gray }, { x: 1.2, label: "1.2", color: C.gray }],
    series: [{ name: "good answer (advantage +0.7)", color: C.blue, points: objective(0.7) }, { name: "bad answer (advantage -0.3)", color: C.red, points: objective(-0.3) }] });
})();
