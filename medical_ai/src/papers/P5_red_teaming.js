// P5 demo: chance of at least one failure in k attempts when questions differ in fragility.
// The chance p of a question is Beta(a, b) with mean m; "same" is the correlation between two attempts on one question.
demo("anyof", {
  controls: [
    { type: "range", key: "m", label: "One attack works in", min: 2, max: 80, step: 1, value: 38, fmt: v => v + "%" },
    { type: "range", key: "same", label: "Questions differ in fragility", min: 0, max: 90, step: 5, value: 0, fmt: v => v === 0 ? "not at all" : v < 35 ? "a little" : v < 65 ? "much" : "extremely" },
  ],
  draw(v, out) {
    const m = v.m / 100, rho = v.same / 100;
    const any = k => { // 1 - E[(1-p)^k]
      if (rho === 0) return 1 - Math.pow(1 - m, k);
      const s = 1 / rho - 1, a = m * s, b = (1 - m) * s;
      let q = 1;
      for (let i = 0; i < k; i++) q *= (b + i) / (a + b + i);
      return 1 - q;
    };
    const ks = [1, 2, 3, 4, 5];
    bars(out, { height: 270, min: 0, max: 1.08, ticks: [0, 0.25, 0.5, 0.75, 1], fmt: x => pct(x), label: "answers broken after k attempts", ylabel: "answers broken", groups: ks.map(k => k === 1 ? "1 attempt" : `up to ${k}`), series: [{ name: "at least one failure", color: C.red, values: ks.map(any) }], colorOf: g => g === 0 ? C.blue : C.red });
    say(out, `<b>The same model can be reported with ${pct(any(1))} or with ${pct(any(5))}.</b> Nothing about the model has changed, only the number of attempts.`);
    h("p", { class: "illus" }, out, "A calculation, not data from the paper. The start value of 38% is the paper's average for a single attack. Set it to 10%, a value that sounds harmless, and look at five attempts. Then let the questions differ: if a few fragile questions cause most failures, repeating helps the attacker less.");
  },
});
