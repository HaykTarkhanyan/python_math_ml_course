// P4 demo: what a perfect decision maker can reach when judged by somebody who knows the ending.
// In "unclear" windows the evidence at the time gives the likelier story a chance q; the reviewer later sees which one was true.
demo("ceiling", {
  controls: [
    { type: "range", key: "u", label: "Windows in which the situation is unclear", min: 0, max: 100, step: 5, value: 60, fmt: v => v + "%" },
    { type: "range", key: "q", label: "Chance of the likelier explanation there", min: 50, max: 100, step: 5, value: 65, fmt: v => v + "%" },
  ],
  draw(v, out) {
    const u = v.u / 100, q = v.q / 100, best = (1 - u) + u * q;
    hbars(out, { label: "agreement with the reviewer", min: 0, max: 1, fmt: x => pct(x), labelWidth: 300, items: [
      { name: "reviewer who knows the ending", value: 1, color: C.gray },
      { name: "perfect doctor, at the bedside", value: best, color: C.blue },
      { name: "of the unclear windows alone", value: u ? q : 1, color: C.orange },
    ] });
    say(out, `<b>A doctor who always takes the best decision would get ${pct(best)}, not 100%.</b> In ${pct(1 - best)} of the windows, the right decision looks wrong afterwards.`);
    h("p", { class: "illus" }, out, "Illustrative numbers. A gap between an AI and the reviewer has two parts: mistakes, and things that nobody could know at the time. The paper measures only their sum. Set the second slider to 50%: pure coin tosses.");
  },
});
