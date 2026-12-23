// P7 demo: made-up patients. Each has a "pull" towards the right answer; every model adds its own random part.
demo("vote", {
  controls: [
    { type: "range", key: "k", label: "Models in the ensemble", min: 1, max: 10, step: 1, value: 5 },
    { type: "range", key: "s", label: "How different are the models?", min: 0, max: 1.5, step: 0.1, value: 0.6 },
    { type: "button", key: "seed", label: "Train again with new random starts" },
  ],
  draw(v, out) {
    const N = 400, patients = rng(509), models = rng(1000 + 77 * v.seed), rows = [];
    let right = 0, wrong = 0, silent = 0;
    for (let i = 0; i < N; i++) {
      const pull = patients.normal(1.3, 1.1); // below 0: this patient looks like the opposite of what they are
      let votes = 0;
      for (let m = 0; m < v.k; m++) votes += pull + v.s * models.normal() > 0 ? 1 : 0;
      const state = votes === v.k ? "right" : votes === 0 ? "wrong" : "silent";
      if (state === "right") right++; else if (state === "wrong") wrong++; else silent++;
      rows.push(state);
    }
    const fill = { right: C.blue, wrong: C.red, silent: C.orange };
    legend(out, [{ name: `answered, right: ${right}`, color: C.blue }, { name: `answered, wrong: ${wrong}`, color: C.red }, { name: `silent, goes to a doctor: ${silent}`, color: C.orange }]);
    cells(out, { rows: 10, cols: 40, size: 18, label: "400 patients by answer of the ensemble", cell: (r, c) => ({ fill: fill[rows[c * 10 + r]] }) });
    const covered = right + wrong;
    say(out, `<b>The ensemble answers ${pct(covered / N)} of the cases, and ${pct(right / covered, 1)} of these answers are right.</b>`);
    say(out, `${wrong} patients get a wrong answer that nobody questions, because all ${v.k === 1 ? "of the one model" : v.k + " models"} agree${v.k === 1 ? "s with itself" : ""}.`);
    h("p", { class: "illus" }, out, "Illustrative numbers. With one model, press the button a few times: some squares change their colour although the patients are the same. Then raise the number of models. The red squares get fewer, but they don't disappear.");
  },
});
