// The drill takes its questions from the page itself, so it always matches section 5.
(function () {
  const all = Array.from(document.querySelectorAll("#questions details.q")).map(q => {
    let h3 = q;
    while (h3 && h3.tagName !== "H3") h3 = h3.previousElementSibling;
    return { q: q.querySelector("summary").textContent, a: q.querySelector(".answer").innerHTML, group: h3 ? h3.textContent : "" };
  });
  if (all.length < 20) throw new Error("The drill found only " + all.length + " questions");
  const r = rng(Date.now() % 1e9);
  let bag = [], current = null, seen = 0, press = -1, timer = null;
  demo("drill", {
    controls: [
      { type: "select", key: "g", label: "Topic", options: [["", "all topics"]].concat(Array.from(new Set(all.map(x => x.group))).map(g => [g, g])), value: "" },
      { type: "button", key: "next", label: "Next question" },
      { type: "check", key: "show", label: "Show a possible answer", value: false },
    ],
    draw(v, out) {
      if (v.next !== press || !current || (v.g && current.group !== v.g)) {
        press = v.next;
        bag = bag.filter(x => !v.g || x.group === v.g);
        if (!bag.length) bag = all.filter(x => !v.g || x.group === v.g);
        current = bag.splice(r.int(bag.length), 1)[0];
        seen += 1;
        clearInterval(timer);
        const start = Date.now();
        timer = setInterval(() => {
          const el = document.getElementById("drill-clock"), s = Math.floor((Date.now() - start) / 1000);
          if (el && document.body.contains(el)) el.textContent = s < 90 ? `${s} s of 90` : "Time. Finish your sentence.";
        }, 1000);
      }
      h("p", { style: "font-size:1.25rem;font-weight:650;margin:10px 0 4px" }, out).textContent = current.q;
      const p = h("p", { class: "illus" }, out);
      p.append(`Question ${seen} of this session, ${current.group}. Speak aloud, then stop. `);
      h("b", { id: "drill-clock" }, p, "0 s of 90");
      if (v.show) h("div", { class: "key" }, out, current.a);
    },
  });
})();
