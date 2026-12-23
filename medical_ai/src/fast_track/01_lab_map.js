// Lab map: counts per theme and a searchable list, both from 01_lab_map.json (tools/fetch_lab_works.py).
demo("mix", {
  controls: [{ type: "select", key: "show", label: "Show", options: [["both", "2025 and 2026"], ["2025", "2025"], ["2026", "2026"]], value: "both" }],
  draw(v, out) {
    const count = (t, y) => DATA.works.filter(w => w.h === t && w.d.startsWith(y)).length;
    const themes = DATA.themes.slice().sort((a, b) => count(b, "2026") - count(a, "2026"));
    const years = v.show === "both" ? ["2025", "2026"] : [v.show], rh = years.length === 2 ? 40 : 28, W = 760, L = 240, H = themes.length * rh + 6;
    const top = Math.max(...themes.flatMap(t => ["2025", "2026"].map(y => count(t, y))));
    const svg = mk("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": "papers per theme and year" }, out);
    themes.forEach((t, i) => {
      mk("text", { x: L - 8, y: i * rh + rh / 2 + 5, class: "lab", "text-anchor": "end" }, svg, t);
      years.forEach((y, k) => {
        const n = count(t, y), bh = (rh - 8) / years.length, y0 = i * rh + 4 + k * bh, w = n / top * (W - L - 50);
        const r = mk("rect", { x: L, y: y0, width: Math.max(1, w), height: bh - 1.5, rx: 2, style: `fill:${y === "2025" ? C.gray : C.red}` }, svg);
        tip(r, `${t}, ${y}: ${n}`);
        mk("text", { x: L + w + 5, y: y0 + bh / 2 + 3.5, class: "val" }, svg, String(n));
      });
    });
    legend(out, [{ name: "2025", color: C.gray }, { name: "2026", color: C.red }].filter(s => years.includes(s.name)));
    say(out, `${DATA.works.filter(w => w.d.startsWith("2025")).length} works dated 2025 and ${DATA.works.filter(w => w.d.startsWith("2026")).length} dated 2026, fetched on ${DATA.fetched}.`);
    h("p", { class: "illus" }, out, "Real counts, rough sorting. A preprint that was published later counts in the year of publication, which moves some 2025 work to 2026.");
  },
});

(function explorer() {
  const root = need("works");
  const box = h("p", {}, root), input = h("input", { type: "search", placeholder: "title, first author or journal", "aria-label": "Search", style: "font:inherit;width:min(100%,420px);padding:6px 10px;border:1px solid var(--border);border-radius:6px;background:var(--card);color:var(--fg)" }, box);
  let limit = 25;
  const d = demo("works", {
    controls: [
      { type: "select", key: "h", label: "Theme", options: [["", "all themes"]].concat(DATA.themes.map(t => [t, t])), value: "" },
      { type: "select", key: "y", label: "Year", options: [["", "both"], ["2026", "2026"], ["2025", "2025"]], value: "" },
      { type: "select", key: "s", label: "Order", options: [["d", "newest first"], ["c", "most cited first"]], value: "d" },
    ],
    draw(v, out) {
      const words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
      const hit = DATA.works.filter(w => (!v.h || w.h === v.h) && w.d.startsWith(v.y) && words.every(q => `${w.t} ${w.a} ${w.v}`.toLowerCase().includes(q)));
      if (v.s === "c") hit.sort((a, b) => b.c - a.c);
      say(out, `<b>${hit.length} of ${DATA.works.length} works</b>`);
      const list = h("div", {}, out);
      for (const w of hit.slice(0, limit)) {
        const p = h("div", { style: "border-top:1px solid var(--border);padding:7px 0" }, list);
        const a = h("a", { href: w.u, target: "_blank", rel: "noopener" }, p);
        a.textContent = w.t;
        const s = h("div", { style: "font-size:.86rem;color:var(--muted)" }, p);
        s.textContent = `${w.a}${w.n > 1 ? " and " + (w.n - 1) + " more" : ""} · ${w.v || "venue not listed"} · ${w.d}${w.c ? " · cited " + (w.c === 1 ? "once" : w.c + " times") : ""} · ${w.h}`;
        if (w.x && !w.u.toLowerCase().includes("arxiv")) { s.append(" · "); const x = h("a", { href: "https://arxiv.org/abs/" + w.x, target: "_blank", rel: "noopener" }, s); x.textContent = "free preprint"; }
      }
      if (hit.length > limit) { const b = h("button", { type: "button" }, out); b.textContent = `Show ${Math.min(50, hit.length - limit)} more`; b.addEventListener("click", () => { limit += 50; d.redraw(); }); }
    },
  });
  input.addEventListener("input", () => { limit = 25; d.redraw(); });
})();
