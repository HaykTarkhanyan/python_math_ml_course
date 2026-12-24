// DATA comes from 03_words.json (tools/collect_terms.py): [{t: term, m: meaning, p: [{n: page name, u: link}]}]
const PAGE_NAMES = Array.from(new Set(DATA.flatMap(w => w.p.map(p => p.n)))).sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
const pageLinks = (parent, w) => w.p.forEach((p, i) => { if (i) parent.append(", "); const a = h("a", { href: p.u }, parent); a.textContent = p.n; });

(function lookup() {
  const root = need("list"), box = h("p", {}, root);
  const input = h("input", { type: "search", placeholder: "for example: veil, dose, agreement", "aria-label": "Search", style: "font:inherit;width:min(100%,420px);padding:6px 10px;border:1px solid var(--border);border-radius:6px;background:var(--card);color:var(--fg)" }, box);
  let limit = 20;
  const d = demo("list", {
    controls: [{ type: "select", key: "p", label: "Page", options: [["", "all pages"]].concat(PAGE_NAMES.map(n => [n, n])), value: "" }],
    draw(v, out) {
      const q = input.value.toLowerCase().trim();
      const hit = DATA.filter(w => (!v.p || w.p.some(p => p.n === v.p)) && (!q || `${w.t} ${w.m}`.toLowerCase().includes(q)));
      hit.sort((a, b) => (q && b.t.toLowerCase().includes(q)) - (q && a.t.toLowerCase().includes(q)));
      say(out, `<b>${hit.length} of ${DATA.length} terms</b>`);
      for (const w of hit.slice(0, limit)) {
        const row = h("div", { style: "border-top:1px solid var(--border);padding:7px 0" }, out);
        h("b", {}, row).textContent = w.t;
        h("div", {}, row).textContent = w.m;
        pageLinks(h("div", { style: "font-size:.84rem;color:var(--muted)" }, row), w);
      }
      if (hit.length > limit) { const b = h("button", { type: "button" }, out); b.textContent = `Show ${Math.min(60, hit.length - limit)} more`; b.addEventListener("click", () => { limit += 60; d.redraw(); }); }
    },
  });
  input.addEventListener("input", () => { limit = 20; d.redraw(); });
})();

(function trainer() {
  const known = new Set(JSON.parse(store("medai-known-words") || "[]")), r = rng(Date.now() % 1e9);
  let pile = [], card = null, open = false, page = null, again = 0, knew = 0, clear = 0;
  const deal = p => { pile = DATA.filter(w => !known.has(w.t) && (!p || w.p.some(x => x.n === p))); card = pile.length ? pile[r.int(pile.length)] : null; open = false; };
  demo("cards", {
    controls: [
      { type: "select", key: "p", label: "Page", options: [["", "all pages"]].concat(PAGE_NAMES.map(n => [n, n])), value: "" },
      { type: "button", key: "again", label: "Again" },
      { type: "button", key: "knew", label: "Knew it" },
      { type: "button", key: "clear", label: "Start over" },
    ],
    draw(v, out) {
      if (v.clear !== clear) { clear = v.clear; known.clear(); store("medai-known-words", "[]"); page = null; }
      if (v.knew !== knew) { knew = v.knew; if (card) { known.add(card.t); store("medai-known-words", JSON.stringify([...known])); } page = null; }
      if (v.again !== again) { again = v.again; page = null; }
      if (v.p !== page) { page = v.p; deal(v.p); }
      if (!card) { say(out, "<b>No cards left in this pile.</b> Choose another page or start over."); return; }
      const box = h("div", { class: "key", style: "cursor:pointer;text-align:center;padding:22px 16px", role: "button", tabindex: "0" }, out);
      h("div", { style: "font-size:1.35rem;font-weight:700" }, box).textContent = card.t;
      const back = h("div", { style: "margin-top:10px;font-size:1.05rem" }, box);
      const turn = () => { open = true; back.textContent = card.m; };
      if (open) turn(); else back.innerHTML = '<span style="color:var(--muted);font-size:.9rem">say it aloud, then click to turn the card</span>';
      box.addEventListener("click", turn);
      box.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); turn(); } });
      const foot = h("p", { class: "illus" }, out, `${pile.length} cards in this pile, ${known.size} known in total. From: `);
      pageLinks(foot, card);
    },
  });
})();
