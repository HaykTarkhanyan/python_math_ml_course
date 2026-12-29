// The course site: search, mountains, progress, videos. No framework, no build step, nothing sent anywhere:
// finished lessons and solved problems live in this browser's localStorage.
const $ = (selector, from = document) => from.querySelector(selector);
const $$ = (selector, from = document) => [...from.querySelectorAll(selector)];
const make = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
const UP = document.body.dataset.up;
const HERE = document.body.dataset.url;
const calm = matchMedia("(prefers-reduced-motion: reduce)");

// ---------------------------------------------------------------- what the browser remembers
const memory = {
  get(name) {
    try { return JSON.parse(localStorage.getItem("metric." + name)) || {}; } catch { return {}; }
  },
  set(name, value) {
    try { localStorage.setItem("metric." + name, JSON.stringify(value)); return true; } catch { return false; }
  },
  toggle(name, key) {
    const all = this.get(name);
    if (all[key]) delete all[key]; else all[key] = Date.now();
    if (!this.set(name, all)) say("Զննարկիչը թույլ չի տալիս պահել նշումները");
    return Boolean(all[key]);
  },
};

let hush;
function say(text) {
  const toast = $(".toast");
  toast.textContent = text;
  toast.classList.add("up");
  clearTimeout(hush);
  hush = setTimeout(() => toast.classList.remove("up"), 2600);
}

// ---------------------------------------------------------------- light and dark
$(".theme").addEventListener("click", () => {
  const root = document.documentElement;
  const now = root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const next = now === "dark" ? "light" : "dark";
  const change = () => { root.dataset.theme = next; };
  if (document.startViewTransition && !calm.matches) document.startViewTransition(change); else change();
  try { localStorage.setItem("metric.theme", next); } catch { /* the choice then lasts for this page only */ }
});

// ---------------------------------------------------------------- finished lessons
function showDone() {
  const done = memory.get("done");
  $$("li[data-url], .peak[data-url]").forEach((node) => {
    const yes = Boolean(done[node.dataset.url]);
    node.classList.toggle("climbed", yes);
    $(":scope > .tick", node)?.setAttribute("aria-pressed", yes);
  });
  $$(".progress").forEach((bar) => {
    const total = Number(bar.dataset.total);
    const count = $$(`#${bar.dataset.part} .lessons li.climbed`).length;
    bar.classList.toggle("started", count > 0);
    bar.style.setProperty("--share", count / total);
    $("b", bar).textContent = `${count}/${total}`;
  });
  const button = $(".done");
  if (button) {
    const yes = Boolean(done[HERE]);
    button.setAttribute("aria-pressed", yes);
    button.textContent = yes ? "Ավարտված է" : "Նշել որպես ավարտված";
  }
}

function snowfall() {
  const cover = $(".cover");
  const peak = $(".cover-range .peak");
  if (calm.matches || !peak) return;
  const box = peak.getBoundingClientRect();
  const frame = cover.getBoundingClientRect();
  for (let i = 0; i < 26; i++) {
    const flake = make("i", { className: "flake" });
    flake.style.left = `${box.left - frame.left + box.width * (0.2 + 0.6 * Math.random())}px`;
    flake.style.top = `${box.top - frame.top - 90 * Math.random()}px`;
    cover.append(flake);
    flake.animate(
      [{ opacity: 0, transform: "translate(0, -50px)" }, { opacity: 0.95, offset: 0.25 }, { opacity: 0, transform: `translate(${30 * Math.random() - 15}px, ${40 + 50 * Math.random()}px)` }],
      { duration: 1100 + 900 * Math.random(), delay: 350 * Math.random(), easing: "linear", fill: "backwards" },
    ).finished.then(() => flake.remove());
  }
}

document.addEventListener("click", (event) => {
  const tick = event.target.closest("li[data-url] > .tick");
  if (tick) {
    memory.toggle("done", tick.parentElement.dataset.url);
    showDone();
  }
});
$(".done")?.addEventListener("click", () => {
  const yes = memory.toggle("done", HERE);
  showDone();
  if (yes) {
    if (($(".cover")?.getBoundingClientRect().bottom ?? 0) < 120) say("Դասն ավարտված է");
    snowfall();
  }
});

if (HERE) memory.set("last", { url: HERE, title: document.body.dataset.title });
const resume = $("[data-continue]");
if (resume) {
  const last = memory.get("last");
  if (last.url) {
    resume.href = last.url;
    resume.textContent = `Շարունակել՝ ${last.title}`;
  }
}

// ---------------------------------------------------------------- the mountains on the home page
const range = $(".range");
if (range) {
  const peaks = JSON.parse($("#peaks").textContent);
  const shapes = new Map($$(".peak", range).map((g) => [g.dataset.url, g]));
  const card = $(".peak-card");
  const scroller = $(".range-scroll");
  let chosen = null;

  try {
    if (!sessionStorage.getItem("metric.grown")) range.classList.add("grow");
    sessionStorage.setItem("metric.grown", "1");
  } catch { /* private window: no entrance */ }

  const look = (peak) => {
    if (peak === chosen) return;
    if (chosen) shapes.get(chosen.u).classList.remove("here");
    chosen = peak;
    range.classList.toggle("looking", Boolean(peak));
    card.hidden = !peak;
    if (!peak) return;
    shapes.get(peak.u).classList.add("here");
    const box = shapes.get(peak.u).getBoundingClientRect();
    const frame = scroller.getBoundingClientRect();
    card.href = peak.u;
    $("b", card).textContent = [peak.n, peak.t].filter(Boolean).join(" ");
    $(".peak-info", card).textContent = [peak.p, peak.l, peak.q ? `${peak.q} խնդիր` : ""].filter(Boolean).join(", ");
    $(".peak-photo", card).replaceChildren(...(peak.i ? [make("img", { src: peak.i, alt: "" })] : []));
    const middle = box.left + box.width / 2 - frame.left + scroller.scrollLeft;
    const edge = scroller.scrollLeft + 12;
    card.style.left = `${Math.min(Math.max(middle - card.offsetWidth / 2, edge), scroller.scrollLeft + frame.width - card.offsetWidth - 12)}px`;
    card.style.setProperty("--y", `${Math.min(frame.bottom - box.top, frame.height - 40)}px`);
  };
  const nearest = (event) => {
    const at = new DOMPoint(event.clientX, event.clientY).matrixTransform(range.getScreenCTM().inverse());
    const close = peaks.reduce((a, b) => (Math.abs(a.x - at.x) < Math.abs(b.x - at.x) ? a : b));
    return at.y > range.viewBox.baseVal.height - close.h - 45 ? close : null;
  };
  range.addEventListener("pointermove", (event) => event.pointerType === "mouse" && look(nearest(event)));
  scroller.addEventListener("pointerleave", (event) => event.pointerType === "mouse" && look(null));
  range.addEventListener("click", (event) => {
    const peak = nearest(event);
    // A finger first shows the lesson, a second tap on the same peak opens it. A mouse has already seen it.
    if (peak && (event.pointerType === "mouse" || peak === chosen)) location.href = peak.u;
    else look(peak);
  });
  const last = peaks.find((p) => p.u === memory.get("last").url);
  if (last && scroller.scrollWidth > scroller.clientWidth) {
    scroller.scrollLeft = (last.x / range.viewBox.baseVal.width) * scroller.scrollWidth - scroller.clientWidth / 2;
  }
}
showDone();

// A link to a part opens it, also when it was folded.
const unfold = () => {
  const target = location.hash ? document.getElementById(decodeURIComponent(location.hash.slice(1))) : null;
  if (target?.closest(".problem[hidden]")) $$(".problem-tools [aria-pressed='true']").forEach((button) => button.click());
  for (let node = target; node; node = node.parentElement) if (node.tagName === "DETAILS") node.open = true;
  if (target) requestAnimationFrame(() => target.scrollIntoView());
};
addEventListener("hashchange", unfold);
if (location.hash) unfold();

// The small photo of a lesson grows into its cover (browsers without this just open the page).
document.addEventListener("click", (event) => {
  const photo = event.target.closest(".lessons a, .ways .next")?.querySelector("img.thumb");
  if (photo && !event.metaKey && !event.ctrlKey) {
    const cover = $(".cover-photo");
    if (cover) cover.style.viewTransitionName = "none";
    photo.style.viewTransitionName = "cover";
  }
});

// ---------------------------------------------------------------- videos play where they are
document.addEventListener("click", (event) => {
  const link = event.target.closest("a.video");
  if (!link || event.metaKey || event.ctrlKey || event.shiftKey) return;
  event.preventDefault();
  $$(".player").forEach((other) => { other.previousElementSibling.hidden = false; other.remove(); });
  const start = link.dataset.start ? `&start=${link.dataset.start}` : "";
  const title = $(".video-title", link).textContent;
  const close = make("button", { type: "button", textContent: "Փակել" });
  const player = make("div", { className: "player" },
    make("iframe", { src: `https://www.youtube-nocookie.com/embed/${link.dataset.video}?autoplay=1${start}`, title, allow: "autoplay; encrypted-media; picture-in-picture; fullscreen", allowFullscreen: true, referrerPolicy: "strict-origin-when-cross-origin" }),
    make("p", { className: "player-line" }, make("b", { textContent: title }), make("a", { href: link.href, textContent: "Բացել YouTube-ում" }), close));
  close.addEventListener("click", () => { link.hidden = false; player.remove(); link.focus(); });
  link.hidden = true;
  link.after(player);
  $("iframe", player).focus();
});

// ---------------------------------------------------------------- inside a lesson
$$("div.code").forEach((block) => {
  const button = make("button", { type: "button", className: "copy", textContent: "Պատճենել" });
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("code", block).textContent);
      button.textContent = "Պատճենված է";
    } catch {
      button.textContent = "Չստացվեց";
    }
    setTimeout(() => { button.textContent = "Պատճենել"; }, 1600);
  });
  block.append(button);
});
$$(".prose :is(h2, h3, h4)[id]").forEach((head) => {
  if (head.closest(".callout")) return;
  head.append(make("a", { className: "anchor", href: "#" + head.id, textContent: "#", ariaLabel: "Հղում այս բաժնին" }));
});
const zoom = $(".zoom");
$$(".prose img, .cover-photo").filter((image) => !image.closest("a")).forEach((image) => {
  image.tabIndex = 0;
  image.setAttribute("role", "button");
  image.setAttribute("aria-label", ["Մեծացնել նկարը", image.alt].filter(Boolean).join("՝ "));
  const open = () => {
    Object.assign($("img", zoom), { src: image.currentSrc || image.src, alt: image.alt });
    zoom.showModal();
  };
  image.addEventListener("click", open);
  image.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") { event.preventDefault(); open(); }
  });
});
zoom.addEventListener("click", () => zoom.close());

const toc = $(".toc");
if (toc) {
  const entries = $$("a", toc).map((link) => ({ link, item: link.parentElement, head: document.getElementById(decodeURIComponent(link.hash.slice(1))) })).filter((e) => e.head);
  // Fourth-level entries belong to the last entry above them and are shown only while one reads that part.
  let group = -1;
  entries.forEach((entry, i) => { if (!entry.item.classList.contains("l4")) group = i; entry.group = group; });
  let current;
  const follow = () => {
    let now = entries[0];
    for (const entry of entries) if (entry.head.getBoundingClientRect().top < 150) now = entry;
    if (!now || now === current) return;
    current = now;
    entries.forEach((e) => {
      e.link.toggleAttribute("aria-current", e === now);
      e.item.classList.toggle("near", e.group === now.group);
    });
    const { offsetTop, offsetHeight } = now.item;
    if (offsetTop < toc.scrollTop + 40 || offsetTop + offsetHeight > toc.scrollTop + toc.clientHeight - 60) toc.scrollTop = offsetTop - toc.clientHeight / 2;
  };
  let waiting = false;
  addEventListener("scroll", () => {
    if (waiting) return;
    waiting = true;
    requestAnimationFrame(() => { waiting = false; follow(); });
  }, { passive: true });
  follow();
}
const side = $(".side-box");
if (side && matchMedia("(min-width: 56.01rem)").matches) {
  side.open = true;
  const here = $("[aria-current]", side);
  $(".side").scrollTop = here.offsetTop - 170;               // near the top: under a cover only that part is visible
}

const plots = $$(".plot");
if (plots.length) {
  let library;
  const load = () => (library ||= new Promise((resolve, reject) => {
    document.head.append(make("script", { src: "https://cdn.plot.ly/plotly-3.1.0.min.js", onload: resolve, onerror: () => reject(new Error("plotly did not load")) }));
  }));
  const watch = new IntersectionObserver((seen) => seen.filter((s) => s.isIntersecting).forEach(async ({ target }) => {
    watch.unobserve(target);
    const { data, layout } = JSON.parse($("script", target).textContent);
    try {
      await load();
      await Plotly.newPlot(target, data, { ...layout, autosize: true }, { responsive: true, displaylogo: false });
    } catch (error) {
      console.error(error);
      target.textContent = "Գրաֆիկը չբացվեց։ Ստուգեք ինտերնետը և թարմացրեք էջը։";
    }
  }), { rootMargin: "300px" });
  plots.forEach((plot) => watch.observe(plot));
}

// ---------------------------------------------------------------- problems
const tools = $(".problem-tools");
$$("section.problem").forEach((box) => {
  const head = $("h4", box);
  box.dataset.key = `${HERE}#${head.id}`;
  head.append(make("button", { type: "button", className: "tick", ariaLabel: "Լուծված է", title: "Լուծված է" }));
});
const problems = $$(".problem[data-level]");
function showSolved() {
  const solved = memory.get("solved");
  problems.forEach((box) => {
    const yes = Boolean(solved[box.dataset.key]);
    box.classList.toggle("solved", yes);
    $(".tick", box)?.setAttribute("aria-pressed", yes);
  });
  if (tools) $("span", tools).textContent = `Լուծված է ${problems.filter((p) => p.classList.contains("solved")).length}/${problems.length}`;
}
if (problems.length) {
  if (tools) {
    const kinds = [["🧀", (p) => p.dataset.level === "1"], ["🧀🧀", (p) => p.dataset.level === "2"], ["🧀🧀🧀", (p) => p.dataset.level === "3"], ["🎁", (p) => "bonus" in p.dataset]];
    const on = new Set();
    const filter = () => {
      problems.forEach((p) => { p.hidden = on.size > 0 && ![...on].some((test) => test(p)); });
      $$(".problem-group").forEach((g) => { g.hidden = !$(".problem:not([hidden])", g); });
    };
    kinds.forEach(([label, test]) => {
      const count = problems.filter(test).length;
      if (!count) return;
      const button = make("button", { type: "button", textContent: `${label} ${count}`, ariaPressed: "false" });
      button.addEventListener("click", () => {
        if (on.has(test)) on.delete(test); else on.add(test);
        button.setAttribute("aria-pressed", on.has(test));
        filter();
      });
      tools.append(button);
    });
    const dice = make("button", { type: "button", textContent: "🎲 Պատահական խնդիր" });
    dice.addEventListener("click", () => {
      const open = problems.filter((p) => !p.hidden && !p.classList.contains("solved"));
      if (!open.length) return say("Այստեղ բոլոր խնդիրները լուծված են");
      const pick = open[Math.floor(Math.random() * open.length)];
      pick.scrollIntoView({ block: "center", behavior: calm.matches ? "auto" : "smooth" });
      pick.classList.remove("found-problem");
      void pick.offsetWidth;                                 // restarts the highlight when the same one is picked again
      pick.classList.add("found-problem");
    });
    tools.append(dice, make("span"));
  }
  document.addEventListener("click", (event) => {
    const box = event.target.closest(".problem .tick")?.closest(".problem");
    if (box) {
      memory.toggle("solved", box.dataset.key);
      showSolved();
    }
  });
  showSolved();
}

const refresh = () => { showDone(); if (problems.length) showSolved(); };
addEventListener("storage", refresh);
addEventListener("pageshow", (event) => event.persisted && refresh());

// ---------------------------------------------------------------- search
const search = $("dialog.search");
const field = $("input", search);
const found = $("ol", search);
const note = $(".search-note", search);
// Stress and question marks sit inside Armenian words, and և is also typed as եւ.
const plain = (text) => text.toLowerCase().replace(/[՛՜՞՟]/g, "").replace(/եւ/g, "և");
let index;
const loadIndex = () => (index ||= fetch(UP + "search.json").then((r) => {
  if (!r.ok) throw new Error(`search.json: ${r.status}`);
  return r.json();
}).then(({ pages, rows }) => ({
  pages,
  rows: rows.map(([page, id, title, text, mark]) => ({ page: pages[page], id, title, text, mark, whole: !title, a: plain(title || `${pages[page].n} ${pages[page].t}`), b: plain(text), p: plain(`${pages[page].n} ${pages[page].t}`) })),
})).catch((error) => { index = null; throw error; }));

function marked(text, words) {
  const low = plain(text);
  const node = make("span");
  if (low.length !== text.length) { node.textContent = text; return node; }
  let at = 0;
  while (at < text.length) {
    const next = words.map((w) => [low.indexOf(w, at), w.length]).filter(([i]) => i >= 0).sort((x, y) => x[0] - y[0] || y[1] - x[1])[0];
    if (!next) break;
    node.append(text.slice(at, next[0]), make("mark", { textContent: text.slice(next[0], next[0] + next[1]) }));
    at = next[0] + next[1];
  }
  node.append(text.slice(at));
  return node;
}

function choose(item) {
  $$("[aria-selected]", found).forEach((li) => li.setAttribute("aria-selected", li === item));
  if (item) field.setAttribute("aria-activedescendant", item.id); else field.removeAttribute("aria-activedescendant");
  item?.scrollIntoView({ block: "nearest" });
}

let loaded = false;
async function look() {
  const query = field.value;
  const words = plain(query).split(/\s+/).filter(Boolean);
  if (!words.length) { found.replaceChildren(); note.textContent = ""; return; }
  let data;
  if (!loaded) note.textContent = "Բեռնվում է…";
  try {
    data = await loadIndex();
    loaded = true;
  } catch (error) {
    console.error(error);
    note.textContent = "Որոնումը չբեռնվեց։ Ստուգեք ինտերնետը և փորձեք նորից։";
    return;
  }
  if (query !== field.value) return;
  const hits = [];
  data.rows.forEach((row, order) => {
    let score = 0;
    for (const word of words) {
      const start = (text) => text.startsWith(word) || text.includes(" " + word);
      const value = (start(row.a) ? 12 : row.a.includes(word) ? 7 : 0) + (row.p.includes(word) ? (row.whole ? 8 : 3) : 0) + (start(row.b) ? 3 : row.b.includes(word) ? 1 : 0);
      if (!value) return;
      score += value;
    }
    hits.push([score - order / 1e5, row]);
  });
  hits.sort((x, y) => y[0] - x[0]);
  const perPage = new Map();
  const shown = hits.filter(([, row]) => {
    const n = (perPage.get(row.page) || 0) + 1;
    perPage.set(row.page, n);
    return n <= 4;
  }).slice(0, 24);
  found.replaceChildren(...shown.map(([, row], place) => {
    const video = row.mark.startsWith("▶");
    const link = make("a", { href: UP + row.page.u + (row.id ? "#" + row.id : ""), tabIndex: -1 });
    link.append(make("b", {}, marked(row.title || row.page.t, words), row.mark && !video ? ` ${row.mark}` : ""));
    const at = words.map((w) => row.b.indexOf(w)).filter((i) => i >= 0).sort((x, y) => x - y)[0];
    const piece = at === undefined ? "" : (at > 40 ? "… " : "") + row.text.slice(Math.max(0, at - 40), at + 110);
    link.append(make("small", {}, `${row.page.p}, ${row.page.n} ${row.page.t}${video ? ", տեսադաս" : ""}`.replace(",  ", ", ")));
    if (piece) link.append(make("small", {}, marked(piece, words)));
    const item = make("li", { id: `found-${place}` }, link);
    item.style.setProperty("--c", row.page.c);
    item.setAttribute("role", "option");
    item.setAttribute("aria-selected", "false");
    return item;
  }));
  found.scrollTop = 0;
  choose(found.firstElementChild);
  note.textContent = shown.length ? "" : "Ոչինչ չգտնվեց։ Փորձեք ավելի կարճ բառ կամ թեմայի անգլերեն անունը։";
}

function openSearch() {
  if (search.open) return;
  search.showModal();
  field.select();
  loadIndex().catch(console.error);
}
$$("[data-search]").forEach((button) => {
  button.addEventListener("click", openSearch);
  button.addEventListener("pointerenter", () => loadIndex().catch(console.error), { once: true });
});
field.addEventListener("input", look);
found.addEventListener("pointermove", (event) => choose(event.target.closest("li")));
search.addEventListener("click", (event) => { if (event.target === search || event.target.closest("#found a")) search.close(); });
search.addEventListener("keydown", (event) => {
  if (event.target !== field) return;
  const now = $("[aria-selected='true']", found);
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    choose((event.key === "ArrowDown" ? now?.nextElementSibling : now?.previousElementSibling) || now);
  } else if (event.key === "Enter") {
    event.preventDefault();
    if (now) { search.close(); $("a", now).click(); }
  }
});
addEventListener("keydown", (event) => {
  const typing = event.target.closest?.("input, textarea, [contenteditable]");
  if ((event.key.toLowerCase() === "k" || event.code === "KeyK") && (event.ctrlKey || event.metaKey) || event.key === "/" && !typing) {
    event.preventDefault();
    openSearch();
  }
});
