// The frame around every page: who is signed in, the menu, and which view belongs to the address.
//   #/              choose and start an interview       views/practice.js
//   #/jobs          the jobs you prepare for            views/jobs.js
//   #/questions     all questions, with their points    views/questions.js
//   #/progress      how it is going, and the history    views/progress.js
//   #/interviews/ID an interview, or its review         views/interview.js, views/call.js, views/review.js
//   #/account       your name, money, language          views/account.js
import { call, fill, make } from "./dom.js";
import { state, setLanguage, t } from "./texts.js";
import { account } from "./views/account.js";
import { call as liveCall } from "./views/call.js";
import { code, welcome } from "./views/welcome.js";
import { interview } from "./views/interview.js";
import { jobs } from "./views/jobs.js";
import { practice } from "./views/practice.js";
import { progress } from "./views/progress.js";
import { questions } from "./views/questions.js";
import { review } from "./views/review.js";

const MENU = { "": practice, practice, jobs, questions, progress };
const top = document.getElementById("top");
const view = document.getElementById("view");
let leave;                       // what the open view wants to do before it goes, for example hang up
let visit = 0;

async function show() {
  leave?.();
  leave = undefined;
  const mine = ++visit;
  const [, name, ...rest] = location.hash.split("/");
  try {
    const wanted = await choose(name ?? "", rest);
    if (mine !== visit) return;                                  // somebody was faster and has clicked again
    showMenu(name ?? "");
    const place = make("div", { class: `page ${wanted.name}` });
    view.replaceChildren(place);
    scrollTo(0, 0);
    const goodbye = await wanted(place, ...rest);
    if (mine === visit) leave = goodbye;
    else goodbye?.();
  } catch (error) {
    if (mine !== visit) return;
    if (error.code === "signed_out") { state.me = null; return show(); }
    view.replaceChildren(make("p", { class: "problem page" }, error.message));
  }
}

// Which view is it? Without a person, and without the class code, there is only one answer
async function choose(name, rest) {
  if (!state.me) return welcome;
  if (state.me.needs_code) return code;
  if (name === "account") return account;
  if (name === "interviews") {
    const { finished, kind } = await call("GET", `/interviews/${rest[0]}`);
    return finished ? review : kind === "live" ? liveCall : interview;
  }
  return MENU[name] ?? practice;
}

function showMenu(name) {
  const link = (to, text) => make("a", { href: `#/${to}`, "aria-current": to === (name === "practice" ? "" : name) ? "page" : null }, text);
  const inside = state.me && !state.me.needs_code;
  document.body.classList.toggle("inside", Boolean(inside));
  document.getElementById("notice").textContent = t("notice");
  fill(top,
    make("a", { class: "brand", href: "#/" }, make("span", { class: "marks", "aria-hidden": "true" },
      make("i", { class: "covered" }), make("i", { class: "partly" }), make("i", { class: "missing" })), t("title")),
    inside && make("nav", {}, link("", t("menu_practice")), link("jobs", t("menu_jobs")), link("questions", t("menu_questions")), link("progress", t("menu_progress"))),
    make("div", { class: "tools" },
      make("button", { class: "plain", type: "button", onclick: switchLanguage, title: state.language === "hy" ? "English" : "Հայերեն" }, state.language === "hy" ? "EN" : "ՀԱՅ"),
      make("button", { class: "plain theme", type: "button", onclick: switchTheme, title: isDark() ? t("light") : t("dark"), "aria-label": isDark() ? t("light") : t("dark") }, make("i")),
      inside && make("a", { class: "me", href: "#/account", title: t("account_title") }, state.me.name)),
  );
}

async function switchLanguage() {
  setLanguage(state.language === "hy" ? "en" : "hy");
  if (state.me) await call("PATCH", "/me", { language: state.language });
  show();
}

function isDark() {
  return document.documentElement.dataset.theme ? document.documentElement.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
}

function switchTheme() {
  document.documentElement.dataset.theme = localStorage.theme = isDark() ? "light" : "dark";
  showMenu(location.hash.split("/")[1] ?? "");
}

// ---------------------------------------------------------------- when the page opens
const invited = new URLSearchParams(location.search).get("code");           // a link with the class code in it, from the group chat
if (invited) {
  sessionStorage.code = invited;                                 // it has to survive the way to Google and back
  history.replaceState(null, "", location.pathname + location.hash);
}
try {
  state.me = await call("GET", "/me");
  setLanguage(state.me.language);
} catch {
  setLanguage(localStorage.language ?? "hy");
}
addEventListener("hashchange", show);
addEventListener("reload_me", async () => { state.me = await call("GET", "/me").catch(() => null); show(); });
show();
