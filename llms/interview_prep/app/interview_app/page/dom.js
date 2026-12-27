// Small helpers for all views: make an element, talk to the server, keep a button busy.
import { ASK_THE_OWNER, TELEGRAM, problem, t } from "./texts.js";

// make("p", { class: "soft", onclick: f }, "text", another element, null ...)
// Text always becomes text, never HTML: an answer may contain <b> or worse
export function make(tag, options = {}, ...children) {
  const made = document.createElement(tag);
  for (const [name, value] of Object.entries(options)) {
    if (value === null || value === undefined || value === false) continue;
    if (name.startsWith("on")) made.addEventListener(name.slice(2), value);
    else made.setAttribute(name, value === true ? "" : value);
  }
  return fill(made, ...children);
}

// Puts these into a place, instead of what was there. null and false are left out: `condition && something` can stand in the list
export function fill(place, ...children) {
  place.replaceChildren(...children.flat().filter((child) => child !== null && child !== undefined && child !== false));
  return place;
}

// One request. A recording (Blob) goes as it is, everything else as JSON. A refusal becomes an Error with the server's code
export async function call(method, path, body) {
  const options = { method };
  if (body instanceof Blob) options.body = body;
  else if (body) Object.assign(options, { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw problem("no_connection");
  }
  const data = await response.json();
  if (!response.ok) throw problem(data.error);
  return data;
}

// One click, one request. While `work` runs, the form's buttons sleep; if it fails, the reason appears and nothing is lost
export async function busy(button, work, { waiting = t("waiting") } = {}) {
  const form = button.closest("form, .card, .page");
  const place = form.querySelector(".problem");
  const buttons = [...form.querySelectorAll("button")].filter((each) => !each.disabled);
  const label = button.textContent;
  buttons.forEach((each) => { each.disabled = true; });
  button.textContent = waiting;
  if (place) place.textContent = "";
  try {
    await work();
  } catch (error) {
    if (!place) throw error;
    showProblem(place, error);
  }
  buttons.forEach((each) => { each.disabled = false; });
  button.textContent = label;
}

// The reason, and a link to Telegram if only the owner can help
export function showProblem(place, error) {
  fill(place, error.message, ASK_THE_OWNER.includes(error.code) && [" ", make("a", { href: TELEGRAM, target: "_blank", rel: "noopener" }, t("write_to_owner"))]);
}

export function problemPlace() {
  return make("p", { class: "problem", role: "alert" });
}

export function go(address) {
  location.hash = `#/${address}`;
}

// The lessons where the course taught something
export function lessonLinks(lessons) {
  return make("ul", { class: "lessons" }, lessons.map(({ title, url }) => make("li", {}, make("a", { href: url, target: "_blank", rel: "noopener" }, title))));
}
