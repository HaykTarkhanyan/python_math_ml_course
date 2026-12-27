// How well something went, drawn the same way everywhere: one dot for each point of a good answer.
//   covered  a full dot, blue      partly  a half dot, orange      missing  a ring, red      not asked yet  a small grey dot
// The shape says the same as the colour, for everybody who does not see the difference between red and blue.
// What was never asked gets no dots at all: a row of empty shapes looks like letters that are missing.
import { make } from "./dom.js";
import { t } from "./texts.js";

const WORTH = { covered: 1, partly: 0.5, missing: 0 };           // the same numbers as in checks.py

export function verdictOf(point) {
  return point.objected ? "covered" : point.verdict;
}

// points: [{ verdict, objected }]. Returns { got, of }
export function count(points) {
  return { got: points.reduce((sum, point) => sum + WORTH[verdictOf(point)], 0), of: points.length };
}

export function share(points) {
  const { got, of } = count(points);
  return of ? got / of : 0;
}

// The dots of one question. Without points it was never asked, and there is nothing to draw
export function questionMarks(points) {
  if (!points) return null;
  const label = t("points_of", count(points));
  return make("span", { class: "marks", role: "img", "aria-label": label, title: label }, points.map((point) => make("i", { class: verdictOf(point) })));
}

// How hard it is, in cheeses, as on the homework pages of the course. Questions saved before there were cheeses have none
export function cheese(level, name = "difficulty_of") {
  if (!level) return null;
  const label = t(name, { n: level });
  return make("span", { class: "cheese", role: "img", "aria-label": label, title: label }, "🧀".repeat(Math.round(level)));
}

export function averageCheese(questions) {
  const levels = questions.map(({ difficulty }) => difficulty).filter(Boolean);
  const average = levels.reduce((sum, level) => sum + level, 0) / levels.length;
  return cheese(levels.length ? Math.round(average * 10) / 10 : null, "average_difficulty");
}

// One dot for a whole question: used where a topic is one line. A topic that nobody has asked about only says how many questions it has
export function topicMarks(questions, progress) {
  if (!questions.some(({ id }) => progress[id])) return make("span", { class: "soft" }, t("n_questions", { n: questions.length }));
  const marks = questions.map(({ id }) => {
    const points = progress[id]?.points;
    if (!points) return "unasked";
    return share(points) >= 0.75 ? "covered" : share(points) >= 0.4 ? "partly" : "missing";
  });
  const asked = marks.filter((mark) => mark !== "unasked").length;
  const label = t("asked_of", { asked, of: questions.length });
  return make("span", { class: "marks", role: "img", "aria-label": label, title: label },
    marks.map((mark) => make("i", { class: mark })), make("small", { class: "soft" }, `${asked}/${questions.length}`));
}

export function legend(whole = false) {
  const names = whole ? ["went_well", "went_partly", "went_badly", "never_asked"] : ["covered", "partly", "missing"];
  const looks = ["covered", "partly", "missing", "unasked"];
  return make("p", { class: "legend soft" }, names.map((name, i) => make("span", {}, make("span", { class: "marks" }, make("i", { class: looks[i] })), t(name))));
}
