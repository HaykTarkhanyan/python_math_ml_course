// How well something went, drawn the same way everywhere: one upright mark for each point of a good answer.
//   covered  full, blue      partly  half full, orange      missing  hollow, red      not asked yet  a thin grey line
// The shape says the same as the colour, for everybody who does not see the difference between red and blue.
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

// The marks of one question. Without points: it was never asked
export function questionMarks(points, howMany) {
  const verdicts = points ? points.map(verdictOf) : Array(howMany).fill("unasked");
  const label = points ? t("points_of", count(points)) : t("never_asked");
  return make("span", { class: "marks", role: "img", "aria-label": label, title: label }, verdicts.map((verdict) => make("i", { class: verdict })));
}

// One mark for a whole question: used where a topic is one line
export function topicMarks(questions, progress) {
  const marks = questions.map(({ id }) => {
    const points = progress[id]?.points;
    if (!points) return "unasked";
    return share(points) >= 0.75 ? "covered" : share(points) >= 0.4 ? "partly" : "missing";
  });
  const asked = marks.filter((mark) => mark !== "unasked").length;
  const label = t("asked_of", { asked, of: questions.length });
  return make("span", { class: "marks", role: "img", "aria-label": label, title: label }, marks.map((mark) => make("i", { class: mark })));
}

export function legend(whole = false) {
  const names = whole ? ["went_well", "went_partly", "went_badly", "never_asked"] : ["covered", "partly", "missing"];
  const looks = ["covered", "partly", "missing", "unasked"];
  return make("p", { class: "legend soft" }, names.map((name, i) => make("span", {}, make("span", { class: "marks" }, make("i", { class: looks[i] })), t(name))));
}
