// All questions, to study: how each one went, what a good answer contains, where the course taught it.
import { busy, call, fill, lessonLinks, make, problemPlace } from "../dom.js";
import { cheese, legend, questionMarks, share } from "../marks.js";
import { state, t, topicName } from "../texts.js";
import { practiseOne } from "./review.js";

const FILTERS = {
  all: () => true,
  weak: (points) => points && share(points) < 0.75,
  new: (points) => !points,
};

export async function questions(place) {
  const [bank, progress] = await Promise.all([call("GET", "/bank"), call("GET", "/progress")]);
  let filter = "all";
  const tools = make("div", { class: "tools" });
  const list = make("div");
  fill(place, make("h1", {}, t("questions_title")), make("p", { class: "lead" }, t("questions_lead")), tools, make("p", { class: "soft small" }, t("cheese_legend")), Object.keys(progress).length > 0 && legend(), list);
  draw();

  function draw() {
    tools.replaceChildren(...Object.keys(FILTERS).map((name) =>
      make("button", { type: "button", class: "plain", "aria-pressed": String(name === filter), onclick() { filter = name; draw(); } }, t(`filter_${name}`))));
    const shown = bank.questions.filter(({ id }) => FILTERS[filter](progress[id]?.points));
    list.replaceChildren(...bank.topics.map((topic) => [topic, shown.filter((question) => question.topic === topic)])
      .filter(([, ofTopic]) => ofTopic.length)
      .map(([topic, ofTopic]) => make("section", {}, make("h2", {}, topicName(topic)), ofTopic.map((question) => questionLine(question, progress)))));
    if (!shown.length) list.append(make("p", { class: "soft" }, t("filter_empty")));
  }
}

// One question that opens. Used here and on the page of a job
export function questionLine(question, progress) {
  const points = question.points[state.language];
  const last = progress[question.id];
  return make("details", { class: "card question" },
    make("summary", {},
      make("span", {}, make("span", { class: "asked" }, question.question[state.language]),
        make("span", { class: "facts soft small" }, cheese(question.difficulty), last && t("practised", { n: last.times }))),
      questionMarks(last?.points)),
    make("details", { class: "answer" }, make("summary", {}, t("show_points")),
      make("ul", { class: "points" }, points.map((text, i) => {
        const point = last?.points[i];
        const verdict = point ? (point.objected ? "covered" : point.verdict) : "unasked";
        return make("li", { class: verdict }, make("i", { class: verdict }), make("span", {}, text));
      }))),
    question.lessons.length > 0 && make("div", {}, make("b", {}, t("lessons")), lessonLinks(question.lessons)),
    make("div", { class: "row" },
      make("button", { type: "button", class: "quiet", onclick: ({ target }) => busy(target, () => practiseOne(question)) }, t("practise_this")),
      last && make("a", { href: `#/interviews/${last.interview}` }, t("last_time"))),
    problemPlace());
}
