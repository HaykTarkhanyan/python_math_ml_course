// How it is going: every topic as a bar, and every interview so far.
import { call, make } from "../dom.js";
import { count, legend, questionMarks, topicMarks } from "../marks.js";
import { date, t, topicName } from "../texts.js";

export async function progress(place) {
  const [bank, latest, history] = await Promise.all([call("GET", "/bank"), call("GET", "/progress"), call("GET", "/interviews")]);
  place.append(make("h1", {}, t("progress_title")));
  if (!history.length) return place.append(make("p", { class: "lead" }, t("progress_empty")), make("a", { class: "button", href: "#/" }, t("begin")));

  const asked = bank.topics.map((topic) => ({ topic, questions: bank.questions.filter((question) => question.topic === topic) }))
    .filter(({ questions }) => questions.some(({ id }) => latest[id]));
  if (asked.length) {
    place.append(make("h2", {}, t("by_topic")), make("p", { class: "soft" }, t("bar_note")),
      make("div", { class: "bars" }, asked.map(({ topic, questions }) => bar(topic, questions, latest))), legend(true));
  }
  place.append(make("h2", {}, t("history")), make("ul", { class: "history" }, history.map(line)));
}

function bar(topic, questions, latest) {
  const { got, of } = count(questions.flatMap(({ id }) => latest[id]?.points ?? []));
  return make("div", {},
    make("b", {}, topicName(topic)), topicMarks(questions, latest),
    make("span", { class: "bar" }, make("span", { style: `width: ${100 * got / of}%` })),
    make("span", { class: "amount" }, t("points_of", { got, of })));
}

function line(interview) {
  const checks = Object.values(interview.checks);
  const result = !interview.finished ? t("not_finished") : checks.length ? t("points_of", count(checks.flat())) : t("not_checked");
  return make("li", {}, make("a", { href: `#/interviews/${interview.id}` },
    make("span", { class: "soft" }, date(interview.started_at)),
    make("b", {}, interview.topics.map(topicName).join(", ")),
    make("span", { class: "soft" }, [t(interview.kind), interview.job?.company].filter(Boolean).join(", ")),
    make("span", { class: "strips" }, checks.map((points) => questionMarks(points))),
    make("span", { class: "amount" }, result)));
}
