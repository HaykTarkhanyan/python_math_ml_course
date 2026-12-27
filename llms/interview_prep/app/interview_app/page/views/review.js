// After an interview: every question with the points of a good answer, which of them were there, and where to read more.
import { busy, call, fill, go, lessonLinks, make, problemPlace, showProblem } from "../dom.js";
import { cheese, count, legend, questionMarks } from "../marks.js";
import { date, price, state, t, topicName } from "../texts.js";
import { addLine } from "./call.js";

export async function review(place, id) {
  let interview = await call("GET", `/interviews/${id}`);
  const head = make("div");
  const body = make("div");
  place.append(head, body);
  draw();
  if (interview.parts.some(({ check }) => !check)) check();

  function draw() {
    const checked = interview.parts.filter((part) => part.check).flatMap((part) => part.check.points);
    const { job, lines, parts, started_at } = interview;
    fill(head,
      make("h1", {}, checked.length ? t("points_of", count(checked)) : t("review_title")),
      make("p", { class: "soft" }, [date(started_at), job && `${job.company}, ${job.title}`].filter(Boolean).join(". ")),
      // only when the check is in it too: before that the price is not complete
      interview.dollars !== null && parts.every((part) => part.check) && make("p", { class: "cost" }, t("whole_cost", { price: price(interview.dollars) })),
      checked.length > 0 && legend());
    fill(body,
      ...parts.map(card),
      parts.length === 0 && make("p", {}, t("nothing_said")),
      lines.length > 0 && conversation(lines),
      make("div", { class: "row" }, make("a", { class: "button", href: "#/" }, t("new_interview")), deleteButton()),
      problemPlace());
  }

  async function check() {
    const note = make("p", { class: "checking", role: "status" }, t("checking"));
    head.append(note);
    try {
      await call("POST", `/interviews/${id}/check`);
    } catch (error) {
      const again = make("button", { type: "button", class: "quiet", onclick() { again.remove(); check(); } }, t("check_again"));
      note.className = "problem";
      showProblem(note, error);
      note.append(" ", again);
      return;
    }
    interview = await call("GET", `/interviews/${id}`);
    draw();
  }

  function card(part) {
    const points = part.points[interview.language];
    return make("section", { class: "card question" },
      make("p", { class: "facts soft" }, topicName(part.topic), cheese(part.difficulty), part.check && questionMarks(part.check.points)),
      make("h2", { class: "asked" }, part.question[interview.language]),
      make("ul", { class: "points" }, points.map((text, i) => pointLine(part, text, i))),
      part.check && make("div", { class: "advice" }, make("b", {}, t("advice")), make("p", {}, part.check.advice)),
      part.turns.length > 0 && make("details", {}, make("summary", {}, t("what_you_said")),
        part.turns.flatMap(({ asked, answer }) => [make("p", { class: "asked" }, asked), make("p", { class: "said" }, answer ?? "")])),
      part.lessons.length > 0 && make("div", {}, make("b", {}, t("lessons")), lessonLinks(part.lessons)),
      make("button", { type: "button", class: "quiet", onclick: ({ target }) => busy(target, () => practiseOne(part)) }, t("practise_again")),
      problemPlace());
  }

  function pointLine(part, text, i) {
    const point = part.check?.points[i];
    if (!point) return make("li", {}, make("i", { class: "unasked" }), make("span", {}, text));
    const verdict = point.objected ? "covered" : point.verdict;
    const object = (objected) => async () => {
      await call("PUT", `/interviews/${id}/objections`, { question_id: part.id, point: i, objected });
      point.objected = objected;
      draw();
    };
    return make("li", { class: verdict }, make("i", { class: verdict }),
      make("span", {}, text,
        point.quote && make("q", {}, t("you_said", { quote: point.quote })),
        point.objected && make("em", {}, t("objected"))),
      make("small", {}, point.objected ? make("button", { type: "button", class: "plain", onclick: object(false) }, t("take_back"))
        : [t(verdict), verdict !== "covered" && make("button", { type: "button", class: "plain", onclick: object(true) }, t("object"))]));
  }

  function deleteButton() {
    const button = make("button", { type: "button", class: "plain" }, t("delete_interview"));
    button.addEventListener("click", () => {
      if (button.dataset.sure) return busy(button, async () => { await call("DELETE", `/interviews/${id}`); go("progress"); });
      button.dataset.sure = "yes";
      button.textContent = t("really_delete");
    });
    return button;
  }
}

function conversation(lines) {
  const place = make("div", { class: "lines" });
  for (const { who, text } of lines) addLine(place, who, text);
  return make("details", { class: "card" }, make("summary", {}, t("conversation")), place);
}

// One question alone, typed. A question of a job needs its job
export async function practiseOne({ id, topic }) {
  const { id: interviewId } = await call("POST", "/interviews",
    { kind: "typed", questions: 1, only: id, job: topic === "job" ? id.split(":")[0] : null, language: state.language });
  go(`interviews/${interviewId}`);
}
