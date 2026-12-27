// Choose and start: for which job, which topics, how, how many questions. What was chosen the last time is chosen again.
import { busy, call, fill, go, make, problemPlace, showProblem } from "../dom.js";
import { averageCheese, legend, share, topicMarks } from "../marks.js";
import { dollars, problem, state, t, topicName } from "../texts.js";

export async function practice(place, jobId) {
  const [bank, progress, jobs, history, me] = await Promise.all(
    ["/bank", "/progress", "/jobs", "/interviews", "/me"].map((path) => call("GET", path)));
  state.me = me;

  const last = JSON.parse(localStorage.choice ?? "null");
  const choice = last ?? { job: jobs.at(-1).id, topics: ["job"], kind: "live", questions: 3 };
  if (jobId) Object.assign(choice, { job: jobId, topics: ["job", ...jobs.find((job) => job.id === jobId)?.topics.map(({ topic }) => topic) ?? []] });
  if (!jobs.some((job) => job.id === choice.job)) choice.job = null;

  const form = make("form", { onsubmit: start });
  place.append(make("h1", {}, t("practice_title")), ...unfinished(history), form);
  draw();

  // everything below the title is drawn again after each click: simple, and it can never show an old state
  function draw() {
    const focused = document.activeElement?.id;
    const job = jobs.find(({ id }) => id === choice.job);
    if (!job) choice.topics = choice.topics.filter((topic) => topic !== "job");
    const offered = bank.kinds[choice.kind];
    if (!offered.some(({ questions }) => questions === choice.questions)) choice.questions = 3;
    fill(form,
      make("fieldset", {}, make("legend", {}, t("for_which_job")),
        make("div", { class: "options" },
          jobs.map((each) => option("job", each.id, each.company, each.title)),
          option("job", null, t("no_job")),
          make("a", { class: "option add", href: "#/jobs/new" }, t("add_job")))),
      topics(job),
      make("fieldset", {}, make("legend", {}, t("how")),
        make("div", { class: "options" }, ["live", "voice", "typed"].map((kind) => option("kind", kind, t(kind), t(`${kind}_note`))))),
      make("fieldset", {}, make("legend", {}, t("how_many")),
        make("div", { class: "options short" }, offered.map(({ questions }) => option("questions", questions, String(questions))))),
      summary(offered.find(({ questions }) => questions === choice.questions)));
    if (focused) document.getElementById(focused)?.focus();
  }

  function option(name, value, title, note) {
    const id = `${name}_${value}`;
    return make("label", { class: "option" },
      make("input", { type: "radio", name, id, checked: choice[name] === value, onchange() { choice[name] = value; draw(); } }),
      make("b", {}, title), note && make("span", { class: "soft" }, note));
  }

  function topics(job) {
    const all = [...(job ? ["job"] : []), ...bank.topics];
    const questionsOf = (topic) => (topic === "job" ? job.questions : bank.questions.filter((question) => question.topic === topic));
    const isWeak = (topic) => questionsOf(topic).some(({ id }) => progress[id] && share(progress[id].points) < 0.75);
    const pick = (name, wanted) => make("button", { type: "button", class: "plain", onclick() { choice.topics = wanted; draw(); } }, t(name));
    const weak = all.filter(isWeak);

    return make("fieldset", {}, make("legend", {}, t("which_topics")),
      make("div", { class: "tools" },
        job && pick("for_this_job", ["job", ...job.topics.map(({ topic }) => topic)]),
        weak.length > 0 && pick("weak_ones", weak),
        pick("all", all), pick("none", [])),
      make("div", { class: "topics" }, all.map((topic) => make("label", { class: "option topic" },
        make("input", {
          type: "checkbox", id: `topic_${topic}`, checked: choice.topics.includes(topic),
          onchange({ target }) {
            choice.topics = target.checked ? [...choice.topics, topic] : choice.topics.filter((other) => other !== topic);
            draw();
          },
        }),
        make("b", {}, topicName(topic)),
        make("span", { class: "facts" }, topicMarks(questionsOf(topic), progress), averageCheese(questionsOf(topic)))))),
      Object.keys(progress).length > 0 && legend(true));
  }

  function summary({ minutes, dollars: price }) {
    const place = problemPlace();
    if (me.left < 0.01) {                                        // nothing left: say it here, and not only after a click
      showProblem(place, problem("allowance"));
      return make("div", { class: "start" }, place);
    }
    const cents = Math.round(price * 100);
    const tooLittle = choice.kind === "live" && me.left < price;
    return make("div", { class: "start" },
      make("div", {},
        make("p", {}, cents >= 1 && choice.kind !== "typed" ? t("about", { minutes, cents }) : t("about_free", { minutes })),
        make("p", { class: "soft" }, tooLittle ? t("too_little") : t("left", { dollars: dollars(me.left) }))),
      make("button", { disabled: choice.topics.length === 0, title: choice.topics.length === 0 ? t("choose_topic") : null }, t("begin")),
      place);
  }

  function start(event) {
    event.preventDefault();
    busy(form.querySelector(".start button"), async () => {
      localStorage.choice = JSON.stringify(choice);
      const { id } = await call("POST", "/interviews", { ...choice, language: state.language });
      go(`interviews/${id}`);
    });
  }
}

function unfinished(history) {
  const open = history.find((interview) => !interview.finished);
  if (!open) return [];
  return [make("p", { class: "unfinished" },
    t("unfinished", { topics: open.topics.map(topicName).join(", ") }), make("a", { class: "button quiet", href: `#/interviews/${open.id}` }, t("go_on")))];
}
