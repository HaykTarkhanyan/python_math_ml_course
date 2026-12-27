// The jobs somebody prepares for: paste two texts, get a plan.
import { busy, call, go, make, problemPlace } from "../dom.js";
import { topicMarks } from "../marks.js";
import { state, t, topicName } from "../texts.js";
import { questionLine } from "./questions.js";

export async function jobs(place, which) {
  if (which === "new") return newJob(place);
  const [all, bank, progress] = await Promise.all(["/jobs", "/bank", "/progress"].map((path) => call("GET", path)));
  place.append(
    make("h1", {}, t("jobs_title")), make("p", { class: "lead" }, t("jobs_lead")),
    make("a", { class: "button", href: "#/jobs/new" }, t("add_job")),
    ...all.map((job, i) => jobCard(job, bank, progress, which ? job.id === which : i === 0)));
}

function newJob(place) {
  const about = make("textarea", { id: "about", maxlength: 8000, rows: 7 });
  const description = make("textarea", { id: "description", maxlength: 8000, minlength: 40, rows: 12, required: true });
  const button = make("button", {}, t("make_plan"));
  place.append(make("h1", {}, t("add_job")), make("form", {
    onsubmit(event) {
      event.preventDefault();
      busy(button, async () => {
        const { id } = await call("POST", "/jobs", { about: about.value, description: description.value });
        go(`jobs/${id}`);
      }, { waiting: t("making_plan") });
    },
  },
    make("label", { for: "description" }, make("b", {}, t("job_text")), make("span", { class: "soft" }, t("job_hint"))), description,
    make("label", { for: "about" }, make("b", {}, t("company_text")), make("span", { class: "soft" }, t("company_hint"))), about,
    button, problemPlace()));
  description.focus();
}

function jobCard(job, bank, progress, open) {
  const language = state.language;
  const ofTopic = (topic) => bank.questions.filter((question) => question.topic === topic);
  return make("details", { class: "job", open },
    make("summary", {}, make("h2", {}, job.company), make("span", { class: "soft" }, job.title)),
    make("p", { class: "lead" }, job.summary[language]),
    make("a", { class: "button", href: `#/practice/${job.id}` }, t("practise_job")),

    make("h3", {}, t("important_topics")),
    make("ul", { class: "why" }, job.topics.map(({ topic, why }) =>
      make("li", {}, make("b", {}, topicName(topic)), topicMarks(ofTopic(topic), progress), make("span", {}, why[language])))),
    make("h3", {}, t("company_questions")), job.questions.map((question) => questionLine(question, progress)),
    make("h3", {}, t("ask_them")), make("ul", {}, job.ask_them[language].map((text) => make("li", {}, text))),
    job.not_covered.length > 0 && [make("h3", {}, t("not_covered")), make("p", {}, job.not_covered.join(", "))],

    make("details", { class: "answer" }, make("summary", {}, t("pasted")), make("p", { class: "pasted" }, job.description), make("p", { class: "pasted" }, job.about)),
    !job.ready_made && deleteButton(job), problemPlace());
}

function deleteButton(job) {
  const button = make("button", { type: "button", class: "plain" }, t("delete_job"));
  button.addEventListener("click", () => {
    if (button.dataset.sure) return busy(button, async () => { await call("DELETE", `/jobs/${job.id}`); button.closest(".job").remove(); });
    button.dataset.sure = "yes";
    button.textContent = t("really_delete");
  });
  return button;
}
