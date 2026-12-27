// The live interview: a call, with nothing to press.
import { busy, call as request, make, problemPlace, showProblem } from "../dom.js";
import { joinCall } from "../live.js";
import { t } from "../texts.js";

export async function call(place, id) {
  const { lines } = await request("GET", `/interviews/${id}`);
  let conversation;       // the call that is open, if any
  let left = false;

  const face = make("div", { class: "face" });
  const state = make("p", { class: "soft", role: "status" }, t("call_ready_note"));
  const caption = make("p", { class: "asked" }, t("call_ready"));
  const button = make("button", { type: "button", onclick: () => (conversation ? wrapUp() : busy(button, join)) }, t(lines.length ? "rejoin" : "call_join"));
  const problem = problemPlace();
  const said = make("section", { class: "lines" });
  place.append(make("section", { class: "card call" }, face, state, caption, button, problem), said);
  for (const { who, text } of lines) addLine(said, who, text);

  async function join() {
    const states = { waiting: t("call_waiting"), listening: t("call_listening"), speaking: t("call_speaking") };
    const opened = await joinCall(id, {
      state(name) { face.className = `face ${name}`; state.textContent = states[name]; },
      level(value) { face.style.setProperty("--level", value); },
      saying(text) { caption.textContent = text; },
      line(who, text) { addLine(said, who, text); },
      finished() { if (!left) dispatchEvent(new Event("hashchange")); },                   // the same address now shows the review
      problem(error) {
        conversation = null;
        showProblem(problem, error);
        face.className = "face";
        state.textContent = "";
        show("rejoin");
      },
    });
    if (left) return opened.leave();
    conversation = opened;
    caption.textContent = "";
    setTimeout(() => show("hang_up"));                           // after busy() has put the old words back
  }

  function wrapUp() {
    conversation.wrapUp();                                       // the interviewer gives the feedback and says goodbye
    show("wrapping_up");
    button.disabled = true;
  }

  function show(name) {
    button.textContent = t(name);
    button.disabled = false;
    button.classList.toggle("quiet", name !== "rejoin");
  }

  return () => { left = true; conversation?.leave(); };
}

// One sentence may come in several pieces: they belong to the same line as long as nobody else speaks
export function addLine(place, who, text) {
  const last = place.lastElementChild;
  if (last?.classList.contains(who)) return last.append(` ${text}`);
  place.append(make("p", { class: `line ${who}` }, make("b", {}, t(who)), text));
}
