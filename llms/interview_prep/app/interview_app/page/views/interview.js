// Question by question: read or hear the question, type or say the answer, correct it, send it.
import { busy, call, fill, make, problemPlace, showProblem } from "../dom.js";
import { cheese } from "../marks.js";
import { play, record } from "../sound.js";
import { t } from "../texts.js";

export async function interview(place, id) {
  const { kind, waiting, parts } = await call("GET", `/interviews/${id}`);
  let turn;               // the question that is waiting: { position, number, of, kind, asked }
  let voice;              // the question that is being read aloud, if any
  let listening;          // the recording that is running, if any
  let left = false;       // somebody has gone to another page

  const past = make("section", { class: "past" });
  const where = make("p", { class: "soft" });
  const asked = make("p", { class: "asked", "aria-live": "polite" });
  const text = make("textarea", { id: "text", maxlength: 3000, required: true });
  const send = make("button", {}, t("send"));
  const says = make("p", { class: "soft", role: "status" });
  const level = make("meter", { min: 0, max: 1, "aria-hidden": "true" });
  const talk = make("button", { type: "button", onclick: () => (listening ? listening.finish() : listen()) }, t("talk"));
  const again = make("button", { type: "button", class: "quiet", onclick: readAloud }, t("listen_again"));
  const stop = make("button", {
    type: "button", class: "plain",
    onclick: () => busy(stop, async () => { await call("POST", `/interviews/${id}/end`); finish(); }),
  }, t("stop_here"));

  const form = make("form", { class: "turn", onsubmit: answer }, where, asked,
    kind === "voice" && make("div", { class: "voice" }, talk, again, level, says),
    make("label", { for: "text" }, t("your_answer")), text,
    make("div", { class: "row" }, send, stop), problemPlace());
  for (const part of parts) for (const said of part.turns) if (said.answer !== null) remember(said.asked, said.answer);
  place.append(past, form);
  ask(waiting);

  function ask(next) {
    turn = next;
    fill(where, t(turn.kind === "follow_up" ? "follow_up_of" : "question_of", turn), " ", cheese(turn.difficulty));
    asked.textContent = turn.asked;
    text.value = "";
    form.scrollIntoView({ block: "nearest" });
    if (kind === "voice") readAloud();
    else text.focus();
  }

  function answer(event) {
    event.preventDefault();
    busy(send, async () => {
      voice?.stop();
      const said = text.value;
      const reply = await call("POST", `/interviews/${id}/answers`, { position: turn.position, text: said });
      remember(turn.asked, said);
      if (reply.turn) ask(reply.turn);
      else finish();
    });
  }

  function remember(question, said) {
    past.append(make("p", { class: "asked" }, question), make("p", { class: "said" }, said));
  }

  function finish() {
    dispatchEvent(new Event("hashchange"));                      // the same address now shows the review
  }

  // ---------------------------------------------------------------- by voice
  async function readAloud() {
    // the question, and then the microphone opens by itself, unless something else has happened in the meantime
    voice?.stop();
    const reading = play(`/interviews/${id}/turns/${turn.position}/sound`);
    voice = reading;
    says.textContent = t("asking");
    try {
      await reading.ended;
    } catch (error) {
      if (voice === reading) showProblem(says, error);
      return;
    }
    if (voice === reading && !text.value && !left) listen();
  }

  async function listen() {
    voice?.stop();
    voice = null;
    talk.disabled = true;
    try {
      listening = await record((loudness) => { level.value = loudness; });
      showListening(true);
      const recording = await listening.recording;
      showListening(false);
      if (left) return;

      talk.disabled = true;
      says.textContent = t("writing_down");
      const heard = await call("POST", `/interviews/${id}/recordings`, recording);
      text.value = `${text.value} ${heard.text}`.trim();           // a second recording is added to the first
      says.textContent = t("check_text");
    } catch (error) {
      showProblem(says, error);
    }
    talk.disabled = send.disabled = again.disabled = false;
  }

  function showListening(on) {
    if (!on) listening = null;
    talk.disabled = false;
    talk.classList.toggle("listening", on);
    talk.textContent = t(on ? "done" : "talk");
    send.disabled = again.disabled = true;                         // until the words are in the box
    if (on) says.textContent = t("listening");
  }

  return () => { left = true; voice?.stop(); listening?.finish(); };
}
