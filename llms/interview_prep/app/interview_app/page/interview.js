// The page of the interview: start, question and answer (again and again), and everything together at the end.
// By voice it is the same interview. The question is read aloud, and what you say is written into the same text box.
const $ = (id) => document.getElementById(id);

let language = "hy";
let topics = [];        // from the server
let interview;          // { id, questions }
let turn;               // the question that is waiting: { position, number, kind, asked }
let voice;              // the question that is being read aloud, if any
let listening;          // the recording that is running, if any

// ---------------------------------------------------------------- 1. the start
$("start").addEventListener("submit", (event) => {
  event.preventDefault();
  whileWaiting($("start"), async () => {
    interview = await call("/interviews", { topic: $("topic").value, language });
    $("start").hidden = true;
    $("voice").hidden = $("how").value !== "voice";
    ask(interview.turn);
  });
});

// ---------------------------------------------------------------- 2. the interview
function ask(next) {
  turn = next;
  $("where").textContent = whereAreWe();
  $("asked").textContent = turn.asked;
  $("text").value = "";
  $("turn").hidden = false;
  if ($("voice").hidden) $("text").focus();
  else readAloud();
}

$("turn").addEventListener("submit", (event) => {
  event.preventDefault();
  whileWaiting($("turn"), async () => {
    voice?.stop();
    const said = $("text").value;
    const reply = await call(`/interviews/${interview.id}/answers`, { position: turn.position, text: said });
    $("past").append(element("div", "tag", whereAreWe()), element("p", "asked", turn.asked), element("p", "said", said));
    if (reply.turn) ask(reply.turn);
    else await showReview();
  });
});

// ---------------------------------------------------------------- by voice
$("again").addEventListener("click", readAloud);
$("talk").addEventListener("click", () => {
  if (listening) listening.finish();
  else listen();
});

async function readAloud() {
  // the question, and then the microphone opens by itself, unless something else has happened in the meantime
  voice?.stop();
  const reading = play(`/interviews/${interview.id}/turns/${turn.position}/sound`);
  voice = reading;
  $("voice_says").textContent = TEXTS[language].asking;
  try {
    await reading.ended;
  } catch (error) {
    if (voice === reading) $("voice_says").textContent = error.message;
    return;
  }
  if (voice === reading && !$("text").value) listen();
}

async function listen() {
  voice?.stop();
  voice = null;
  $("talk").disabled = true;
  try {
    listening = await record((level) => { $("level").value = level; });
    showListening(true);
    const recording = await listening.recording;
    showListening(false);

    $("talk").disabled = true;
    $("voice_says").textContent = TEXTS[language].writing_down;
    const { text } = await call(`/interviews/${interview.id}/recordings`, recording);
    $("text").value = `${$("text").value} ${text}`.trim();         // a second recording is added to the first
    $("voice_says").textContent = TEXTS[language].check_text;
  } catch (error) {
    $("voice_says").textContent = error.message;
  }
  $("talk").disabled = $("send").disabled = $("again").disabled = false;
}

function showListening(on) {
  if (!on) listening = null;
  $("talk").disabled = false;
  $("talk").classList.toggle("listening", on);
  $("talk").textContent = on ? TEXTS[language].done : TEXTS[language].talk;
  $("send").disabled = $("again").disabled = true;                 // until the words are in the box
  if (on) $("voice_says").textContent = TEXTS[language].listening;
}

function whereAreWe() {
  const words = TEXTS[language];
  const place = `${words.question} ${turn.number} / ${interview.questions}`;
  return turn.kind === "follow_up" ? `${place} · ${words.follow_up}` : place;
}

// ---------------------------------------------------------------- 3. the end
async function showReview() {
  const { parts } = await call(`/interviews/${interview.id}`);
  const again = element("button", "", TEXTS[language].again);
  again.addEventListener("click", () => location.reload());

  $("review").replaceChildren(element("h2", "", TEXTS[language].finished), ...parts.map(reviewCard), again);
  $("review").hidden = false;
  $("turn").hidden = true;
  $("past").hidden = true;
  scrollTo(0, 0);
}

function reviewCard(part) {
  const card = element("div", "card");
  for (const { asked, answer } of part.turns) card.append(element("p", "asked", asked), element("p", "said", answer));

  const points = element("ul");
  points.append(...part.points.map((point) => element("li", "", point)));
  card.append(element("div", "tag", TEXTS[language].good_answer), points);

  const lessons = element("ul");
  for (const { title, url } of part.lessons) {
    const link = element("a", "", title);
    link.href = url;
    const item = element("li");
    item.append(link);
    lessons.append(item);
  }
  card.append(element("div", "tag", TEXTS[language].lessons), lessons);
  return card;
}

// ---------------------------------------------------------------- helpers
function element(tag, className = "", text = "") {
  const made = document.createElement(tag);
  made.className = className;
  made.textContent = text;          // never innerHTML: an answer may contain <b> or worse, and it has to stay text
  return made;
}

async function call(path, body) {
  // no body: read something. A recording goes as it is, everything else as JSON
  let options;
  if (body instanceof Blob) options = { method: "POST", body };
  else if (body) options = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };

  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error(PROBLEMS[language].no_connection);
  }
  const data = await response.json();
  if (!response.ok) throw new Error(PROBLEMS[language][data.error] ?? PROBLEMS[language].broken);
  return data;
}

async function whileWaiting(form, work) {
  // one click, one request; if something goes wrong, the form says so and the text stays where it is
  const button = form.querySelector("button:not([type=button])");
  const problem = form.querySelector(".problem");
  const label = button.textContent;
  const all = form.querySelectorAll("button");
  all.forEach((each) => { each.disabled = true; });
  button.textContent = TEXTS[language].waiting;
  problem.textContent = "";
  try {
    await work();
  } catch (error) {
    problem.textContent = error.message;
  }
  all.forEach((each) => { each.disabled = false; });
  button.textContent = label;
}

function speak(chosen) {
  language = chosen;
  document.documentElement.lang = language;
  document.title = TEXTS[language].title;
  for (const place of document.querySelectorAll("[data-text]")) place.textContent = TEXTS[language][place.dataset.text];

  const selected = $("topic").value || "all";
  $("topic").replaceChildren(...topics.map((topic) => new Option(TOPICS[language][topic] ?? topic, topic)));
  if (topics.length) $("topic").value = selected;
}

// ---------------------------------------------------------------- when the page opens
$("language").addEventListener("change", () => speak($("language").value));
speak("hy");
call("/topics")
  .then((names) => { topics = names; speak(language); })
  .catch((error) => { $("start").querySelector(".problem").textContent = error.message; });
