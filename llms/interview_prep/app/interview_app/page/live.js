// The live interview: your voice goes to the server all the time, the interviewer's voice comes back, and nobody presses anything.

import { problem } from "./texts.js";

// on: { state(name), level(0 to 1), saying(text), line(who, text), finished(), problem(an Error with the reason) }
export async function joinCall(interviewId, on) {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
  } catch {
    throw problem("no_microphone");
  }
  const context = new AudioContext();
  await context.resume();
  await context.audioWorklet.addModule("/page/microphone.js");
  const microphone = new AudioWorkletNode(context, "microphone");
  const speaker = loudspeaker(context, on.state);

  const address = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/interviews/${interviewId}/live`;
  const connection = new WebSocket(address);
  connection.binaryType = "arraybuffer";
  let over = false;

  function leave() {
    if (context.state === "closed") return;                       // the call was over already, and now the page goes too
    over = true;
    connection.close();
    speaker.silence();
    stream.getTracks().forEach((track) => track.stop());
    context.close();
  }

  // from us to the interviewer
  connection.addEventListener("open", () => {
    context.createMediaStreamSource(stream).connect(microphone).connect(context.destination);   // it adds only silence
    microphone.port.onmessage = ({ data }) => {
      if (connection.readyState === WebSocket.OPEN) connection.send(data);
      on.level(loudness(data));
    };
  });

  // from the interviewer to us
  connection.addEventListener("message", async ({ data }) => {
    if (data instanceof ArrayBuffer) return speaker.play(data);
    const event = JSON.parse(data);
    if (event.type === "saying") on.saying(event.text);
    if (event.type === "line") on.line(event.who, event.text);
    if (event.type === "interrupted") speaker.silence();
    if (event.type === "finished") {
      over = true;
      await speaker.finished();                                    // let the goodbye be heard
      leave();
      on.finished();
    }
    if (event.type === "problem") {
      leave();
      on.problem(problem(event.code));
    }
  });
  connection.addEventListener("close", () => {
    if (over) return;
    leave();
    on.problem(problem("connection_lost"));
  });

  return { leave, wrapUp() { connection.send("wrap_up"); } };
}

// Plays pieces of sound one after the other, as they arrive.
function loudspeaker(context, tellState) {
  let playing = [];
  let end = 0;                   // when the last piece will have been played
  let state;

  function showState(now) {
    if (now !== state) tellState(now);
    state = now;
  }
  showState("waiting");

  return {
    play(data) {
      const numbers = new Int16Array(data);
      const piece = context.createBuffer(1, numbers.length, 24000);
      piece.copyToChannel(Float32Array.from(numbers, (x) => x / 32768), 0);
      const source = new AudioBufferSourceNode(context, { buffer: piece });
      source.connect(context.destination);
      end = Math.max(end, context.currentTime + 0.05);
      source.start(end);
      end += piece.duration;

      playing.push(source);
      showState("speaking");
      source.addEventListener("ended", () => {
        playing = playing.filter((other) => other !== source);
        if (!playing.length) showState("listening");
      });
    },
    silence() {
      playing.forEach((source) => source.stop());
      playing = [];
      end = 0;
      showState("listening");
    },
    finished() {
      return new Promise((resolve) => setTimeout(resolve, Math.max(0, end - context.currentTime) * 1000 + 300));
    },
  };
}

function loudness(numbers) {
  let sum = 0;
  for (const x of numbers) sum += (x / 32768) ** 2;
  return Math.min(1, Math.sqrt(sum / numbers.length) * 5);
}
