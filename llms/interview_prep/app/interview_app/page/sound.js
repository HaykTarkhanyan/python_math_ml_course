// Two things a browser can do with sound: play the interviewer's voice, and record the candidate.
import { problem } from "./texts.js";

const LONGEST_ANSWER = 180;      // seconds; the server refuses more

// Plays a sound. `ended` keeps its promise when the voice has finished, or when somebody calls stop().
export function play(url) {
  const audio = new Audio(url);
  let finish;
  const ended = new Promise((resolve, reject) => {
    finish = resolve;
    audio.addEventListener("ended", resolve);
    audio.addEventListener("error", () => reject(problem("no_voice")));
  });
  audio.play().catch(finish);    // the browser refuses to play on its own: the text is on the page, and there is a button
  return { ended, stop() { audio.pause(); finish(); } };
}

// Opens the microphone. showLevel(0 to 1) is called all the time, so people see that they are heard.
export async function record(showLevel) {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
  } catch {
    throw problem("no_microphone");
  }
  const recorder = new MediaRecorder(stream);
  const pieces = [];
  recorder.addEventListener("dataavailable", (event) => pieces.push(event.data));
  recorder.start();
  const stopMeter = watchLevel(stream, showLevel);

  const recording = new Promise((resolve) => {
    recorder.addEventListener("stop", () => {
      stopMeter();
      stream.getTracks().forEach((track) => track.stop());       // the microphone is open only while we listen
      resolve(new Blob(pieces, { type: recorder.mimeType }));
    });
  });
  const finish = () => { if (recorder.state !== "inactive") recorder.stop(); };
  setTimeout(finish, LONGEST_ANSWER * 1000);
  return { recording, finish };
}

function watchLevel(stream, showLevel) {
  const context = new AudioContext();
  const analyser = context.createAnalyser();
  context.createMediaStreamSource(stream).connect(analyser);
  const samples = new Float32Array(analyser.fftSize);

  const timer = setInterval(() => {
    analyser.getFloatTimeDomainData(samples);
    const loudness = Math.sqrt(samples.reduce((sum, x) => sum + x * x, 0) / samples.length);
    showLevel(Math.min(1, loudness * 5));
  }, 60);
  return () => { clearInterval(timer); context.close(); showLevel(0); };
}
