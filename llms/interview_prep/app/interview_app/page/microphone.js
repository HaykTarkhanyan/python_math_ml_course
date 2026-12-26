// Runs next to the sound card, apart from the page: turns the microphone into pieces of 0.1 s, 24,000 whole numbers a second.
const RATE = 24000;
const PIECE = RATE / 10;

class Microphone extends AudioWorkletProcessor {
  constructor() {
    super();
    this.piece = new Int16Array(PIECE);
    this.filled = 0;
    this.position = 0;        // where the next number lies, counted in the numbers of the sound card (often 48,000 a second)
  }

  process([input]) {
    const samples = input[0];
    if (!samples) return true;
    const step = sampleRate / RATE;
    for (; this.position < samples.length; this.position += step) {
      // the average of what lies between this number and the next one
      const from = Math.floor(this.position), to = Math.max(from + 1, Math.min(samples.length, Math.floor(this.position + step)));
      let sum = 0;
      for (let i = from; i < to; i++) sum += samples[i];
      this.piece[this.filled++] = Math.max(-1, Math.min(1, sum / (to - from))) * 32767;
      if (this.filled === PIECE) {
        this.port.postMessage(this.piece.slice());
        this.filled = 0;
      }
    }
    this.position -= samples.length;
    return true;
  }
}
registerProcessor("microphone", Microphone);
