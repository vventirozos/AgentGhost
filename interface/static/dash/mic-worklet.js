// Runs on the audio thread, so a busy page (the 3D scene) delays the microphone's sound but never loses any of it.
registerProcessor('ghost-mic', class extends AudioWorkletProcessor {
  constructor() { super(); this.b = new Float32Array(Math.round(sampleRate * .032)); this.n = 0; }
  process(inputs) {
    const x = inputs[0]?.[0]; if (!x) return true;
    for (let i = 0; i < x.length; i++) { this.b[this.n++] = x[i]; if (this.n === this.b.length) { this.port.postMessage(this.b, [this.b.buffer]); this.b = new Float32Array(this.n); this.n = 0; } }
    return true;
  }
});
