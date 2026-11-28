/* global AudioWorkletProcessor, registerProcessor */
class StudioLiveAudio extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.samples = new Float32Array(options.processorOptions.windowSize);
    this.offset = 0;
    this.ready = true;
    this.port.onmessage = event => { if (event.data === "ready") this.ready = true; };
  }

  process(inputs) {
    const input = inputs[0]?.[0];
    if (!input || !this.ready) return true;
    for (let i = 0; i < input.length; i++) {
      this.samples[this.offset++] = Number.isFinite(input[i]) ? Math.max(-1, Math.min(1, input[i])) : 0;
      if (this.offset !== this.samples.length) continue;
      const packet = new ArrayBuffer(this.samples.length * 4), output = new DataView(packet);
      for (let j = 0; j < this.samples.length; j++) output.setFloat32(j * 4, this.samples[j], true);
      this.ready = false;
      this.offset = 0;
      this.port.postMessage(packet, [packet]);
      break;
    }
    return true;
  }
}
registerProcessor("studio-live-observation", StudioLiveAudio);
