/* AudioWorklet: resample microphone input to 16 kHz mono Float32 frames of
 * 320 samples (20 ms) matching finops_app.voice.audio.BLOCK. No network and no
 * audio storage. Frames are transferred to the page for EnergyVAD.
 */
class FinOpsVadCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.frameSize = 320;
    this.out = new Float32Array(this.frameSize);
    this.fill = 0;
    this.buf = new Float32Array(0);
    this.pos = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;
    const merged = new Float32Array(this.buf.length + channel.length);
    merged.set(this.buf, 0);
    merged.set(channel, this.buf.length);
    let pos = this.pos;
    const frame = this.out;
    let fill = this.fill;
    while (Math.floor(pos) + 1 < merged.length) {
      const index = Math.floor(pos);
      const fraction = pos - index;
      const value = merged[index] + (merged[index + 1] - merged[index]) * fraction;
      frame[fill++] = value;
      if (fill === this.frameSize) {
        this.port.postMessage(frame.slice());
        fill = 0;
      }
      pos += this.ratio;
    }
    const drop = Math.min(Math.floor(pos), merged.length);
    if (drop > 0) {
      this.buf = merged.slice(drop);
      pos -= drop;
    } else {
      this.buf = merged;
    }
    this.pos = pos;
    this.fill = fill;
    return true;
  }
}

registerProcessor("finops-vad-capture", FinOpsVadCapture);
