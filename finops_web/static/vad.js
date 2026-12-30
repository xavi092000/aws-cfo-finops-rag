/* Streaming energy VAD mirroring finops_app.voice.vad.EnergyVAD.
 * Pure module: used by the browser page (window.FinOpsVAD) and Node tests.
 * Frames are mono Float32Array windows at 16 kHz, 20 ms (320 samples).
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root) root.FinOpsVAD = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const DEFAULTS = Object.freeze({
    threshold: 350,
    start_frames: 6,
    end_frames: 30,
    pre_frames: 12,
    min_voiced: 10,
    max_frames: 1000,
    sample_rate: 16000,
    frame_samples: 320,
  });

  function rms16(samples) {
    if (!samples || !samples.length) return 0;
    let sum = 0;
    for (let i = 0; i < samples.length; i += 1) sum += samples[i] * samples[i];
    // Same scale as int16 PCM energy in EnergyVAD (threshold=350).
    return Math.sqrt(sum / samples.length) * 32768;
  }

  class EnergyVAD {
    constructor(options) {
      const cfg = Object.assign({}, DEFAULTS, options || {});
      if (!(cfg.threshold > 0 && cfg.threshold < 32768 &&
            cfg.start_frames >= 1 && cfg.start_frames <= cfg.pre_frames &&
            cfg.end_frames >= 1 && cfg.start_frames <= cfg.min_voiced &&
            cfg.min_voiced <= cfg.max_frames &&
            cfg.pre_frames < cfg.max_frames && cfg.max_frames <= 1000)) {
        throw new Error("invalid VAD config");
      }
      this.threshold = cfg.threshold;
      this.start_frames = cfg.start_frames;
      this.end_frames = cfg.end_frames;
      this.pre_frames = cfg.pre_frames;
      this.min_voiced = cfg.min_voiced;
      this.max_frames = cfg.max_frames;
      this.reset();
    }

    reset() {
      this.pre = [];
      this.frames = [];
      this.active = false;
      this.hot = 0;
      this.quiet = 0;
      this.voiced = 0;
      this.cooldown = false;
    }

    feed(frame) {
      const loud = rms16(frame) >= this.threshold;
      if (this.cooldown) {
        this.quiet = loud ? 0 : this.quiet + 1;
        if (this.quiet >= this.end_frames) this.reset();
        return [null, null];
      }
      if (!this.active) {
        this.pre.push(frame);
        if (this.pre.length > this.pre_frames) this.pre.shift();
        this.hot = loud ? this.hot + 1 : 0;
        if (this.hot < this.start_frames) return [null, null];
        this.active = true;
        this.frames = this.pre.slice();
        this.voiced = 0;
        for (let i = 0; i < this.frames.length; i += 1) {
          if (rms16(this.frames[i]) >= this.threshold) this.voiced += 1;
        }
        this.quiet = 0;
        return ["start", null];
      }
      this.frames.push(frame);
      if (loud) this.voiced += 1;
      this.quiet = loud ? 0 : this.quiet + 1;
      const forced = this.frames.length >= this.max_frames;
      if (this.quiet < this.end_frames && !forced) return [null, null];
      const valid = this.voiced >= this.min_voiced;
      let data = null;
      if (valid) {
        let total = 0;
        for (let i = 0; i < this.frames.length; i += 1) total += this.frames[i].length;
        data = new Float32Array(total);
        let offset = 0;
        for (let i = 0; i < this.frames.length; i += 1) {
          data.set(this.frames[i], offset);
          offset += this.frames[i].length;
        }
      }
      this.reset();
      this.cooldown = forced;
      return [valid ? "end" : "discard", data];
    }
  }

  function encodeWav16(samples, rate) {
    const inputRate = rate || 16000;
    const count = Math.min(Math.floor(samples.length * 16000 / inputRate), 16000 * 20);
    const buffer = new ArrayBuffer(44 + count * 2);
    const view = new DataView(buffer);
    const text = (offset, value) => {
      for (let i = 0; i < value.length; i += 1) view.setUint8(offset + i, value.charCodeAt(i));
    };
    text(0, "RIFF");
    view.setUint32(4, 36 + count * 2, true);
    text(8, "WAVE");
    text(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, 16000, true);
    view.setUint32(28, 32000, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    text(36, "data");
    view.setUint32(40, count * 2, true);
    for (let i = 0; i < count; i += 1) {
      const start = Math.floor(i * inputRate / 16000);
      const end = Math.max(start + 1, Math.floor((i + 1) * inputRate / 16000));
      let sum = 0;
      for (let j = start; j < end; j += 1) sum += samples[j] || 0;
      const x = Math.max(-1, Math.min(1, sum / (end - start)));
      view.setInt16(44 + i * 2, x < 0 ? x * 32768 : x * 32767, true);
    }
    return buffer;
  }

  return { DEFAULTS, EnergyVAD, rms16, encodeWav16 };
});
