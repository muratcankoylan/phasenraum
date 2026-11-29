/**
 * PHASENRAUM Locked 14-Primitive Techno Mathematical DSP Prelude.
 * Shared identically between offline Node sandbox (audio_worker.mjs)
 * and live browser AudioWorkletProcessor (player/index.html).
 */

export function createDspHost(sampleRate = 44100) {
  const TWO_PI = Math.PI * 2;
  const SCALES = [
    [0, 2, 3, 5, 7, 8, 10], // 0: natural minor
    [0, 1, 3, 5, 7, 8, 10], // 1: phrygian (dark techno)
    [0, 2, 3, 5, 7, 9, 10], // 2: dorian (dub techno)
    [0, 3, 5, 7, 10],       // 3: minor pentatonic
    [0, 2, 3, 7, 8],        // 4: hirajoshi (hypnotic modal)
    [0, 4, 7, 10, 12, 14, 19], // 5: harmonic overtone series
  ];

  function clamp(x, lo, hi) {
    return x < lo ? lo : x > hi ? hi : x;
  }

  function safe(x) {
    return Number.isFinite(x) ? x : 0.0;
  }

  // 1. osc(phase, type): phase in cycles (0..1 wraps), type 0=sin,1=tri,2=saw,3=pulse
  function osc(phase, type = 0) {
    const p = ((phase % 1) + 1) % 1;
    if (type === 0) return Math.sin(TWO_PI * p);
    if (type === 1) return 1 - 4 * Math.abs(p - 0.5);
    if (type === 2) return 2 * p - 1;
    return p < 0.5 ? 0.85 : -0.85;
  }

  // 2. fm(cPhase, mPhase, index)
  function fm(cPhase, mPhase, index = 1.5) {
    return Math.sin(TWO_PI * cPhase + index * Math.sin(TWO_PI * mPhase));
  }

  // 3. kick(beatPhase, fStart, fEnd, decay, drive): Berlin pitch-swept sub kick
  function kick(beatPhase, fStart = 155, fEnd = 46, decay = 0.22, drive = 1.6) {
    const bp = clamp(beatPhase, 0, 1);
    const tLocal = bp * 0.48;
    const amp = Math.exp(-tLocal / Math.max(0.03, decay));
    const pitchDrop = Math.exp(-tLocal / 0.028);
    // Integrated instantaneous phase for smooth chirp without clicks
    const phase =
      fEnd * tLocal + (fStart - fEnd) * 0.028 * (1 - pitchDrop);
    const body = Math.sin(TWO_PI * phase);
    const click = Math.exp(-tLocal / 0.0035) * Math.sin(TWO_PI * 1400 * tLocal) * 0.35;
    return Math.tanh((body + click) * amp * drive);
  }

  // State creators (helpers)
  function makeFilter() {
    return { ic1eq: 0, ic2eq: 0, z1: 0, z2: 0 };
  }

  function makeDelay(maxSec = 1.0, sr = sampleRate) {
    const size = Math.max(64, Math.min(sr * 2, Math.floor(maxSec * sr)));
    return {
      buf: new Float32Array(size),
      idx: 0,
      size,
      lp: 0,
      lp2: 0,
    };
  }

  function makeKarplus(len = 256) {
    const n = Math.max(16, Math.min(4096, Math.floor(len)));
    return new Float32Array(n);
  }

  function hatNoise(seed) {
    const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
    return (x - Math.floor(x)) * 2 - 1;
  }

  // 4. rumble(x, state, cutoffHz, fb): low-passed diffused reverb-delay techno rumble
  function rumble(x, state, cutoffHz = 130, fb = 0.62) {
    const d1 = Math.floor(sampleRate * 0.093) % state.size;
    const d2 = Math.floor(sampleRate * 0.147) % state.size;
    const r1 = state.buf[(state.idx - d1 + state.size) % state.size];
    const r2 = state.buf[(state.idx - d2 + state.size) % state.size];
    const wet = 0.55 * r1 + 0.45 * r2;
    const g = clamp(1 - Math.exp((-TWO_PI * clamp(cutoffHz, 40, 400)) / sampleRate), 0.001, 0.35);
    state.lp += g * (wet - state.lp);
    state.lp2 += g * (state.lp - state.lp2);
    const writeVal = Math.tanh(safe(x) * 0.9 + state.lp2 * clamp(fb, 0, 0.85));
    state.buf[state.idx] = writeVal;
    state.idx = (state.idx + 1) % state.size;
    return safe(state.lp2);
  }

  // 5. acidFilter(x, state, cutoffHz, res, drive): resonant 2-pole SVF with diode saturation
  function acidFilter(x, state, cutoffHz = 800, res = 0.7, drive = 1.4) {
    const fc = clamp(cutoffHz, 40, sampleRate * 0.42);
    const g = Math.tan((Math.PI * fc) / sampleRate);
    const k = clamp(2.0 * (1.0 - clamp(res, 0.0, 0.94)), 0.12, 2.0);
    const a1 = 1.0 / (1.0 + g * (g + k));
    const a2 = g * a1;
    const a3 = g * a2;
    const v0 = Math.tanh(safe(x) * clamp(drive, 0.5, 5.0));
    const v3 = v0 - state.ic2eq;
    const v1 = a1 * state.ic1eq + a2 * v3;
    const v2 = state.ic2eq + a2 * state.ic1eq + a3 * v3;
    state.ic1eq = 2.0 * v1 - state.ic1eq;
    state.ic2eq = 2.0 * v2 - state.ic2eq;
    return safe(Math.tanh(v2 * 1.15));
  }

  // 6. karplus(buf, idx, excite, damp): physical waveguide resonator
  function karplus(buf, idx, excite = 0, damp = 0.985) {
    const len = buf.length;
    const i = ((idx % len) + len) % len;
    const prev = buf[(i - 1 + len) % len];
    const curr = buf[i];
    const next = clamp(damp, 0.5, 0.998) * 0.5 * (curr + prev) + safe(excite);
    buf[i] = Math.tanh(next);
    return buf[i];
  }

  // 7. euclid(step, pulses, steps): Bjorklund rhythm gate
  function euclid(step, pulses, steps) {
    const n = Math.max(1, Math.floor(steps));
    const k = clamp(Math.floor(pulses), 0, n);
    if (k === 0) return 0;
    const s = ((Math.floor(step) % n) + n) % n;
    return (s * k) % n < k ? 1 : 0;
  }

  // 8. scaleFreq(rootMidi, scaleId, degree): quantized frequency in Hz
  function scaleFreq(rootMidi = 36, scaleId = 0, degree = 0) {
    const scale = SCALES[Math.abs(Math.floor(scaleId)) % SCALES.length];
    const len = scale.length;
    const d = Math.floor(degree);
    const oct = Math.floor(d / len);
    const idx = ((d % len) + len) % len;
    const midi = rootMidi + oct * 12 + scale[idx];
    return 440 * Math.pow(2, (midi - 69) / 12);
  }

  // 9. adsr(dt, a, d, s, r)
  function adsr(dt, a = 0.005, d = 0.12, s = 0.2, r = 0.08) {
    if (dt < 0) return 0;
    const aa = Math.max(0.0005, a);
    const dd = Math.max(0.001, d);
    const rr = Math.max(0.001, r);
    if (dt < aa) return dt / aa;
    if (dt < aa + dd) return 1.0 - (1.0 - clamp(s, 0, 1)) * ((dt - aa) / dd);
    const tRel = dt - (aa + dd);
    return clamp(s, 0, 1) * Math.exp(-tRel / rr);
  }

  // 10. sidechain(beatPhase, depth): smooth kick ducking curve
  function sidechain(beatPhase, depth = 0.8) {
    const bp = clamp(beatPhase, 0, 1);
    const d = clamp(depth, 0, 0.98);
    const recover = 1.0 - Math.exp(-bp * 6.5);
    return (1.0 - d) + d * recover;
  }

  // 11. biquad(x, state, cutoffHz, q, mode): 0=LP, 1=HP, 2=BP (stable TPT SVF)
  function biquad(x, state, cutoffHz = 1000, q = 0.707, mode = 0) {
    const fc = clamp(cutoffHz, 25, sampleRate * 0.44);
    const g = Math.tan((Math.PI * fc) / sampleRate);
    const k = 1.0 / clamp(q, 0.25, 12.0);
    const a1 = 1.0 / (1.0 + g * (g + k));
    const a2 = g * a1;
    const a3 = g * a2;
    const v0 = safe(x);
    const v3 = v0 - state.ic2eq;
    const v1 = a1 * state.ic1eq + a2 * v3;
    const v2 = state.ic2eq + a2 * state.ic1eq + a3 * v3;
    state.ic1eq = 2.0 * v1 - state.ic1eq;
    state.ic2eq = 2.0 * v2 - state.ic2eq;
    if (mode === 1) return safe(v0 - k * v1 - v2); // HP
    if (mode === 2) return safe(v1);               // BP
    return safe(v2);                               // LP
  }

  // 12. dubDelay(x, state, delaySec, fb, cutoffHz): filtered dub-techno tape echo
  function dubDelay(x, state, delaySec = 0.34, fb = 0.55, cutoffHz = 2200) {
    const dSamp = clamp(Math.floor(delaySec * sampleRate), 1, state.size - 1);
    const out = state.buf[(state.idx - dSamp + state.size) % state.size];
    const g = clamp(1 - Math.exp((-TWO_PI * clamp(cutoffHz, 120, 12000)) / sampleRate), 0.005, 0.85);
    state.lp += g * (out - state.lp);
    state.buf[state.idx] = Math.tanh(safe(x) + state.lp * clamp(fb, 0, 0.88));
    state.idx = (state.idx + 1) % state.size;
    return safe(state.lp);
  }

  // 13. wavefold(x, drive): West-Coast Buchla-style harmonic wavefolder
  function wavefold(x, drive = 2.0) {
    return Math.sin(safe(x) * clamp(drive, 0.5, 8.0) * 1.5707963);
  }

  // 14. softClip(x): gentle warm mastering limiter
  function softClip(x) {
    return Math.tanh(safe(x)) * 0.92;
  }

  return Object.freeze({
    osc,
    fm,
    kick,
    rumble,
    acidFilter,
    karplus,
    euclid,
    scaleFreq,
    adsr,
    sidechain,
    biquad,
    dubDelay,
    wavefold,
    softClip,
    makeFilter,
    makeDelay,
    makeKarplus,
    hatNoise,
  });
}
