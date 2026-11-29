#!/usr/bin/env node
/**
 * PHASENRAUM Offline Audio DSP & Telemetry Worker.
 * Mode 1 (synth): executes model `audio_dsp` inside an isolated node:vm sandbox
 *   with zero access to process/fs/network, synthesizes stereo 44.1kHz PCM WAV,
 *   and extracts 30fps synchronized audio uniforms + uAudioMath[4].
 * Mode 2 (analyze_wav): loads an existing WAV file (e.g. SoundCloud ingest or
 *   counterfactual swap track) and extracts the exact same 30fps uniform stream.
 */

import fs from "node:fs";
import vm from "node:vm";
import { createDspHost } from "./dsp_prelude.js";

const SAMPLE_RATE = 44100;
const FPS = 30;
const FFT_SIZE = 1024;

function writeWav16Stereo(filePath, left, right, sampleRate = SAMPLE_RATE) {
  const numSamples = left.length;
  const numChannels = 2;
  const bytesPerSample = 2;
  const dataSize = numSamples * numChannels * bytesPerSample;
  const buf = Buffer.alloc(44 + dataSize);

  buf.write("RIFF", 0);
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write("WAVE", 8);
  buf.write("fmt ", 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20); // PCM
  buf.writeUInt16LE(numChannels, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * numChannels * bytesPerSample, 28);
  buf.writeUInt16LE(numChannels * bytesPerSample, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36);
  buf.writeUInt32LE(dataSize, 40);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const l = Math.max(-1, Math.min(1, Number.isFinite(left[i]) ? left[i] : 0));
    const r = Math.max(-1, Math.min(1, Number.isFinite(right[i]) ? right[i] : 0));
    buf.writeInt16LE(Math.round(l * 32767), offset);
    buf.writeInt16LE(Math.round(r * 32767), offset + 2);
    offset += 4;
  }
  fs.writeFileSync(filePath, buf);
}

function readWavToMonoStereo(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.toString("ascii", 0, 4) !== "RIFF") {
    throw new Error("Invalid WAV header");
  }
  let pos = 12;
  let channels = 1;
  let sr = SAMPLE_RATE;
  let bitsPerSample = 16;
  let dataStart = -1;
  let dataSize = 0;

  while (pos + 8 <= buf.length) {
    const id = buf.toString("ascii", pos, pos + 4);
    const size = buf.readUInt32LE(pos + 4);
    if (id === "fmt ") {
      channels = buf.readUInt16LE(pos + 10);
      sr = buf.readUInt32LE(pos + 12);
      bitsPerSample = buf.readUInt16LE(pos + 22);
    } else if (id === "data") {
      dataStart = pos + 8;
      dataSize = size;
      break;
    }
    pos += 8 + size + (size % 2);
  }
  if (dataStart < 0 || bitsPerSample !== 16) {
    throw new Error(`Unsupported WAV format (bits=${bitsPerSample})`);
  }
  const bytesPerFrame = channels * 2;
  const nFrames = Math.floor(dataSize / bytesPerFrame);
  const left = new Float32Array(nFrames);
  const right = new Float32Array(nFrames);
  for (let i = 0; i < nFrames; i++) {
    const base = dataStart + i * bytesPerFrame;
    const l = buf.readInt16LE(base) / 32768;
    const r = channels > 1 ? buf.readInt16LE(base + 2) / 32768 : l;
    left[i] = l;
    right[i] = r;
  }
  return { left, right, sampleRate: sr };
}

// Fast radix-2 FFT (real input -> magnitude spectrum)
function fftMagnitude(realIn) {
  const N = realIn.length;
  const re = new Float32Array(N);
  const im = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (N - 1)));
    re[i] = realIn[i] * w;
  }

  let j = 0;
  for (let i = 0; i < N; i++) {
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
    }
    let m = N >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  for (let len = 2; len <= N; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < N; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let k = 0; k < len >> 1; k++) {
        const uRe = re[i + k];
        const uIm = im[i + k];
        const vRe = re[i + k + (len >> 1)] * wRe - im[i + k + (len >> 1)] * wIm;
        const vIm = re[i + k + (len >> 1)] * wIm + im[i + k + (len >> 1)] * wRe;
        re[i + k] = uRe + vRe;
        im[i + k] = uIm + vIm;
        re[i + k + (len >> 1)] = uRe - vRe;
        im[i + k + (len >> 1)] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }

  const half = N >> 1;
  const mag = new Float32Array(half);
  const scale = 2.0 / N;
  for (let i = 0; i < half; i++) {
    mag[i] = Math.hypot(re[i], im[i]) * scale;
  }
  return mag;
}

function extractFrameTelemetry(left, right, mathStreams, sr, bpm, durationSec) {
  const numFrames = Math.max(1, Math.round(durationSec * FPS));
  const totalSamples = left.length;
  const hop = Math.floor(sr / FPS);
  const binHz = sr / FFT_SIZE;

  const frames = [];
  let prevMag = new Float32Array(FFT_SIZE >> 1);
  let prevKickEnv = 0;
  const win = new Float32Array(FFT_SIZE);

  for (let f = 0; f < numFrames; f++) {
    const center = Math.min(totalSamples - 1, f * hop + Math.floor(hop / 2));
    const start = Math.max(0, center - (FFT_SIZE >> 1));

    let rmsAcc = 0;
    for (let i = 0; i < FFT_SIZE; i++) {
      const idx = Math.min(totalSamples - 1, start + i);
      const mono = 0.5 * (left[idx] + right[idx]);
      win[i] = mono;
      rmsAcc += mono * mono;
    }
    const energy = Math.min(1.0, Math.sqrt(rmsAcc / FFT_SIZE) * 2.4);

    const mag = fftMagnitude(win);
    let sub = 0, lowMid = 0, highMid = 0, high = 0;
    let subN = 0, lmN = 0, hmN = 0, hiN = 0;
    let centNum = 0, centDen = 1e-8;
    let flux = 0;

    for (let b = 1; b < mag.length; b++) {
      const hz = b * binHz;
      const m = mag[b];
      const diff = m - prevMag[b];
      if (diff > 0) flux += diff;
      centNum += hz * m;
      centDen += m;

      if (hz >= 20 && hz < 110) { sub += m; subN++; }
      else if (hz >= 110 && hz < 420) { lowMid += m; lmN++; }
      else if (hz >= 420 && hz < 2600) { highMid += m; hmN++; }
      else if (hz >= 2600 && hz < 12000) { high += m; hiN++; }
    }
    prevMag = mag;

    const subNorm = Math.min(1.0, (sub / Math.max(1, subN)) * 4.2);
    const lmNorm = Math.min(1.0, (lowMid / Math.max(1, lmN)) * 6.5);
    const hmNorm = Math.min(1.0, (highMid / Math.max(1, hmN)) * 12.0);
    const hiNorm = Math.min(1.0, (high / Math.max(1, hiN)) * 22.0);
    const centroidNorm = Math.min(1.0, (centNum / centDen) / 6000.0);
    const onset = Math.min(1.0, flux * 2.2);

    // Smooth kick envelope driven by sub-band transient
    const kickEnv = Math.max(subNorm, prevKickEnv * 0.72);
    prevKickEnv = kickEnv;

    const t = f / FPS;
    const beats = (t * bpm) / 60.0;
    const beatPhase = beats % 1.0;
    const barPhase = (beats / 4.0) % 1.0;

    // 64-bin log-spaced spectrum + 64-sample waveform snapshot
    const spectrum64 = new Array(64);
    const waveform64 = new Array(64);
    for (let k = 0; k < 64; k++) {
      const fLo = 24 * Math.pow(500, k / 64);
      const bIdx = Math.min(mag.length - 1, Math.max(1, Math.round(fLo / binHz)));
      spectrum64[k] = Math.min(1.0, mag[bIdx] * 8.0);
      waveform64[k] = 0.5 + 0.5 * Math.max(-1, Math.min(1, win[k * 16]));
    }

    const mathVec = mathStreams
      ? [
          mathStreams[0][center],
          mathStreams[1][center],
          mathStreams[2][center],
          mathStreams[3][center],
        ]
      : [subNorm, lmNorm, hmNorm, hiNorm];

    frames.push({
      t,
      bpm_norm: (bpm - 118) / 38.0,
      beat_phase: beatPhase,
      bar_phase: barPhase,
      kick_env: kickEnv,
      energy,
      sub: subNorm,
      low_mid: lmNorm,
      high_mid: hmNorm,
      high: hiNorm,
      centroid: centroidNorm,
      onset,
      audio_math: mathVec,
      spectrum64,
      waveform64,
    });
  }
  return frames;
}

function runSynthPayload(req) {
  const sr = SAMPLE_RATE;
  const durationSec = Number(req.duration_sec ?? 6.0);
  const bpm = Number(req.bpm ?? 134.0);
  const params = req.params ?? {};
  const totalSamples = Math.floor(sr * durationSec);
  const host = createDspHost(sr);

  const wrappedCode = `
    "use strict";
    ${req.audio_dsp}
    if (typeof init !== "function" || typeof sample !== "function") {
      throw new Error("audio_dsp must define both init(sr, P) and sample(t, n, sr, P, S, H)");
    }
    ({ init, sample });
  `;

  const sandbox = Object.create(null);
  sandbox.Math = Math;
  sandbox.Float32Array = Float32Array;
  sandbox.Int32Array = Int32Array;
  sandbox.Array = Array;
  sandbox.Number = Number;
  sandbox.H = host;
  const context = vm.createContext(sandbox, {
    codeGeneration: { strings: false, wasm: false },
  });

  const compiled = vm.runInContext(wrappedCode, context, { timeout: 600 });
  const state = compiled.init(sr, Object.freeze({ ...params }), host);

  const left = new Float32Array(totalSamples);
  const right = new Float32Array(totalSamples);
  const m0 = new Float32Array(totalSamples);
  const m1 = new Float32Array(totalSamples);
  const m2 = new Float32Array(totalSamples);
  const m3 = new Float32Array(totalSamples);

  // Execute chunked inside vm timeout guard (264k samples in ~60-120ms)
  const runnerScript = new vm.Script(`
    (function(__sample, __sr, __P, __S, __H, __N, __L, __R, __m0, __m1, __m2, __m3) {
      let nanCount = 0;
      for (let n = 0; n < __N; n++) {
        const out = __sample(n / __sr, n, __sr, __P, __S, __H);
        const l = out[0];
        const r = out[1];
        if (!Number.isFinite(l) || !Number.isFinite(r)) {
          nanCount++;
          __L[n] = 0;
          __R[n] = 0;
        } else {
          __L[n] = l;
          __R[n] = r;
        }
        __m0[n] = Number.isFinite(out[2]) ? Math.max(-1, Math.min(1, out[2])) : 0;
        __m1[n] = Number.isFinite(out[3]) ? Math.max(-1, Math.min(1, out[3])) : 0;
        __m2[n] = Number.isFinite(out[4]) ? Math.max(-1, Math.min(1, out[4])) : 0;
        __m3[n] = Number.isFinite(out[5]) ? Math.max(-1, Math.min(1, out[5])) : 0;
      }
      return nanCount;
    })
  `);

  const runLoop = runnerScript.runInContext(context, { timeout: 2500 });
  const nanCount = runLoop(
    compiled.sample,
    sr,
    Object.freeze({ ...params }),
    state,
    host,
    totalSamples,
    left,
    right,
    m0,
    m1,
    m2,
    m3
  );

  if (nanCount > 0) {
    throw new Error(`Audio DSP produced ${nanCount} NaN/Inf samples`);
  }

  if (req.out_wav_path) {
    writeWav16Stereo(req.out_wav_path, left, right, sr);
  }

  const frames = extractFrameTelemetry(left, right, [m0, m1, m2, m3], sr, bpm, durationSec);
  return { ok: true, sample_rate: sr, duration_sec: durationSec, frames };
}

function runAnalyzeWavPayload(req) {
  const { left, right, sampleRate } = readWavToMonoStereo(req.wav_path);
  const durationSec = Number(req.duration_sec ?? left.length / sampleRate);
  const bpm = Number(req.bpm ?? 134.0);
  const frames = extractFrameTelemetry(left, right, null, sampleRate, bpm, durationSec);
  return { ok: true, sample_rate: sampleRate, duration_sec: durationSec, frames };
}

function main() {
  const raw = fs.readFileSync(0, "utf8");
  const req = JSON.parse(raw);
  try {
    const res =
      req.command === "analyze_wav" ? runAnalyzeWavPayload(req) : runSynthPayload(req);
    process.stdout.write(JSON.stringify(res));
  } catch (err) {
    process.stdout.write(
      JSON.stringify({ ok: false, error: err instanceof Error ? err.message : String(err) })
    );
    process.exitCode = 1;
  }
}

main();
