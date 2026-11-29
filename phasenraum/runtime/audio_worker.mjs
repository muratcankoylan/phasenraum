#!/usr/bin/env node
/**
 * PHASENRAUM Offline Audio DSP & Telemetry Worker.
 * Mode 1 (synth): executes model `audio_dsp` inside a strict VM-realm-only node:vm
 *   sandbox (zero host object references, frozen VM intrinsics, hard V8 timeout on
 *   both init() and the sample loop, Float32 finite clamping) and extracts 30fps
 *   synchronized audio uniforms + uAudioMath[4].
 * Mode 2 (analyze_wav): loads an existing 16-bit PCM WAV file and extracts the exact
 *   same 30fps uniform stream.
 */

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DSP_PRELUDE_SRC = fs
  .readFileSync(path.join(__dirname, "dsp_prelude.js"), "utf8")
  .replace(/^\s*export\s+function\s+createDspHost\b/m, "function createDspHost");

const SAMPLE_RATE = 44100;
const FPS = 30;
const FFT_SIZE = 1024;

function finiteOrZero(v) {
  return typeof v === "number" && Number.isFinite(v) ? v : 0;
}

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
    const l = Math.max(-1, Math.min(1, finiteOrZero(left[i])));
    const r = Math.max(-1, Math.min(1, finiteOrZero(right[i])));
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
      const mono = 0.5 * (finiteOrZero(left[idx]) + finiteOrZero(right[idx]));
      win[i] = mono;
      rmsAcc += mono * mono;
    }
    const energy = finiteOrZero(Math.min(1.0, Math.sqrt(rmsAcc / FFT_SIZE) * 2.4));

    const mag = fftMagnitude(win);
    let sub = 0, lowMid = 0, highMid = 0, high = 0;
    let subN = 0, lmN = 0, hmN = 0, hiN = 0;
    let centNum = 0, centDen = 1e-8;
    let flux = 0;

    for (let b = 1; b < mag.length; b++) {
      const hz = b * binHz;
      const m = finiteOrZero(mag[b]);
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

    const subNorm = finiteOrZero(Math.min(1.0, (sub / Math.max(1, subN)) * 4.2));
    const lmNorm = finiteOrZero(Math.min(1.0, (lowMid / Math.max(1, lmN)) * 6.5));
    const hmNorm = finiteOrZero(Math.min(1.0, (highMid / Math.max(1, hmN)) * 12.0));
    const hiNorm = finiteOrZero(Math.min(1.0, (high / Math.max(1, hiN)) * 22.0));
    const centroidNorm = finiteOrZero(Math.min(1.0, (centNum / centDen) / 6000.0));
    const onset = finiteOrZero(Math.min(1.0, flux * 2.2));

    const kickEnv = finiteOrZero(Math.max(subNorm, prevKickEnv * 0.72));
    prevKickEnv = kickEnv;

    const t = f / FPS;
    const beats = (t * bpm) / 60.0;
    const beatPhase = beats % 1.0;
    const barPhase = (beats / 4.0) % 1.0;

    const spectrum64 = new Array(64);
    const waveform64 = new Array(64);
    for (let k = 0; k < 64; k++) {
      const fLo = 24 * Math.pow(500, k / 64);
      const bIdx = Math.min(mag.length - 1, Math.max(1, Math.round(fLo / binHz)));
      spectrum64[k] = finiteOrZero(Math.min(1.0, mag[bIdx] * 8.0));
      waveform64[k] = finiteOrZero(0.5 + 0.5 * Math.max(-1, Math.min(1, win[k * 16])));
    }

    const mathVec = mathStreams
      ? [
          finiteOrZero(mathStreams[0][center]),
          finiteOrZero(mathStreams[1][center]),
          finiteOrZero(mathStreams[2][center]),
          finiteOrZero(mathStreams[3][center]),
        ]
      : [subNorm, lmNorm, hmNorm, hiNorm];

    frames.push({
      t,
      bpm_norm: finiteOrZero((bpm - 118) / 38.0),
      beat_phase: finiteOrZero(beatPhase),
      bar_phase: finiteOrZero(barPhase),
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
  const durationSec = Math.max(1.0, Math.min(15.0, Number(req.duration_sec ?? 6.0)));
  const bpm = Number(req.bpm ?? 134.0);
  const totalSamples = Math.floor(sr * durationSec);
  const paramsJson = JSON.stringify(req.params ?? {});

  // Pure VM-realm context: ZERO host objects injected (no host Math/Array/H/TypedArray)
  // codeGeneration.strings=false blocks Function(...) inside the VM realm as well.
  const context = vm.createContext(Object.create(null), {
    codeGeneration: { strings: false, wasm: false },
  });

  // Evaluate dsp_prelude.js + model audio_dsp inside a SINGLE V8-optimizable IIFE
  // within a pure VM-realm context (zero host objects, codeGeneration.strings=false,
  // clean subprocess env, hard V8 timeout covering init() + full sample loop).
  const singlePassSrc = `
    "use strict";
    (function() {
      ${DSP_PRELUDE_SRC}
      const __sr = ${sr};
      const __N = ${totalSamples};
      const __P = JSON.parse(${JSON.stringify(paramsJson)});
      const H = createDspHost(__sr);
      ${req.audio_dsp}
      if (typeof init !== "function" || typeof sample !== "function") {
        throw new Error("audio_dsp must define both init(sr, P) and sample(t, n, sr, P, S, H)");
      }
      const S = init(__sr, __P, H);
      const L = new Float32Array(__N);
      const R = new Float32Array(__N);
      const m0 = new Float32Array(__N);
      const m1 = new Float32Array(__N);
      const m2 = new Float32Array(__N);
      const m3 = new Float32Array(__N);
      let nanCount = 0;
      const invSr = 1.0 / __sr;
      for (let n = 0; n < __N; n++) {
        const out = sample(n * invSr, n, __sr, __P, S, H);
        if (!out || out.length < 2) {
          nanCount++;
          continue;
        }
        const l = out[0];
        const r = out[1];
        if (!Number.isFinite(l) || !Number.isFinite(r) || Math.abs(l) > 3.4e38 || Math.abs(r) > 3.4e38) {
          nanCount++;
          L[n] = 0;
          R[n] = 0;
        } else {
          L[n] = l < -1 ? -1 : (l > 1 ? 1 : l);
          R[n] = r < -1 ? -1 : (r > 1 ? 1 : r);
        }
        const v0 = out[2], v1 = out[3], v2 = out[4], v3 = out[5];
        m0[n] = (Number.isFinite(v0) && Math.abs(v0) <= 3.4e38) ? (v0 < -1 ? -1 : (v0 > 1 ? 1 : v0)) : 0;
        m1[n] = (Number.isFinite(v1) && Math.abs(v1) <= 3.4e38) ? (v1 < -1 ? -1 : (v1 > 1 ? 1 : v1)) : 0;
        m2[n] = (Number.isFinite(v2) && Math.abs(v2) <= 3.4e38) ? (v2 < -1 ? -1 : (v2 > 1 ? 1 : v2)) : 0;
        m3[n] = (Number.isFinite(v3) && Math.abs(v3) <= 3.4e38) ? (v3 < -1 ? -1 : (v3 > 1 ? 1 : v3)) : 0;
      }
      return {
        nanCount,
        leftBuf: L.buffer,
        rightBuf: R.buffer,
        m0Buf: m0.buffer,
        m1Buf: m1.buffer,
        m2Buf: m2.buffer,
        m3Buf: m3.buffer,
      };
    })();
  `;

  const vmOut = vm.runInContext(singlePassSrc, context, { timeout: 8000 });
  const nanCount = Number(vmOut.nanCount);
  if (nanCount > 0) {
    throw new Error(`Audio DSP produced ${nanCount} NaN/Inf samples`);
  }

  // Copy raw ArrayBuffers into fresh host-realm Float32Arrays
  const left = new Float32Array(new Float32Array(vmOut.leftBuf));
  const right = new Float32Array(new Float32Array(vmOut.rightBuf));
  const m0 = new Float32Array(new Float32Array(vmOut.m0Buf));
  const m1 = new Float32Array(new Float32Array(vmOut.m1Buf));
  const m2 = new Float32Array(new Float32Array(vmOut.m2Buf));
  const m3 = new Float32Array(new Float32Array(vmOut.m3Buf));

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
