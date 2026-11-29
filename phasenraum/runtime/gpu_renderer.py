"""Cross-platform headless ModernGL ping-pong renderer + Node audio sandbox orchestrator.

Auto-selects hardware EGL on Linux/Modal NVIDIA GPUs and standalone OpenGL 3.3 Core on macOS.
Executes primary audio pass, counterfactual silence + swapped-audio passes, parameter perturbations,
and generates Turn 1 -> Turn 2 eyes-open diagnostic PNGs (contact sheet + spectrogram/coupling plot).
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib
import moderngl
import numpy as np
from PIL import Image
from scipy.signal import stft

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from phasenraum.schema import SandboxResult, SynaesthesiaArtifact
from phasenraum.scorers.ast_gate import check_ast_gate
from phasenraum.scorers.dsp_metrics import evaluate_techno_dsp, evaluate_visual_sync

RUNTIME_DIR = Path(__file__).resolve().parent
SHADER_PRELUDE_PATH = RUNTIME_DIR / "shader_prelude.glsl"
AUDIO_WORKER_PATH = RUNTIME_DIR / "audio_worker.mjs"

_VERTEX_SHADER = """#version 330 core
in vec2 in_pos;
out vec2 vUv;
void main() {
    vUv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""


def build_fragment_shader(model_shader: str, webgl2: bool = False) -> str:
    prelude = SHADER_PRELUDE_PATH.read_text(encoding="utf-8")
    header = "#version 300 es\nprecision highp float;\n" if webgl2 else "#version 330 core\n"
    body = prelude.replace("// {{MODEL_SHADER}}", model_shader)
    return header + body


def run_audio_worker(payload: dict[str, Any], timeout_sec: float = 8.0) -> dict[str, Any]:
    """Run Node DSP worker with stripped environment (zero API secrets) and timeout/JSON guards."""
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "NODE_OPTIONS": "--max-old-space-size=128",
    }
    try:
        proc = subprocess.run(
            ["node", str(AUDIO_WORKER_PATH)],
            input=json.dumps(payload).encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
            env=clean_env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Audio worker timed out after {timeout_sec:.1f}s"}
    except OSError as exc:
        return {"ok": False, "error": f"Audio worker launch failed: {exc}"}

    stdout = proc.stdout.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0 or not stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip() or stdout or f"exit {proc.returncode}"
        try:
            parsed = json.loads(stdout)
            if isinstance(parsed, dict) and "error" in parsed:
                return {"ok": False, "error": str(parsed["error"])}
        except Exception:  # noqa: BLE001
            pass
        return {"ok": False, "error": f"Audio worker failed: {err}"}
    try:
        parsed = json.loads(stdout)
        return parsed if isinstance(parsed, dict) else {"ok": False, "error": "Invalid audio worker response"}
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"Malformed audio worker JSON: {exc}"}


def _mean_center_rgb(rgb_f: np.ndarray) -> np.ndarray:
    """Subtract frame-wide RGB mean so uniform brightness tints yield zero spatial difference."""
    return rgb_f - np.mean(rgb_f, axis=(0, 1), keepdims=True)


def make_silent_frames(template_frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    silent = []
    zeros64 = [0.0] * 64
    half64 = [0.5] * 64
    for f in template_frames:
        silent.append(
            {
                **f,
                "kick_env": 0.0,
                "energy": 0.0,
                "sub": 0.0,
                "low_mid": 0.0,
                "high_mid": 0.0,
                "high": 0.0,
                "centroid": 0.0,
                "onset": 0.0,
                "audio_math": [0.0, 0.0, 0.0, 0.0],
                "spectrum64": zeros64,
                "waveform64": half64,
            }
        )
    return silent


def make_breakdown_swapped_frames(template_frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Synthesize a tempo-matched contrasting breakdown/hi-hat-only techno signal for counterfactual testing."""
    swapped = []
    n = len(template_frames)
    for i, f in enumerate(template_frames):
        in_drop = i > int(n * 0.65)
        bp = f["beat_phase"]
        offbeat = float(np.exp(-((bp - 0.5) ** 2) / 0.015))
        sub = 0.05 if not in_drop else float(np.exp(-bp * 8.0) * 0.45)
        high = 0.72 * offbeat + 0.15
        high_mid = 0.60 * abs(np.sin(f["bar_phase"] * np.pi * 4.0))
        low_mid = 0.12 if not in_drop else 0.55
        energy = float(np.clip(0.18 + 0.35 * high + (0.3 if in_drop else 0.0), 0.0, 1.0))
        onset = float(np.clip(offbeat * 0.85, 0.0, 1.0))
        spec = [
            float(np.clip((high if k > 38 else high_mid if k > 20 else sub) * (0.6 + 0.4 * np.sin(k + i)), 0, 1))
            for k in range(64)
        ]
        wave64 = [float(0.5 + 0.35 * high * np.sin(k * 0.9 + i * 0.7)) for k in range(64)]
        swapped.append(
            {
                **f,
                "kick_env": sub,
                "energy": energy,
                "sub": sub,
                "low_mid": low_mid,
                "high_mid": high_mid,
                "high": high,
                "centroid": 0.78 if not in_drop else 0.42,
                "onset": onset,
                "audio_math": [offbeat * 2.0 - 1.0, -high_mid, high, -sub],
                "spectrum64": spec,
                "waveform64": wave64,
            }
        )
    return swapped


class HeadlessShaderRenderer:
    """Reusable ModernGL context supporting ping-pong feedback rendering."""

    def __init__(self, width: int = 256, height: int = 256) -> None:
        self.width = width
        self.height = height
        self.ctx = self._create_context()
        self.vbo: moderngl.Buffer | None = None
        self.tex_a: moderngl.Texture | None = None
        self.tex_b: moderngl.Texture | None = None
        self.fbo_a: moderngl.Framebuffer | None = None
        self.fbo_b: moderngl.Framebuffer | None = None
        self.spec_tex: moderngl.Texture | None = None
        self.wave_tex: moderngl.Texture | None = None
        try:
            self.renderer_info = str(self.ctx.info.get("GL_RENDERER", "unknown"))
            quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4")
            self.vbo = self.ctx.buffer(quad.tobytes())

            self.tex_a = self.ctx.texture((width, height), 4, dtype="f1")
            self.tex_b = self.ctx.texture((width, height), 4, dtype="f1")
            for tex in (self.tex_a, self.tex_b):
                tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                tex.repeat_x = False
                tex.repeat_y = False
            self.fbo_a = self.ctx.framebuffer(color_attachments=[self.tex_a])
            self.fbo_b = self.ctx.framebuffer(color_attachments=[self.tex_b])

            self.spec_tex = self.ctx.texture((64, 1), 1, dtype="f4")
            self.wave_tex = self.ctx.texture((64, 1), 1, dtype="f4")
            for tex in (self.spec_tex, self.wave_tex):
                tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                tex.repeat_x = False
                tex.repeat_y = False
        except Exception:
            self.release()
            raise

    @staticmethod
    def _create_context() -> moderngl.Context:
        if platform.system() == "Linux":
            backend = os.environ.get("PHASENRAUM_GL_BACKEND", "egl")
            return moderngl.create_standalone_context(require=330, backend=backend)
        return moderngl.create_standalone_context(require=330)

    def _clear_ping_pong(self) -> None:
        assert self.fbo_a is not None and self.fbo_b is not None
        self.fbo_a.use()
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.fbo_b.use()
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)

    def _set_uniform(self, prog: moderngl.Program, name: str, val: Any) -> None:
        if name in prog:
            prog[name].value = val

    def render_sequence(
        self,
        model_shader: str,
        frames: list[dict[str, Any]],
        param_values: list[float],
        capture_indices: set[int] | None = None,
    ) -> dict[str, Any]:
        frag_src = build_fragment_shader(model_shader, webgl2=False)
        prog: moderngl.Program | None = None
        vao: moderngl.VertexArray | None = None
        try:
            prog = self.ctx.program(vertex_shader=_VERTEX_SHADER, fragment_shader=frag_src)
            vao = self.ctx.simple_vertex_array(prog, self.vbo, "in_pos")
            self._clear_ping_pong()
            p_padded = (param_values + [0.5] * 5)[:5]
            n_frames = len(frames)
            motion_l1 = np.zeros(n_frames, dtype=np.float32)
            raw_motion_l1 = np.zeros(n_frames, dtype=np.float32)
            lum_delta = np.zeros(n_frames, dtype=np.float32)
            edge_energy = np.zeros(n_frames, dtype=np.float32)
            mean_lum = np.zeros(n_frames, dtype=np.float32)
            mean_rgb = np.zeros((n_frames, 3), dtype=np.float32)
            quad_lum = np.zeros((n_frames, 4), dtype=np.float32)
            spatial_vars = []
            radial_scores = []
            captured: dict[int, np.ndarray] = {}
            prev_rgb: np.ndarray | None = None
            prev_centered: np.ndarray | None = None

            yy, xx = np.mgrid[0 : self.height, 0 : self.width]
            rr = np.sqrt(((xx / (self.width - 1)) - 0.5) ** 2 + ((yy / (self.height - 1)) - 0.5) ** 2)
            inner_mask = rr < 0.25
            outer_mask = rr > 0.38
            hh = self.height // 2
            hw = self.width // 2

            assert self.tex_a and self.tex_b and self.fbo_a and self.fbo_b and self.spec_tex and self.wave_tex
            for idx, f in enumerate(frames):
                src_tex = self.tex_a if idx % 2 == 0 else self.tex_b
                dst_fbo = self.fbo_b if idx % 2 == 0 else self.fbo_a

                spec_arr = np.asarray(f["spectrum64"], dtype="f4")
                wave_arr = np.asarray(f["waveform64"], dtype="f4")
                self.spec_tex.write(spec_arr.tobytes())
                self.wave_tex.write(wave_arr.tobytes())

                self.spec_tex.use(location=0)
                self.wave_tex.use(location=1)
                src_tex.use(location=2)

                self._set_uniform(prog, "uRes", (float(self.width), float(self.height)))
                self._set_uniform(prog, "uTime", float(f["t"]))
                self._set_uniform(prog, "uBpmNorm", float(f["bpm_norm"]))
                self._set_uniform(prog, "uBeatPhase", float(f["beat_phase"]))
                self._set_uniform(prog, "uBarPhase", float(f["bar_phase"]))
                self._set_uniform(prog, "uKickEnv", float(f["kick_env"]))
                self._set_uniform(prog, "uEnergy", float(f["energy"]))
                self._set_uniform(prog, "uSub", float(f["sub"]))
                self._set_uniform(prog, "uLowMid", float(f["low_mid"]))
                self._set_uniform(prog, "uHighMid", float(f["high_mid"]))
                self._set_uniform(prog, "uHigh", float(f["high"]))
                self._set_uniform(prog, "uCentroid", float(f["centroid"]))
                self._set_uniform(prog, "uOnset", float(f["onset"]))
                am = f["audio_math"]
                self._set_uniform(prog, "uAudioMath", (float(am[0]), float(am[1]), float(am[2]), float(am[3])))
                self._set_uniform(prog, "uSpectrum", 0)
                self._set_uniform(prog, "uWaveform", 1)
                self._set_uniform(prog, "uPrevFrame", 2)
                for pi in range(5):
                    self._set_uniform(prog, f"uP{pi}", float(p_padded[pi]))

                dst_fbo.use()
                vao.render(moderngl.TRIANGLE_STRIP)

                raw = dst_fbo.read(components=3, dtype="f1")
                rgb = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
                rgb = np.flipud(rgb)
                rgb_f = rgb.astype(np.float32) / 255.0
                lum = 0.2126 * rgb_f[:, :, 0] + 0.7152 * rgb_f[:, :, 1] + 0.0722 * rgb_f[:, :, 2]

                mean_lum[idx] = float(np.mean(lum))
                mean_rgb[idx] = np.mean(rgb_f, axis=(0, 1))
                quad_lum[idx, 0] = float(np.mean(lum[:hh, :hw]))
                quad_lum[idx, 1] = float(np.mean(lum[:hh, hw:]))
                quad_lum[idx, 2] = float(np.mean(lum[hh:, :hw]))
                quad_lum[idx, 3] = float(np.mean(lum[hh:, hw:]))

                gx = np.abs(np.diff(lum, axis=1)).mean()
                gy = np.abs(np.diff(lum, axis=0)).mean()
                edge_energy[idx] = float(gx + gy)

                centered = _mean_center_rgb(rgb_f)
                if prev_rgb is not None and prev_centered is not None:
                    motion_l1[idx] = float(np.mean(np.abs(centered - prev_centered)))
                    raw_motion_l1[idx] = float(np.mean(np.abs(rgb_f - prev_rgb)))
                    lum_delta[idx] = float(abs(mean_lum[idx] - mean_lum[idx - 1]))
                prev_rgb = rgb_f
                prev_centered = centered

                if idx % 15 == 0 or (capture_indices and idx in capture_indices):
                    spatial_vars.append(float(np.var(rgb_f)))
                    radial_contrast = abs(float(np.mean(lum[inner_mask]) - np.mean(lum[outer_mask])))
                    radial_scores.append(float(np.clip(radial_contrast * 3.5, 0.0, 1.0)))

                if capture_indices and idx in capture_indices:
                    captured[idx] = rgb.copy()

            return {
                "motion_l1": motion_l1,
                "raw_motion_l1": raw_motion_l1,
                "lum_delta": lum_delta,
                "edge_energy": edge_energy,
                "mean_lum": mean_lum,
                "mean_rgb": mean_rgb,
                "quad_lum": quad_lum,
                "spatial_variance": float(np.mean(spatial_vars)) if spatial_vars else 0.0,
                "radial_depth_score": float(np.mean(radial_scores)) if radial_scores else 0.0,
                "captured": captured,
            }
        finally:
            if vao is not None:
                vao.release()
            if prog is not None:
                prog.release()

    def release(self) -> None:
        for res in (
            self.vbo,
            self.fbo_a,
            self.fbo_b,
            self.tex_a,
            self.tex_b,
            self.spec_tex,
            self.wave_tex,
            self.ctx,
        ):
            if res is not None:
                try:
                    res.release()
                except Exception:  # noqa: BLE001
                    pass


def save_contact_sheet(frames_rgb: list[np.ndarray], out_path: Path, tile_size: int = 256) -> None:
    grid = Image.new("RGB", (tile_size * 2, tile_size * 2), color=(0, 0, 0))
    coords = [(0, 0), (tile_size, 0), (0, tile_size), (tile_size, tile_size)]
    for img_arr, (x, y) in zip(frames_rgb[:4], coords):
        im = Image.fromarray(img_arr).resize((tile_size, tile_size), Image.Resampling.BILINEAR)
        grid.paste(im, (x, y))
    grid.save(out_path, format="PNG")


def save_diagnostic_plot(
    wav_path: Path | None,
    audio_frames: list[dict[str, Any]],
    visual_motion: np.ndarray,
    best_r: float,
    best_band: str,
    out_path: Path,
) -> None:
    """Create the Turn 1 -> Turn 2 spectrogram + audio-visual coupling diagnostic PNG."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 4.8), dpi=100, facecolor="#0d0f12")
    try:
        for ax in (ax1, ax2):
            ax.set_facecolor("#111419")
            ax.tick_params(colors="#c8d0d8", labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#2a313c")

        times = np.array([f["t"] for f in audio_frames], dtype=np.float32)

        if wav_path and wav_path.exists():
            from phasenraum.scorers.dsp_metrics import _read_wav_mono

            y, sr = _read_wav_mono(wav_path)
            freqs, t_stft, zxx = stft(y, fs=sr, nperseg=1024, noverlap=512)
            db = 20.0 * np.log10(np.abs(zxx) + 1e-6)
            max_bin = np.searchsorted(freqs, 10000.0)
            ax1.pcolormesh(t_stft, freqs[:max_bin], db[:max_bin], shading="auto", cmap="magma", vmin=-75, vmax=-10)
            ax1.set_yscale("symlog", linthresh=120)
            ax1.set_ylabel("Freq (Hz)", color="#d8e0e8", fontsize=8)
            ax1.set_title("Audio Spectrogram (20Hz - 10kHz)", color="#e8eef4", fontsize=9)
        else:
            spec_mat = np.array([f["spectrum64"] for f in audio_frames], dtype=np.float32).T
            ax1.imshow(spec_mat, aspect="auto", origin="lower", cmap="magma", extent=[0, times[-1], 0, 64])
            ax1.set_ylabel("Log Band", color="#d8e0e8", fontsize=8)
            ax1.set_title("Audio Spectrum Telemetry", color="#e8eef4", fontsize=9)

        onset = np.array([f["onset"] for f in audio_frames], dtype=np.float32)
        kick = np.array([f["kick_env"] for f in audio_frames], dtype=np.float32)
        vm = visual_motion[: len(times)].copy()
        if np.max(vm) > 1e-6:
            vm = vm / np.max(vm)

        ax2.plot(times, kick, color="#38bdf8", linewidth=1.2, alpha=0.85, label="Kick/Sub Env")
        ax2.plot(times, onset, color="#f59e0b", linewidth=1.0, alpha=0.75, label="Audio Onset Flux")
        ax2.plot(times, vm, color="#34d399", linewidth=1.4, alpha=0.95, label="Visual Motion (norm)")
        ax2.set_xlabel("Time (s)", color="#d8e0e8", fontsize=8)
        ax2.set_ylabel("Norm Amp", color="#d8e0e8", fontsize=8)
        ax2.set_title(f"Audio-Visual Coupling (best r={best_r:.3f} on {best_band or 'none'})", color="#e8eef4", fontsize=9)
        ax2.legend(loc="upper right", fontsize=7, facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")

        plt.tight_layout()
        fig.savefig(out_path, dpi=100, facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)


def evaluate_artifact_locally(
    artifact: SynaesthesiaArtifact,
    out_dir: str | Path | None = None,
    external_wav_path: str | Path | None = None,
    alt_wav_path: str | Path | None = None,
    renderer: HeadlessShaderRenderer | None = None,
    render_size: int = 256,
) -> SandboxResult:
    """Full Phase 1 sandbox execution: AST gate + Node DSP + ModernGL ping-pong + counterfactuals + diagnostics."""
    t0 = time.perf_counter()

    # 1. Static AST & allowlist gate BEFORE allocating temp directories
    ast_res = check_ast_gate(artifact)
    if not ast_res.passed:
        return SandboxResult(
            ok=False,
            error="; ".join(ast_res.reasons),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ast_gate=ast_res,
            diagnostics_text="AST_GATE_FAIL: " + "; ".join(ast_res.reasons),
        )

    created_tmp = out_dir is None
    work_dir = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="phasenraum_"))
    work_dir.mkdir(parents=True, exist_ok=True)

    def _cleanup_on_error() -> None:
        if created_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)

    param_map = {p.name: float(p.default) for p in artifact.params}
    param_defaults = [float(p.default) for p in artifact.params]

    # 2. Audio DSP synthesis (Mode B / blend) OR external WAV analysis (Mode A)
    wav_path = work_dir / "audio.wav"
    dsp_telemetry = None
    if artifact.meta.mode in ("coupled_av", "dual_style_blend"):
        audio_res = run_audio_worker(
            {
                "command": "synth",
                "audio_dsp": artifact.audio_dsp,
                "params": param_map,
                "bpm": artifact.meta.bpm,
                "duration_sec": artifact.meta.duration_sec,
                "out_wav_path": str(wav_path),
            }
        )
        if not audio_res.get("ok"):
            _cleanup_on_error()
            return SandboxResult(
                ok=False,
                error=f"Audio DSP runtime error: {audio_res.get('error')}",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                ast_gate=ast_res,
                diagnostics_text=f"AUDIO_DSP_ERROR: {audio_res.get('error')}",
            )
        audio_frames = audio_res["frames"]
        dsp_telemetry = evaluate_techno_dsp(wav_path, target_bpm=artifact.meta.bpm)
    else:
        if not external_wav_path or not Path(external_wav_path).exists():
            _cleanup_on_error()
            return SandboxResult(
                ok=False,
                error="audio_to_visual mode requires a valid external_wav_path",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                ast_gate=ast_res,
            )
        wav_path = Path(external_wav_path)
        audio_res = run_audio_worker(
            {
                "command": "analyze_wav",
                "wav_path": str(wav_path),
                "bpm": artifact.meta.bpm,
                "duration_sec": artifact.meta.duration_sec,
            }
        )
        if not audio_res.get("ok"):
            _cleanup_on_error()
            return SandboxResult(
                ok=False,
                error=f"External WAV analysis failed: {audio_res.get('error')}",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                ast_gate=ast_res,
            )
        audio_frames = audio_res["frames"]

    # 3. GPU headless rendering + mean-centered counterfactuals + parameter perturbations
    own_renderer = renderer is None
    gl = renderer or HeadlessShaderRenderer(width=render_size, height=render_size)
    try:
        n_frames = len(audio_frames)
        key_indices = [
            min(n_frames - 1, max(2, int(n_frames * frac)))
            for frac in (0.12, 0.36, 0.64, 0.90)
        ]
        key_set = set(key_indices)

        primary = gl.render_sequence(
            artifact.visual_shader, audio_frames, param_defaults, capture_indices=key_set
        )

        # Counterfactual pass 1: silent audio (mean-centered frames block uniform tint hacks)
        sub_idx = list(range(0, n_frames, 4))
        sub_orig_frames = [audio_frames[i] for i in sub_idx]
        cf_cap = {len(sub_orig_frames) // 3, len(sub_orig_frames) // 2, (2 * len(sub_orig_frames)) // 3}
        orig_sub = gl.render_sequence(artifact.visual_shader, sub_orig_frames, param_defaults, capture_indices=cf_cap)
        silent_sub = gl.render_sequence(
            artifact.visual_shader, make_silent_frames(sub_orig_frames), param_defaults, capture_indices=cf_cap
        )
        silent_diffs = [
            float(
                np.mean(
                    np.abs(
                        _mean_center_rgb(orig_sub["captured"][ci].astype(np.float32) / 255.0)
                        - _mean_center_rgb(silent_sub["captured"][ci].astype(np.float32) / 255.0)
                    )
                )
            )
            for ci in cf_cap
        ]
        silent_l1_diff = float(np.mean(silent_diffs))

        # Counterfactual pass 2: swapped contrasting audio (or synthetic tempo-matched breakdown)
        swapped_frames: list[dict[str, Any]]
        if alt_wav_path and Path(alt_wav_path).exists():
            alt_res = run_audio_worker(
                {
                    "command": "analyze_wav",
                    "wav_path": str(alt_wav_path),
                    "bpm": artifact.meta.bpm,
                    "duration_sec": artifact.meta.duration_sec,
                }
            )
            swapped_frames = (
                [alt_res["frames"][min(i, len(alt_res["frames"]) - 1)] for i in sub_idx]
                if alt_res.get("ok")
                else make_breakdown_swapped_frames(sub_orig_frames)
            )
        else:
            swapped_frames = make_breakdown_swapped_frames(sub_orig_frames)

        swap_sub = gl.render_sequence(artifact.visual_shader, swapped_frames, param_defaults, capture_indices=cf_cap)
        swap_diffs = [
            float(
                np.mean(
                    np.abs(
                        _mean_center_rgb(orig_sub["captured"][ci].astype(np.float32) / 255.0)
                        - _mean_center_rgb(swap_sub["captured"][ci].astype(np.float32) / 255.0)
                    )
                )
            )
            for ci in cf_cap
        ]
        swapped_audio_l1_diff = float(np.mean(swap_diffs))

        # Parameter perturbation passes across shader-wired parameters (up to 3 visual params)
        param_l1_diffs: list[float] = []
        perturbed_paths: list[str] = []
        pert_idx = len(sub_orig_frames) // 2
        pert_cap = {pert_idx}
        if pert_idx in orig_sub["captured"]:
            base_img = orig_sub["captured"][pert_idx].astype(np.float32) / 255.0
        else:
            base_pert = gl.render_sequence(
                artifact.visual_shader, sub_orig_frames, param_defaults, capture_indices=pert_cap
            )
            base_img = base_pert["captured"][pert_idx].astype(np.float32) / 255.0

        shader_param_indices = [
            i for i in range(len(artifact.params)) if re.search(rf"\buP{i}\b", artifact.visual_shader)
        ]
        test_indices = shader_param_indices[:3] if shader_param_indices else list(range(min(2, len(artifact.params))))

        for p_idx in test_indices:
            pspec = artifact.params[p_idx]
            span = pspec.max - pspec.min
            shifted = pspec.default + 0.42 * span
            if shifted > pspec.max:
                shifted = pspec.default - 0.42 * span
            shifted = float(np.clip(shifted, pspec.min, pspec.max))
            mod_vals = list(param_defaults)
            mod_vals[p_idx] = shifted
            pert_res = gl.render_sequence(artifact.visual_shader, sub_orig_frames, mod_vals, capture_indices=pert_cap)
            pert_img_u8 = pert_res["captured"][pert_idx]
            diff = float(np.mean(np.abs((pert_img_u8.astype(np.float32) / 255.0) - base_img)))
            param_l1_diffs.append(diff)
            p_path = work_dir / f"perturbed_p{p_idx}.png"
            Image.fromarray(pert_img_u8).save(p_path)
            perturbed_paths.append(str(p_path))

    except Exception as exc:  # noqa: BLE001
        _cleanup_on_error()
        return SandboxResult(
            ok=False,
            error=f"GLSL shader compile/render error: {exc}",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ast_gate=ast_res,
            dsp=dsp_telemetry,
            diagnostics_text=f"SHADER_ERROR: {exc}",
        )
    finally:
        if own_renderer:
            gl.release()

    # 4. Compute deterministic visual sync metrics + save Turn 1 diagnostic PNGs
    vis_sync = evaluate_visual_sync(
        audio_frames=audio_frames,
        visual_series=primary,
        spatial_variance=primary["spatial_variance"],
        radial_depth_score=primary["radial_depth_score"],
        silent_l1_diff=silent_l1_diff,
        swapped_audio_l1_diff=swapped_audio_l1_diff,
        param_l1_diffs=param_l1_diffs,
    )

    keyframe_arrays = [primary["captured"][idx] for idx in key_indices]
    keyframe_paths: list[str] = []
    for ki, arr in enumerate(keyframe_arrays):
        kp = work_dir / f"keyframe_{ki}.png"
        Image.fromarray(arr).save(kp)
        keyframe_paths.append(str(kp))

    contact_sheet_path = work_dir / "contact_sheet.png"
    save_contact_sheet(keyframe_arrays, contact_sheet_path, tile_size=256)

    diag_plot_path = work_dir / "diagnostic_plot.png"
    save_diagnostic_plot(
        wav_path=wav_path,
        audio_frames=audio_frames,
        visual_motion=primary["motion_l1"],
        best_r=vis_sync.best_band_xcorr,
        best_band=vis_sync.best_band_name,
        out_path=diag_plot_path,
    )

    diag_lines = [
        f"AST lines={ast_res.total_lines}, dsp_prims={ast_res.used_dsp_primitives}, shader_prims={ast_res.used_shader_primitives}",
        f"VisualSync passed={vis_sync.passed} score={vis_sync.av_sync_score} best_r={vis_sync.best_band_xcorr} ({vis_sync.best_band_name}, lag={vis_sync.best_lag_frames}) "
        f"silent_diff={vis_sync.silent_l1_diff} swap_diff={vis_sync.swapped_audio_l1_diff} strobe={vis_sync.strobe_ratio} radial_depth={vis_sync.radial_depth_score}",
        f"ParamEdit score={vis_sync.param_edit_score} diffs={vis_sync.param_l1_diffs}",
    ]
    if vis_sync.reasons:
        diag_lines.append("VisualIssues: " + "; ".join(vis_sync.reasons))
    if dsp_telemetry is not None:
        diag_lines.append(
            f"TechnoDSP passed={dsp_telemetry.passed} score={dsp_telemetry.dsp_health_score} "
            f"rms={dsp_telemetry.rms_dbfs}dBFS peak={dsp_telemetry.peak_dbfs}dBFS crest={dsp_telemetry.crest_factor_db}dB "
            f"flatness={dsp_telemetry.spectral_flatness} est_bpm={dsp_telemetry.estimated_bpm} "
            f"beat_ac={dsp_telemetry.beat_autocorr_peak} bar_evo={dsp_telemetry.bar_evolution_score}"
        )
        if dsp_telemetry.reasons:
            diag_lines.append("DspIssues: " + "; ".join(dsp_telemetry.reasons))

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ok_all = ast_res.passed and vis_sync.passed and (dsp_telemetry.passed if dsp_telemetry else True)
    return SandboxResult(
        ok=ok_all,
        elapsed_ms=elapsed_ms,
        ast_gate=ast_res,
        dsp=dsp_telemetry,
        visual_sync=vis_sync,
        wav_path=str(wav_path),
        contact_sheet_png_path=str(contact_sheet_path),
        diagnostic_png_path=str(diag_plot_path),
        keyframe_paths=keyframe_paths,
        perturbed_keyframe_paths=perturbed_paths,
        diagnostics_text="\n".join(diag_lines),
    )
