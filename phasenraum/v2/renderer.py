"""Hardware ModernGL full-song macro-fluid renderer, verifier, and MP4 exporter for PHASENRAUM v2."""

from __future__ import annotations

import math
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib
import moderngl
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from phasenraum.v2.ast_gate import check_v2_ast_gate  # noqa: E402
from phasenraum.v2.schema import (  # noqa: E402
    SongAudioProfile,
    SongVisualProgram,
    V2SandboxResult,
    V2VisualTelemetry,
)

V2_DIR = Path(__file__).resolve().parent
MACRO_FLUID_PRELUDE_PATH = V2_DIR / "macro_fluid_prelude.glsl"

VERT_SHADER_330 = """#version 330 core
in vec2 in_pos;
out vec2 vUv;
void main() {
    vUv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""


def _resolve_prelude_path() -> Path:
    for cand in (
        V2_DIR / "macro_fluid_prelude.glsl",
        Path("/root/phasenraum/v2/macro_fluid_prelude.glsl"),
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"macro_fluid_prelude.glsl not found near {V2_DIR}")


def assemble_v2_fragment_shader(user_glsl: str, *, webgl2: bool = False) -> str:
    prelude = _resolve_prelude_path().read_text(encoding="utf-8")
    header = "#version 300 es\nprecision highp float;\n" if webgl2 else "#version 330 core\n"
    if "// {{MODEL_SHADER}}" not in prelude:
        raise RuntimeError("macro_fluid_prelude.glsl missing // {{MODEL_SHADER}} anchor")
    return header + prelude.replace("// {{MODEL_SHADER}}", user_glsl)


def _set_uniform(prog: moderngl.Program, name: str, value: Any) -> None:
    if name not in prog:
        return
    u = prog[name]
    if isinstance(value, (list, tuple)):
        u.value = tuple(float(x) for x in value)
    else:
        u.value = float(value) if not isinstance(value, int) else value


class V2MacroFluidRenderer:
    """Headless hardware ModernGL ping-pong renderer for PHASENRAUM v2 macro-fluid programs."""

    def __init__(self, width: int = 384, height: int = 216, backend: str | None = None) -> None:
        self.width = int(width)
        self.height = int(height)
        if backend is not None:
            self.ctx = moderngl.create_standalone_context(backend=backend)
        else:
            try:
                self.ctx = moderngl.create_standalone_context(backend="egl")
            except Exception:
                self.ctx = moderngl.create_standalone_context()
        self.quad_vbo = self.ctx.buffer(
            np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32).tobytes()
        )
        self._alloc_targets(self.width, self.height)

    def _alloc_targets(self, w: int, h: int) -> None:
        self.width = w
        self.height = h
        self.tex_a = self.ctx.texture((w, h), 4, dtype="f1")
        self.tex_b = self.ctx.texture((w, h), 4, dtype="f1")
        for tex in (self.tex_a, self.tex_b):
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
        self.fbo_a = self.ctx.framebuffer(color_attachments=[self.tex_a])
        self.fbo_b = self.ctx.framebuffer(color_attachments=[self.tex_b])

    def resize(self, w: int, h: int) -> None:
        if w == self.width and h == self.height:
            return
        for obj in (self.fbo_a, self.fbo_b, self.tex_a, self.tex_b):
            obj.release()
        self._alloc_targets(w, h)

    def clear_buffers(self) -> None:
        for fbo in (self.fbo_a, self.fbo_b):
            fbo.use()
            self.ctx.clear(0.0, 0.0, 0.0, 1.0)

    def compile_program(self, visual_glsl: str) -> tuple[moderngl.Program, moderngl.VertexArray]:
        frag = assemble_v2_fragment_shader(visual_glsl, webgl2=False)
        gl_prog = self.ctx.program(vertex_shader=VERT_SHADER_330, fragment_shader=frag)
        vao = self.ctx.vertex_array(gl_prog, [(self.quad_vbo, "2f", "in_pos")])
        return gl_prog, vao

    def render_sequence(
        self,
        gl_prog: moderngl.Program,
        vao: moderngl.VertexArray,
        song_prog: SongVisualProgram,
        frames_spec: list[dict[str, Any]],
        params_override: dict[str, float] | None = None,
    ) -> list[np.ndarray]:
        """Render a sequence of frames with ping-pong advection history, returning RGB uint8 HxWx3 arrays."""
        self.clear_buffers()
        param_vals = [
            float((params_override or {}).get(p.name, p.default))
            for p in song_prog.params
        ]
        while len(param_vals) < 5:
            param_vals.append(0.0)

        out_frames: list[np.ndarray] = []
        ping = 0
        for spec in frames_spec:
            t_song = float(spec["song_time"])
            t_shader = float(spec.get("time", t_song))
            ch_state = song_prog.evaluate_chapter_state(t_song)

            prev_tex = self.tex_b if ping == 0 else self.tex_a
            dst_fbo = self.fbo_a if ping == 0 else self.fbo_b
            dst_fbo.use()
            self.ctx.viewport = (0, 0, self.width, self.height)
            prev_tex.use(location=0)
            _set_uniform(gl_prog, "uPrevFrame", 0)
            _set_uniform(gl_prog, "uRes", (float(self.width), float(self.height)))
            _set_uniform(gl_prog, "uTime", t_shader)
            _set_uniform(gl_prog, "uSongTime", t_song)
            _set_uniform(gl_prog, "uSongProgress", min(1.0, max(0.0, t_song / max(1.0, song_prog.meta.duration_sec))))
            _set_uniform(gl_prog, "uChapterProgress", ch_state["chapter_progress"])
            _set_uniform(gl_prog, "uBeatPhase", spec["beat_phase"])
            _set_uniform(gl_prog, "uBarPhase", spec["bar_phase"])

            for u_name, key in (
                ("uSub", "sub"),
                ("uLowMid", "low_mid"),
                ("uHighMid", "high_mid"),
                ("uHigh", "high"),
                ("uEnergy", "energy"),
                ("uKickEnv", "kick_env"),
                ("uOnset", "onset"),
                ("uHarmonic", "harmonic"),
                ("uPercussive", "percussive"),
                ("uCentroid", "centroid"),
                ("uSectionEnergy", "section_energy"),
            ):
                _set_uniform(gl_prog, u_name, spec[key])

            _set_uniform(gl_prog, "uMotif0", ch_state["motif0"])
            _set_uniform(gl_prog, "uMotif1", ch_state["motif1"])
            _set_uniform(gl_prog, "uCVoid", ch_state["c_void"])
            _set_uniform(gl_prog, "uCBody", ch_state["c_body"])
            _set_uniform(gl_prog, "uCMica", ch_state["c_mica"])
            _set_uniform(gl_prog, "uCHighlight", ch_state["c_highlight"])

            for u_name, key in (
                ("uViscosity", "viscosity"),
                ("uTurbulence", "turbulence"),
                ("uFlowSpeed", "flow_speed"),
                ("uFoldScale", "fold_scale"),
                ("uGloss", "gloss"),
                ("uMicaSparkle", "mica_sparkle"),
                ("uIrisRadius", "iris_radius"),
                ("uRelief", "relief"),
                ("uReactivity", "reactivity"),
                ("uVoidMask", "void_mask"),
            ):
                _set_uniform(gl_prog, u_name, ch_state[key])

            for i in range(5):
                _set_uniform(gl_prog, f"uP{i}", param_vals[i])

            vao.render(moderngl.TRIANGLE_STRIP)
            raw = dst_fbo.read(components=3, alignment=1)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
            # Flip Y so top-left is origin for PNG/video output
            out_frames.append(np.flipud(arr).copy())
            ping = 1 - ping

        return out_frames

    def release(self) -> None:
        for obj in (self.fbo_a, self.fbo_b, self.tex_a, self.tex_b, self.quad_vbo, self.ctx):
            try:
                obj.release()
            except Exception:
                pass


def _make_silent_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    zero_keys = ("sub", "low_mid", "high_mid", "high", "energy", "kick_env", "onset", "harmonic", "percussive", "centroid")
    return [{**s, **{k: 0.0 for k in zero_keys}} for s in specs]


def _make_swapped_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    n = len(specs)
    for i, s in enumerate(specs):
        # Time-shifted / inverted contrasting offbeat breakdown acoustic profile
        bp = (s["beat_phase"] + 0.5) % 1.0
        offbeat = float(math.exp(-((bp - 0.5) ** 2) / 0.018))
        inv = 1.0 - s["energy"]
        out.append(
            {
                **s,
                "sub": 0.08 * inv,
                "kick_env": 0.10 * inv,
                "low_mid": 0.25 + 0.3 * math.sin(i * 0.4),
                "high_mid": 0.65 * offbeat,
                "high": 0.78 * offbeat,
                "energy": 0.22 + 0.3 * offbeat,
                "onset": 0.85 * offbeat,
                "harmonic": 0.75 * (1.0 - s["percussive"]),
                "percussive": 0.15 * offbeat,
                "centroid": 0.82,
            }
        )
    return out


def _safe_xcorr_lag(a: np.ndarray, b: np.ndarray, max_lag: int = 3) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 6 or b.size < 6:
        return 0.0
    if np.std(a) < 1e-6 or np.std(b) < 1e-6:
        return 0.0
    best = 0.0
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            x, y = a[-lag:], b[:lag]
        elif lag > 0:
            x, y = a[:-lag], b[lag:]
        else:
            x, y = a, b
        if x.size < 5 or np.std(x) < 1e-6 or np.std(y) < 1e-6:
            continue
        c = float(np.corrcoef(x, y)[0, 1])
        if math.isfinite(c) and c > best:
            best = c
    return max(0.0, min(1.0, best))


def _save_arc_contact_sheet(
    frames: list[np.ndarray],
    labels: list[str],
    out_path: Path,
) -> Path:
    """Save 3x2 cinematic 16:9 arc contact sheet across 6 song chapters."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tw, th = 384, 216
    cols, rows = 3, 2
    sheet = Image.new("RGB", (tw * cols, th * rows), (6, 8, 12))
    draw = ImageDraw.Draw(sheet)
    for idx in range(min(6, len(frames))):
        im = Image.fromarray(frames[idx]).resize((tw, th), Image.Resampling.BILINEAR)
        x0 = (idx % cols) * tw
        y0 = (idx // cols) * th
        sheet.paste(im, (x0, y0))
        lbl = labels[idx] if idx < len(labels) else f"CH{idx + 1}"
        draw.rectangle([x0 + 6, y0 + 6, x0 + min(tw - 6, 12 + len(lbl) * 6), y0 + 22], fill=(5, 7, 10))
        draw.text((x0 + 10, y0 + 9), lbl, fill=(235, 225, 195))
    sheet.save(str(out_path))
    return out_path


def _save_v2_diagnostic_plot(
    chapter_audio_e: list[float],
    chapter_vis_e: list[float],
    chapter_labels: list[str],
    drop_times: np.ndarray,
    drop_kick: np.ndarray,
    drop_motion: np.ndarray,
    out_path: Path,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 4.6), dpi=100, facecolor="#080a0e")

    x = np.arange(len(chapter_audio_e))
    ax1.set_facecolor("#0f131a")
    ax1.grid(color="#1f2733", linewidth=0.5)
    ax1.plot(x, chapter_audio_e, color="#f2c14e", marker="o", linewidth=2.0, label="Song Chapter Audio Energy")
    ax1.plot(x, chapter_vis_e, color="#5eead4", marker="s", linewidth=2.0, label="Rendered Visual Intensity+Motion")
    ax1.set_xticks(x)
    ax1.set_xticklabels(chapter_labels, fontsize=7.5)
    ax1.set_ylim(-0.05, 1.1)
    ax1.set_title("Macro-Arc Alignment Across Song Chapters", fontsize=9, color="#e6edf5")
    ax1.legend(fontsize=7.5, frameon=False, loc="upper left")

    ax2.set_facecolor("#0f131a")
    ax2.grid(color="#1f2733", linewidth=0.5)
    dk = drop_kick / max(1e-5, float(np.max(drop_kick)))
    dm = drop_motion / max(1e-5, float(np.max(drop_motion)))
    ax2.plot(drop_times, dk, color="#ef5350", linewidth=1.6, label="Drop Kick/Sub Envelope")
    ax2.plot(drop_times, dm, color="#c8ff3d", linewidth=1.6, label="Visual Fluid Motion Flux")
    ax2.set_xlabel("Drop Window Time (s)", fontsize=8)
    ax2.set_ylim(-0.05, 1.1)
    ax2.set_title("Micro Acoustic Reactivity (Peak Drop 15 FPS Window)", fontsize=9, color="#e6edf5")
    ax2.legend(fontsize=7.5, frameon=False, loc="upper right")

    fig.tight_layout(pad=0.8)
    fig.savefig(str(out_path), dpi=100, facecolor="#080a0e")
    plt.close(fig)
    return out_path


def evaluate_v2_program_locally(
    prog: SongVisualProgram,
    profile: SongAudioProfile,
    *,
    out_dir: str | Path | None = None,
    renderer: V2MacroFluidRenderer | None = None,
) -> V2SandboxResult:
    """Full v2 sandbox verification: AST gate + 6-chapter arc + Drop micro-sync + counterfactuals."""
    t0 = time.perf_counter()
    gate = check_v2_ast_gate(prog, profile=profile)
    if not gate.passed:
        return V2SandboxResult(
            ok=False,
            error="AST gate failed: " + "; ".join(gate.reasons),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            ast_gate=gate,
            diagnostics_text="AST GATE REJECTED:\n" + "\n".join(f"- {r}" for r in gate.reasons),
        )

    owns_renderer = renderer is None
    if renderer is None:
        renderer = V2MacroFluidRenderer(width=384, height=216)

    gl_prog = None
    vao = None
    try:
        try:
            gl_prog, vao = renderer.compile_program(prog.visual_glsl)
        except Exception as exc:
            return V2SandboxResult(
                ok=False,
                error=f"GLSL compile error: {exc}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                ast_gate=gate,
                diagnostics_text=f"GLSL COMPILATION FAILED:\n{exc}",
            )

        # 1) Render 6 chronologically ordered keyframes across the entire song (warmed 5 frames each)
        sample_points: list[tuple[float, str, float]] = []
        if len(profile.chapters) >= 6:
            idxs = np.linspace(0, len(profile.chapters) - 1, 6).round().astype(int).tolist()
            for i in idxs:
                ch = profile.chapters[i]
                mid_t = 0.5 * (ch.t_start + ch.t_end)
                sample_points.append((mid_t, f"CH{ch.index + 1} {ch.role.upper()} {mid_t:.0f}s", float(ch.energy_mean)))
        else:
            for ch in profile.chapters:
                mid_t = 0.5 * (ch.t_start + ch.t_end)
                sample_points.append((mid_t, f"CH{ch.index + 1} {ch.role.upper()} {mid_t:.0f}s", float(ch.energy_mean)))
            # Add extra chronological sub-points inside longest chapters until we have 6 tiles
            by_dur = sorted(profile.chapters, key=lambda c: c.t_end - c.t_start, reverse=True)
            k = 0
            while len(sample_points) < 6 and by_dur:
                ch = by_dur[k % len(by_dur)]
                frac = 0.25 if k < len(by_dur) else 0.75
                ts = ch.t_start + (ch.t_end - ch.t_start) * frac
                ae = float(profile.sample_at(ts)["energy"])
                sample_points.append((ts, f"CH{ch.index + 1} {ch.role.upper()} {ts:.0f}s", ae))
                k += 1
            sample_points.sort(key=lambda item: item[0])

        ch_frames: list[np.ndarray] = []
        ch_lumas: list[float] = []
        ch_motions: list[float] = []
        ch_audio_e: list[float] = []
        ch_labels: list[str] = []

        for mid_t, lbl, ae in sample_points[:6]:

            warm_specs = []
            for step in range(6):
                ts = max(0.0, min(profile.duration_sec - 0.05, mid_t - 0.30 + step * 0.066))
                a = profile.sample_at(ts)
                warm_specs.append({"song_time": ts, "time": ts, **a})
            seq = renderer.render_sequence(gl_prog, vao, prog, warm_specs)
            f_prev = seq[-2].astype(np.float32) / 255.0
            f_last = seq[-1].astype(np.float32) / 255.0
            ch_frames.append(seq[-1])
            luma = float(np.mean(0.2126 * f_last[:, :, 0] + 0.7152 * f_last[:, :, 1] + 0.0722 * f_last[:, :, 2]))
            mot = float(np.mean(np.abs(f_last - f_prev)))
            ch_lumas.append(round(luma, 4))
            ch_motions.append(round(mot, 4))
            ch_audio_e.append(round(ae, 4))
            ch_labels.append(lbl)

        # Inter-chapter visual evolution (do chapters genuinely morph visually across the song?)
        inter_diffs = []
        for i in range(len(ch_frames) - 1):
            a = ch_frames[i].astype(np.float32) / 255.0
            b = ch_frames[i + 1].astype(np.float32) / 255.0
            inter_diffs.append(float(np.mean(np.abs(a - b))))
        mean_inter_l1 = float(np.mean(inter_diffs)) if inter_diffs else 0.0
        spatial_var = float(np.mean([float(np.var(f.astype(np.float32) / 255.0)) for f in ch_frames]))

        # Macro-arc alignment: combine normalized chapter luminance + motion and correlate with chapter audio energy
        def _norm01(vals: list[float]) -> np.ndarray:
            arr = np.asarray(vals, dtype=np.float64)
            lo, hi = float(np.min(arr)), float(np.max(arr))
            if hi - lo < 1e-6:
                return np.zeros_like(arr)
            return (arr - lo) / (hi - lo)

        vis_arc = 0.55 * _norm01(ch_lumas) + 0.45 * _norm01(ch_motions)
        aud_arc = _norm01(ch_audio_e)
        if np.std(vis_arc) > 1e-5 and np.std(aud_arc) > 1e-5:
            macro_corr = float(np.corrcoef(vis_arc, aud_arc)[0, 1])
            if not math.isfinite(macro_corr):
                macro_corr = 0.0
        else:
            macro_corr = 0.0
        # Reward positive arc correlation + real inter-chapter contrast
        evol_factor = float(np.clip((mean_inter_l1 - 0.02) / 0.14, 0.0, 1.0))
        macro_arc_score = float(np.clip(0.55 * max(0.0, (macro_corr + 0.2) / 1.2) + 0.45 * evol_factor, 0.0, 1.0))

        # 2) Micro-sync 4s 15 FPS window on Peak Drop/Climax chapter + Counterfactual checks
        peak_ch = max(profile.chapters, key=lambda c: c.energy_mean)
        drop_mid = 0.5 * (peak_ch.t_start + peak_ch.t_end)
        drop_start = max(0.0, min(profile.duration_sec - 4.0, drop_mid - 2.0))
        n_drop = 48  # 3.2 seconds at 15 FPS (fast, deterministic, ~6-7 techno beats)
        drop_dt = 1.0 / 15.0
        drop_specs = []
        for i in range(n_drop):
            ts = min(profile.duration_sec - 0.02, drop_start + i * drop_dt)
            a = profile.sample_at(ts)
            drop_specs.append({"song_time": ts, "time": ts, **a})

        drop_frames = renderer.render_sequence(gl_prog, vao, prog, drop_specs)
        # Visual frame-to-frame motion flux
        f_floats = [f.astype(np.float32) / 255.0 for f in drop_frames]
        motion = np.array([float(np.mean(np.abs(f_floats[i] - f_floats[i - 1]))) for i in range(1, n_drop)])
        max_frame_l1 = float(np.max(motion)) if motion.size else 0.0
        strobe_ratio = float(np.mean(motion > 0.24)) if motion.size else 0.0

        # Best cross-correlation against real acoustic bands
        band_series = {
            "kick_env": np.array([s["kick_env"] for s in drop_specs[1:]], dtype=np.float64),
            "sub": np.array([s["sub"] for s in drop_specs[1:]], dtype=np.float64),
            "percussive": np.array([s["percussive"] for s in drop_specs[1:]], dtype=np.float64),
            "onset": np.array([s["onset"] for s in drop_specs[1:]], dtype=np.float64),
            "energy": np.array([s["energy"] for s in drop_specs[1:]], dtype=np.float64),
        }
        best_band = "kick_env"
        best_xcorr = 0.0
        for bname, bvec in band_series.items():
            xc = _safe_xcorr_lag(motion, bvec, max_lag=3)
            if xc > best_xcorr:
                best_xcorr = xc
                best_band = bname

        # Counterfactuals on 12-frame sub-window (fast + decisive)
        cf_specs = drop_specs[:12]
        cf_norm = f_floats[:12]
        cf_sil = [f.astype(np.float32) / 255.0 for f in renderer.render_sequence(gl_prog, vao, prog, _make_silent_specs(cf_specs))]
        cf_swp = [f.astype(np.float32) / 255.0 for f in renderer.render_sequence(gl_prog, vao, prog, _make_swapped_specs(cf_specs))]
        silent_l1 = float(np.mean([np.mean(np.abs(a - b)) for a, b in zip(cf_norm[3:], cf_sil[3:])]))
        swapped_l1 = float(np.mean([np.mean(np.abs(a - b)) for a, b in zip(cf_norm[3:], cf_swp[3:])]))

        if silent_l1 < 0.006 or swapped_l1 < 0.004:
            cf_mult = 0.10
        elif silent_l1 < 0.015 or swapped_l1 < 0.010:
            cf_mult = 0.55
        else:
            cf_mult = 1.0

        micro_sync_score = float(np.clip(best_xcorr * cf_mult, 0.0, 1.0))

        # 3) Parameter perturbation check on 4-frame drop burst
        p_specs = drop_specs[:4]
        base_p_frame = cf_norm[3]
        param_diffs: list[float] = []
        for p in prog.params:
            ov_hi = {q.name: q.default for q in prog.params}
            ov_lo = dict(ov_hi)
            ov_hi[p.name] = p.max
            ov_lo[p.name] = p.min
            f_hi = renderer.render_sequence(gl_prog, vao, prog, p_specs, params_override=ov_hi)[-1].astype(np.float32) / 255.0
            f_lo = renderer.render_sequence(gl_prog, vao, prog, p_specs, params_override=ov_lo)[-1].astype(np.float32) / 255.0
            diff = max(float(np.mean(np.abs(f_hi - base_p_frame))), float(np.mean(np.abs(f_lo - base_p_frame))), float(np.mean(np.abs(f_hi - f_lo))))
            param_diffs.append(round(diff, 4))
        param_edit_score = float(np.clip(np.mean([min(1.0, d / 0.04) for d in param_diffs]), 0.0, 1.0)) if param_diffs else 0.0

        # Continuity score: penalize static frozen output and epileptic strobing
        strobe_pen = max(0.0, 1.0 - strobe_ratio * 2.5)
        motion_health = float(np.clip(float(np.mean(motion)) / 0.015, 0.0, 1.0))
        var_health = float(np.clip(spatial_var / 0.008, 0.0, 1.0))
        continuity_score = float(np.clip(0.40 * strobe_pen + 0.30 * motion_health + 0.30 * var_health, 0.0, 1.0))

        # Hard telemetry pass criteria
        reasons: list[str] = []
        if spatial_var < 0.0018:
            reasons.append(f"Visual output nearly blank/flat (spatial_var={spatial_var:.5f})")
        if float(np.mean(motion)) < 0.0012:
            reasons.append(f"Visual output frozen/static (mean_motion={float(np.mean(motion)):.5f})")
        if strobe_ratio > 0.35:
            reasons.append(f"Excessive unmusical strobing (strobe_ratio={strobe_ratio:.2f})")
        if silent_l1 < 0.005:
            reasons.append(f"Audio-ignorant shader (silent_l1_diff={silent_l1:.5f} < 0.005)")
        if mean_inter_l1 < 0.015:
            reasons.append(f"Chapters do not visually evolve across the song (inter_chapter_l1={mean_inter_l1:.4f})")

        passed = len(reasons) == 0
        tel = V2VisualTelemetry(
            passed=passed,
            reasons=reasons,
            best_band_xcorr=round(best_xcorr, 4),
            best_band_name=best_band,
            silent_l1_diff=round(silent_l1, 4),
            swapped_l1_diff=round(swapped_l1, 4),
            counterfactual_multiplier=round(cf_mult, 3),
            micro_sync_score=round(micro_sync_score, 4),
            chapter_lumas=ch_lumas,
            chapter_motion_energies=ch_motions,
            chapter_audio_energies=ch_audio_e,
            macro_arc_corr=round(macro_corr, 4),
            macro_arc_score=round(macro_arc_score, 4),
            mean_inter_chapter_l1=round(mean_inter_l1, 4),
            max_frame_l1=round(max_frame_l1, 4),
            strobe_ratio=round(strobe_ratio, 4),
            spatial_variance=round(spatial_var, 5),
            continuity_score=round(continuity_score, 4),
            param_l1_diffs=param_diffs,
            param_edit_score=round(param_edit_score, 4),
        )

        arc_sheet_path = None
        diag_path = None
        ch_paths: list[str] = []
        if out_dir is not None:
            od = Path(out_dir)
            od.mkdir(parents=True, exist_ok=True)
            arc_sheet_path = str(_save_arc_contact_sheet(ch_frames, ch_labels, od / "arc_sheet.png"))
            for i, f in enumerate(ch_frames):
                fp = od / f"chapter_{i:02d}.png"
                Image.fromarray(f).save(str(fp))
                ch_paths.append(str(fp))
            drop_t_arr = np.arange(1, n_drop) * drop_dt
            diag_path = str(
                _save_v2_diagnostic_plot(
                    chapter_audio_e=aud_arc.tolist(),
                    chapter_vis_e=vis_arc.tolist(),
                    chapter_labels=[f"CH{i + 1}" for i in range(len(ch_lumas))],
                    drop_times=drop_t_arr,
                    drop_kick=band_series["kick_env"],
                    drop_motion=motion,
                    out_path=od / "diagnostic.png",
                )
            )

        diag_txt = (
            f"GATE={'PASS' if passed else 'FAIL'} | "
            f"micro_sync={micro_sync_score:.3f} (best={best_band} r={best_xcorr:.3f}, sil_diff={silent_l1:.4f}, swp_diff={swapped_l1:.4f}) | "
            f"macro_arc={macro_arc_score:.3f} (corr={macro_corr:+.3f}, inter_ch_l1={mean_inter_l1:.4f}) | "
            f"continuity={continuity_score:.3f} (strobe={strobe_ratio:.2f}, var={spatial_var:.4f}) | "
            f"param_edit={param_edit_score:.3f}"
        )
        if reasons:
            diag_txt += "\nISSUES:\n" + "\n".join(f"- {r}" for r in reasons)

        return V2SandboxResult(
            ok=passed,
            error="; ".join(reasons) if reasons else None,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            ast_gate=gate,
            telemetry=tel,
            arc_sheet_png_path=arc_sheet_path,
            diagnostic_png_path=diag_path,
            chapter_keyframe_paths=ch_paths,
            diagnostics_text=diag_txt,
        )
    finally:
        if vao is not None:
            vao.release()
        if gl_prog is not None:
            gl_prog.release()
        if owns_renderer:
            renderer.release()


def render_full_song_mp4(
    prog: SongVisualProgram,
    profile: SongAudioProfile,
    out_mp4_path: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    max_duration_sec: float | None = None,
    progress_cb: Any = None,
) -> Path:
    """Offline hardware-accelerated full-song MP4 music video export muxed with original MP3 audio."""
    out_mp4 = Path(out_mp4_path)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    dur = min(profile.duration_sec, max_duration_sec) if max_duration_sec else profile.duration_sec
    n_frames = max(1, int(round(dur * fps)))

    renderer = V2MacroFluidRenderer(width=width, height=height)
    gl_prog, vao = renderer.compile_program(prog.visual_glsl)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        profile.audio_path,
        "-t",
        f"{dur:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        renderer.clear_buffers()
        param_vals = [float(p.default) for p in prog.params] + [0.0] * max(0, 5 - len(prog.params))
        ping = 0
        assert proc.stdin is not None
        for idx in range(n_frames):
            t_song = idx / float(fps)
            a = profile.sample_at(t_song)
            ch_state = prog.evaluate_chapter_state(t_song)

            prev_tex = renderer.tex_b if ping == 0 else renderer.tex_a
            dst_fbo = renderer.fbo_a if ping == 0 else renderer.fbo_b
            dst_fbo.use()
            renderer.ctx.viewport = (0, 0, width, height)
            prev_tex.use(location=0)
            _set_uniform(gl_prog, "uPrevFrame", 0)
            _set_uniform(gl_prog, "uRes", (float(width), float(height)))
            _set_uniform(gl_prog, "uTime", t_song)
            _set_uniform(gl_prog, "uSongTime", t_song)
            _set_uniform(gl_prog, "uSongProgress", min(1.0, t_song / max(1.0, profile.duration_sec)))
            _set_uniform(gl_prog, "uChapterProgress", ch_state["chapter_progress"])
            _set_uniform(gl_prog, "uBeatPhase", a["beat_phase"])
            _set_uniform(gl_prog, "uBarPhase", a["bar_phase"])

            for u_name, key in (
                ("uSub", "sub"), ("uLowMid", "low_mid"), ("uHighMid", "high_mid"),
                ("uHigh", "high"), ("uEnergy", "energy"), ("uKickEnv", "kick_env"),
                ("uOnset", "onset"), ("uHarmonic", "harmonic"), ("uPercussive", "percussive"),
                ("uCentroid", "centroid"), ("uSectionEnergy", "section_energy"),
            ):
                _set_uniform(gl_prog, u_name, a[key])

            _set_uniform(gl_prog, "uMotif0", ch_state["motif0"])
            _set_uniform(gl_prog, "uMotif1", ch_state["motif1"])
            _set_uniform(gl_prog, "uCVoid", ch_state["c_void"])
            _set_uniform(gl_prog, "uCBody", ch_state["c_body"])
            _set_uniform(gl_prog, "uCMica", ch_state["c_mica"])
            _set_uniform(gl_prog, "uCHighlight", ch_state["c_highlight"])
            for u_name, key in (
                ("uViscosity", "viscosity"), ("uTurbulence", "turbulence"), ("uFlowSpeed", "flow_speed"),
                ("uFoldScale", "fold_scale"), ("uGloss", "gloss"), ("uMicaSparkle", "mica_sparkle"),
                ("uIrisRadius", "iris_radius"), ("uRelief", "relief"), ("uReactivity", "reactivity"),
                ("uVoidMask", "void_mask"),
            ):
                _set_uniform(gl_prog, u_name, ch_state[key])
            for i in range(5):
                _set_uniform(gl_prog, f"uP{i}", param_vals[i])

            vao.render(moderngl.TRIANGLE_STRIP)
            raw = dst_fbo.read(components=3, alignment=1)
            arr = np.flipud(np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)))
            proc.stdin.write(arr.tobytes())
            ping = 1 - ping
            if progress_cb and (idx % max(1, fps * 2) == 0 or idx == n_frames - 1):
                progress_cb(idx + 1, n_frames)
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg MP4 encoding failed with exit code {rc}")
        return out_mp4
    finally:
        if proc.poll() is None:
            proc.kill()
        vao.release()
        gl_prog.release()
        renderer.release()
