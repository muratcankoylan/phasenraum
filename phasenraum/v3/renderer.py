"""Hardware ModernGL 2-Pass Render Graph (Buffer A RGBA16F + Image RGBA8), Counterfactual Sync, and Motion Strip Renderer."""

from __future__ import annotations

import math
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib
import moderngl
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phasenraum.v3.ast_gate import check_v3_ast_gate
from phasenraum.v3.schema import (
    V3SandboxResult,
    V3SongProfile,
    V3VisualProgram,
    V3VisualTelemetry,
)

STDLIB_PATH = Path(__file__).resolve().parent / "stdlib.glsl"

VERT_SHADER_330 = """#version 330 core
in vec2 in_pos;
out vec2 vUv;
void main() {
    vUv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BUFFER_A_FOOTER = """
void main() {
    vec2 p = (vUv - 0.5) * vec2(uRes.x / max(1.0, uRes.y), 1.0);
    vec4 st = renderBufferA(vUv, p, uTime);
    fragColor = clamp(st, vec4(-8.0), vec4(8.0));
}
"""

IMAGE_FOOTER = """
void main() {
    vec2 p = (vUv - 0.5) * vec2(uRes.x / max(1.0, uRes.y), 1.0);
    vec3 col = renderImage(vUv, p, uTime);
    fragColor = vec4(clamp(max(col, vec3(0.0)), 0.0, 1.0), 1.0);
}
"""


@lru_cache(maxsize=1)
def load_v3_stdlib() -> str:
    return STDLIB_PATH.read_text(encoding="utf-8")


def assemble_v3_pass_shader(user_glsl: str, *, pass_kind: str, webgl2: bool = False) -> str:
    header = "#version 300 es\nprecision highp float;\n" if webgl2 else "#version 330 core\n"
    footer = BUFFER_A_FOOTER if pass_kind == "buffer_a" else IMAGE_FOOTER
    stdlib = load_v3_stdlib()
    return header + stdlib.replace("// {{PASS_BODY}}", user_glsl + "\n" + footer)


def _set_uniform(prog: moderngl.Program, name: str, value: Any) -> None:
    if name not in prog:
        return
    u = prog[name]
    if isinstance(value, (list, tuple)):
        u.value = tuple(float(x) for x in value)
    else:
        u.value = float(value) if not isinstance(value, int) else value


class V3MultiPassRenderer:
    """Headless ModernGL 330 2-pass ping-pong renderer: Buffer A (RGBA16F) -> Image (RGBA8)."""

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
        # Float16 Buffer A for PDE/reaction-diffusion/phosphor simulation precision
        self.buf_a_0 = self.ctx.texture((w, h), 4, dtype="f2")
        self.buf_a_1 = self.ctx.texture((w, h), 4, dtype="f2")
        self.img_0 = self.ctx.texture((w, h), 4, dtype="f1")
        self.img_1 = self.ctx.texture((w, h), 4, dtype="f1")
        for tex in (self.buf_a_0, self.buf_a_1, self.img_0, self.img_1):
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
        self.fbo_a_0 = self.ctx.framebuffer(color_attachments=[self.buf_a_0])
        self.fbo_a_1 = self.ctx.framebuffer(color_attachments=[self.buf_a_1])
        self.fbo_img_0 = self.ctx.framebuffer(color_attachments=[self.img_0])
        self.fbo_img_1 = self.ctx.framebuffer(color_attachments=[self.img_1])

    def resize(self, w: int, h: int) -> None:
        if w == self.width and h == self.height:
            return
        for obj in (
            self.fbo_a_0, self.fbo_a_1, self.fbo_img_0, self.fbo_img_1,
            self.buf_a_0, self.buf_a_1, self.img_0, self.img_1,
        ):
            obj.release()
        self._alloc_targets(w, h)

    def clear_buffers(self) -> None:
        for fbo in (self.fbo_a_0, self.fbo_a_1, self.fbo_img_0, self.fbo_img_1):
            fbo.use()
            self.ctx.clear(0.0, 0.0, 0.0, 1.0)

    def compile_program(
        self, prog: V3VisualProgram
    ) -> tuple[moderngl.Program, moderngl.VertexArray, moderngl.Program, moderngl.VertexArray]:
        frag_a = assemble_v3_pass_shader(prog.buffer_a_glsl, pass_kind="buffer_a", webgl2=False)
        frag_img = assemble_v3_pass_shader(prog.image_glsl, pass_kind="image", webgl2=False)
        gl_a = self.ctx.program(vertex_shader=VERT_SHADER_330, fragment_shader=frag_a)
        vao_a = self.ctx.vertex_array(gl_a, [(self.quad_vbo, "2f", "in_pos")])
        try:
            gl_img = self.ctx.program(vertex_shader=VERT_SHADER_330, fragment_shader=frag_img)
            vao_img = self.ctx.vertex_array(gl_img, [(self.quad_vbo, "2f", "in_pos")])
        except Exception:
            vao_a.release()
            gl_a.release()
            raise
        return gl_a, vao_a, gl_img, vao_img

    def _bind_common_uniforms(
        self,
        gl_prog: moderngl.Program,
        spec: dict[str, Any],
        ch_state: dict[str, Any],
        p_vals: list[float],
        frame_idx: int,
    ) -> None:
        _set_uniform(gl_prog, "uRes", (float(self.width), float(self.height)))
        _set_uniform(gl_prog, "uTime", float(spec.get("time", spec["song_time"])))
        _set_uniform(gl_prog, "uSongTime", float(spec["song_time"]))
        _set_uniform(gl_prog, "uSongProgress", float(spec.get("song_progress", 0.0)))
        _set_uniform(gl_prog, "uChapterProgress", float(spec.get("chapter_progress", 0.0)))
        _set_uniform(gl_prog, "uBeatPhase", float(spec.get("beat_phase", 0.0)))
        _set_uniform(gl_prog, "uBarPhase", float(spec.get("bar_phase", 0.0)))
        _set_uniform(gl_prog, "uFrame", float(frame_idx))

        for uname, key in (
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
            _set_uniform(gl_prog, uname, float(spec.get(key, 0.0)))

        _set_uniform(gl_prog, "uBgColor", ch_state["bg"])
        _set_uniform(gl_prog, "uColorA", ch_state["color_a"])
        _set_uniform(gl_prog, "uColorB", ch_state["color_b"])
        _set_uniform(gl_prog, "uColorC", ch_state["color_c"])
        _set_uniform(gl_prog, "uIntensity", ch_state["intensity"])
        _set_uniform(gl_prog, "uDensity", ch_state["density"])
        _set_uniform(gl_prog, "uSpeed", ch_state["speed"])
        _set_uniform(gl_prog, "uScale", ch_state["scale"])
        _set_uniform(gl_prog, "uMorph", ch_state["morph"])
        _set_uniform(gl_prog, "uContrast", ch_state["contrast"])
        _set_uniform(gl_prog, "uGlow", ch_state["glow"])
        _set_uniform(gl_prog, "uReactivity", ch_state["reactivity"])
        _set_uniform(gl_prog, "uFeedback", ch_state["feedback"])
        _set_uniform(gl_prog, "uCameraZ", ch_state["camera_z"])

        for i in range(5):
            _set_uniform(gl_prog, f"uP{i}", p_vals[i])
        _set_uniform(gl_prog, "uBufferA", 0)
        _set_uniform(gl_prog, "uPrevImage", 1)

    def render_sequence(
        self,
        gl_a: moderngl.Program,
        vao_a: moderngl.VertexArray,
        gl_img: moderngl.Program,
        vao_img: moderngl.VertexArray,
        song_prog: V3VisualProgram,
        frames_spec: list[dict[str, Any]],
        *,
        params_override: dict[str, float] | None = None,
        return_last_buf_a: bool = False,
    ) -> tuple[list[np.ndarray], np.ndarray | None]:
        self.clear_buffers()
        p_vals = [float(p.default) for p in song_prog.params]
        if params_override:
            for i, p in enumerate(song_prog.params):
                if p.name in params_override:
                    p_vals[i] = float(params_override[p.name])
        while len(p_vals) < 5:
            p_vals.append(0.5)

        out: list[np.ndarray] = []
        ping = 0
        last_buf_fbo = self.fbo_a_0
        for idx, spec in enumerate(frames_spec):
            t_song = float(spec["song_time"])
            ch_state = song_prog.evaluate_chapter_state(t_song)

            prev_buf_tex = self.buf_a_0 if ping == 0 else self.buf_a_1
            dst_buf_tex = self.buf_a_1 if ping == 0 else self.buf_a_0
            dst_buf_fbo = self.fbo_a_1 if ping == 0 else self.fbo_a_0
            prev_img_tex = self.img_0 if ping == 0 else self.img_1
            dst_img_fbo = self.fbo_img_1 if ping == 0 else self.fbo_img_0

            # Pass 1: Buffer A simulation/feedback step
            dst_buf_fbo.use()
            prev_buf_tex.use(location=0)
            prev_img_tex.use(location=1)
            self._bind_common_uniforms(gl_a, spec, ch_state, p_vals, idx)
            vao_a.render(moderngl.TRIANGLE_STRIP)

            # Pass 2: Image render pass reading updated Buffer A
            dst_img_fbo.use()
            dst_buf_tex.use(location=0)
            prev_img_tex.use(location=1)
            self._bind_common_uniforms(gl_img, spec, ch_state, p_vals, idx)
            vao_img.render(moderngl.TRIANGLE_STRIP)

            raw = dst_img_fbo.read(components=3, alignment=1)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
            out.append(np.flipud(arr).copy())
            last_buf_fbo = dst_buf_fbo
            ping = 1 - ping

        last_buf_np: np.ndarray | None = None
        if return_last_buf_a:
            raw_b = last_buf_fbo.read(components=4, dtype="f2")
            last_buf_np = np.frombuffer(raw_b, dtype=np.float16).astype(np.float32).reshape((self.height, self.width, 4))
        return out, last_buf_np

    def release(self) -> None:
        for obj in (
            self.fbo_a_0, self.fbo_a_1, self.fbo_img_0, self.fbo_img_1,
            self.buf_a_0, self.buf_a_1, self.img_0, self.img_1,
            self.quad_vbo, self.ctx,
        ):
            try:
                obj.release()
            except Exception:
                pass


def _make_silent_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = (
        "sub", "low_mid", "high_mid", "high", "energy", "kick_env",
        "onset", "harmonic", "percussive", "centroid", "section_energy",
    )
    out = []
    for s in specs:
        c = dict(s)
        for k in keys:
            c[k] = 0.0
        out.append(c)
    return out


def _make_swapped_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Anti-phase / inverted acoustic envelope counterfactual (decisive even on periodic 4/4 kicks)."""
    keys = (
        "sub", "low_mid", "high_mid", "high", "energy", "kick_env",
        "onset", "harmonic", "percussive", "centroid", "section_energy",
    )
    n = len(specs)
    shift = max(2, n // 2)
    out = []
    for i, s in enumerate(specs):
        c = dict(s)
        src = specs[(i + shift) % n]
        for k in keys:
            # Blend shifted + inverted envelope so periodic 4-on-the-floor beats are strictly out of phase
            c[k] = round(max(0.0, min(1.0, 0.85 * (1.0 - float(src[k])))), 4)
        out.append(c)
    return out


def _perceptual_flux(frames_f32: list[np.ndarray]) -> np.ndarray:
    """High-pass luminance + spatial Sobel gradient flux (unbiased for dark cinematic palettes)."""
    if len(frames_f32) < 2:
        return np.zeros((0,), dtype=np.float64)
    lumas = [0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2] for f in frames_f32]
    edges = [
        np.abs(np.diff(lm, axis=1, prepend=lm[:, :1])) + np.abs(np.diff(lm, axis=0, prepend=lm[:1, :]))
        for lm in lumas
    ]
    mean_scene_luma = max(0.06, float(np.mean([np.mean(lm) for lm in lumas])))
    flux = []
    for i in range(1, len(lumas)):
        dl = float(np.mean(np.abs(lumas[i] - lumas[i - 1]))) / mean_scene_luma
        de = float(np.mean(np.abs(edges[i] - edges[i - 1]))) / mean_scene_luma
        flux.append(0.50 * dl + 0.50 * de)
    return np.asarray(flux, dtype=np.float64)


def _safe_xcorr_lag(a: np.ndarray, b: np.ndarray, max_lag: int = 2) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 8 or b.size < 8 or np.std(a) < 1e-6 or np.std(b) < 1e-6:
        return 0.0
    a = (a - np.mean(a)) / (np.std(a) + 1e-8)
    b = (b - np.mean(b)) / (np.std(b) + 1e-8)
    best = 0.0
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            x, y = a[-lag:], b[:lag]
        elif lag > 0:
            x, y = a[:-lag], b[lag:]
        else:
            x, y = a, b
        if x.size < 6:
            continue
        c = float(np.mean(x * y))
        if math.isfinite(c) and c > best:
            best = c
    return max(0.0, min(1.0, best))


def _save_arc_contact_sheet(frames: list[np.ndarray], labels: list[str], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tw, th = 384, 216
    sheet = Image.new("RGB", (tw * 3, th * 2), (6, 8, 12))
    draw = ImageDraw.Draw(sheet)
    for idx in range(min(6, len(frames))):
        im = Image.fromarray(frames[idx]).resize((tw, th), Image.Resampling.BILINEAR)
        x0 = (idx % 3) * tw
        y0 = (idx // 3) * th
        sheet.paste(im, (x0, y0))
        lbl = labels[idx] if idx < len(labels) else f"CH{idx + 1}"
        draw.rectangle([x0 + 6, y0 + 6, x0 + min(tw - 6, 12 + len(lbl) * 6), y0 + 22], fill=(5, 7, 10))
        draw.text((x0 + 10, y0 + 9), lbl, fill=(235, 225, 195))
    sheet.save(str(out_path))
    return out_path


def _save_motion_filmstrip(
    frames: list[np.ndarray],
    timestamps: list[float],
    kicks: list[float],
    out_path: Path,
) -> Path:
    """Save 4x2 dense 8-frame drop motion filmstrip (1152x432) with kick impulse bars for video-level judging."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tw, th = 288, 216
    sheet = Image.new("RGB", (tw * 4, th * 2), (6, 8, 12))
    draw = ImageDraw.Draw(sheet)
    for idx in range(min(8, len(frames))):
        im = Image.fromarray(frames[idx]).resize((tw, th), Image.Resampling.BILINEAR)
        x0 = (idx % 4) * tw
        y0 = (idx // 4) * th
        sheet.paste(im, (x0, y0))
        ts = timestamps[idx] if idx < len(timestamps) else 0.0
        kv = kicks[idx] if idx < len(kicks) else 0.0
        lbl = f"F{idx + 1} t={ts:.2f}s K={kv:.2f}"
        draw.rectangle([x0 + 4, y0 + 4, x0 + 148, y0 + 20], fill=(5, 7, 10))
        draw.text((x0 + 8, y0 + 7), lbl, fill=(245, 235, 210))
        # Kick bar visualization at bottom of tile so judge can verify frame-by-frame beat lock
        bar_w = int(max(2, min(tw - 12, kv * (tw - 12))))
        draw.rectangle([x0 + 6, y0 + th - 10, x0 + tw - 6, y0 + th - 5], fill=(22, 26, 34))
        col = (245, 80, 75) if kv > 0.55 else (110, 210, 190)
        draw.rectangle([x0 + 6, y0 + th - 10, x0 + 6 + bar_w, y0 + th - 5], fill=col)
    sheet.save(str(out_path))
    return out_path


def _save_v3_diagnostic_plot(
    chapter_audio_e: list[float],
    chapter_vis_e: list[float],
    chapter_labels: list[str],
    drop_times: np.ndarray,
    drop_kick: np.ndarray,
    drop_flux: np.ndarray,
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
    df = drop_flux / max(1e-5, float(np.max(drop_flux)))
    ax2.plot(drop_times, dk, color="#ef5350", linewidth=1.6, label="Drop Kick/Sub Envelope")
    ax2.plot(drop_times, df, color="#c8ff3d", linewidth=1.6, label="Perceptual Edge+Luma Motion Flux")
    ax2.set_xlabel("Drop Window Time (s)", fontsize=8)
    ax2.set_ylim(-0.05, 1.1)
    ax2.set_title("Micro Acoustic Reactivity (Peak Drop 15 FPS Window)", fontsize=9, color="#e6edf5")
    ax2.legend(fontsize=7.5, frameon=False, loc="upper right")

    fig.tight_layout(pad=0.8)
    fig.savefig(str(out_path), dpi=100, facecolor="#080a0e")
    plt.close(fig)
    return out_path


def evaluate_v3_program_locally(
    prog: V3VisualProgram,
    profile: V3SongProfile,
    *,
    out_dir: str | Path | None = None,
    renderer: V3MultiPassRenderer | None = None,
) -> V3SandboxResult:
    """Full v3 2-pass sandbox verification: AST gate + 6-chapter arc + 8-frame drop motion strip + counterfactuals."""
    t0 = time.perf_counter()
    gate = check_v3_ast_gate(prog, profile=profile)
    if not gate.passed:
        return V3SandboxResult(
            ok=False,
            error="AST gate failed: " + "; ".join(gate.reasons),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            ast_gate=gate,
            diagnostics_text="AST GATE REJECTED:\n" + "\n".join(f"- {r}" for r in gate.reasons),
        )

    owns_renderer = renderer is None
    if renderer is None:
        renderer = V3MultiPassRenderer(width=384, height=216)

    gl_a = vao_a = gl_img = vao_img = None
    try:
        try:
            gl_a, vao_a, gl_img, vao_img = renderer.compile_program(prog)
        except Exception as exc:
            return V3SandboxResult(
                ok=False,
                error=f"GLSL compile error: {exc}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                ast_gate=gate,
                diagnostics_text=f"GLSL COMPILATION FAILED:\n{exc}",
            )

        # 1) Render 6 chronological chapter keyframes (warmed 12 frames each for Buffer A PDE/feedback steady-state)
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
        buf_activities: list[float] = []

        for mid_t, lbl, ae in sample_points[:6]:
            warm_specs = []
            for step in range(12):
                ts = max(0.0, min(profile.duration_sec - 0.05, mid_t - 0.75 + step * 0.066))
                a = profile.sample_at(ts)
                warm_specs.append({"song_time": ts, "time": ts, **a})
            seq, buf_a_arr = renderer.render_sequence(
                gl_a, vao_a, gl_img, vao_img, prog, warm_specs, return_last_buf_a=True
            )
            if buf_a_arr is not None and np.isfinite(buf_a_arr).all():
                buf_activities.append(float(np.std(buf_a_arr[:, :, :3])))
            f_prev = seq[-2].astype(np.float32) / 255.0
            f_last = seq[-1].astype(np.float32) / 255.0
            ch_frames.append(seq[-1])
            luma = float(np.mean(0.2126 * f_last[:, :, 0] + 0.7152 * f_last[:, :, 1] + 0.0722 * f_last[:, :, 2]))
            mot = float(np.mean(np.abs(f_last - f_prev)))
            ch_lumas.append(round(luma, 4))
            ch_motions.append(round(mot, 4))
            ch_audio_e.append(round(ae, 4))
            ch_labels.append(lbl)

        buffer_a_activity = float(np.mean(buf_activities)) if buf_activities else 0.0
        inter_diffs = [
            float(np.mean(np.abs(ch_frames[i].astype(np.float32) / 255.0 - ch_frames[i + 1].astype(np.float32) / 255.0)))
            for i in range(len(ch_frames) - 1)
        ]
        mean_inter_l1 = float(np.mean(inter_diffs)) if inter_diffs else 0.0
        spatial_var = float(np.mean([float(np.var(f.astype(np.float32) / 255.0)) for f in ch_frames]))

        def _norm01(vals: list[float]) -> np.ndarray:
            arr = np.asarray(vals, dtype=np.float64)
            lo, hi = float(np.min(arr)), float(np.max(arr))
            return np.zeros_like(arr) if hi - lo < 1e-6 else (arr - lo) / (hi - lo)

        vis_arc = 0.55 * _norm01(ch_lumas) + 0.45 * _norm01(ch_motions)
        aud_arc = _norm01(ch_audio_e)
        if np.std(vis_arc) > 1e-5 and np.std(aud_arc) > 1e-5:
            macro_corr = float(np.corrcoef(vis_arc, aud_arc)[0, 1])
            if not math.isfinite(macro_corr):
                macro_corr = 0.0
        else:
            macro_corr = 0.0
        evol_factor = float(np.clip((mean_inter_l1 - 0.02) / 0.14, 0.0, 1.0))
        macro_arc_score = float(np.clip(0.55 * max(0.0, (macro_corr + 0.2) / 1.2) + 0.45 * evol_factor, 0.0, 1.0))

        # 2) 15 FPS Peak Drop Micro-Sync + Perceptual Edge/Luma Flux + 8-frame Motion Strip
        peak_ch = max(profile.chapters, key=lambda c: c.energy_mean)
        drop_mid = 0.5 * (peak_ch.t_start + peak_ch.t_end)
        drop_start = max(0.0, min(profile.duration_sec - 3.6, drop_mid - 1.8))
        n_drop = 48  # 3.2s at 15 FPS
        drop_dt = 1.0 / 15.0
        drop_specs = []
        for i in range(n_drop):
            ts = min(profile.duration_sec - 0.02, drop_start + i * drop_dt)
            a = profile.sample_at(ts)
            drop_specs.append({"song_time": ts, "time": ts, **a})

        drop_frames, _ = renderer.render_sequence(gl_a, vao_a, gl_img, vao_img, prog, drop_specs)
        f_floats = [f.astype(np.float32) / 255.0 for f in drop_frames]
        raw_l1 = np.array([float(np.mean(np.abs(f_floats[i] - f_floats[i - 1]))) for i in range(1, n_drop)])
        flux = _perceptual_flux(f_floats)
        max_frame_l1 = float(np.max(raw_l1)) if raw_l1.size else 0.0
        strobe_ratio = float(np.mean(raw_l1 > 0.26)) if raw_l1.size else 0.0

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
            xc = _safe_xcorr_lag(flux, bvec, max_lag=2)
            if xc > best_xcorr:
                best_xcorr = xc
                best_band = bname

        # Counterfactuals on matched cold-started 16-frame burst (identical Buffer A init state)
        cf_specs = drop_specs[:16]
        cf_norm = f_floats[:16]
        sil_frames, _ = renderer.render_sequence(gl_a, vao_a, gl_img, vao_img, prog, _make_silent_specs(cf_specs))
        swp_frames, _ = renderer.render_sequence(gl_a, vao_a, gl_img, vao_img, prog, _make_swapped_specs(cf_specs))
        cf_sil = [f.astype(np.float32) / 255.0 for f in sil_frames]
        cf_swp = [f.astype(np.float32) / 255.0 for f in swp_frames]
        silent_l1 = float(np.mean([np.mean(np.abs(a - b)) for a, b in zip(cf_norm[4:], cf_sil[4:])]))
        swapped_l1 = float(np.mean([np.mean(np.abs(a - b)) for a, b in zip(cf_norm[4:], cf_swp[4:])]))

        if silent_l1 < 0.006 or swapped_l1 < 0.004:
            cf_mult = 0.10
        elif silent_l1 < 0.015 or swapped_l1 < 0.010:
            cf_mult = 0.55
        else:
            cf_mult = 1.0
        micro_sync_score = float(np.clip(best_xcorr * cf_mult, 0.0, 1.0))

        # 3) Slider perturbation test on 6-frame drop burst
        p_specs = drop_specs[:6]
        base_p_frame = f_floats[5]
        param_diffs: list[float] = []
        for p in prog.params:
            ov_hi = {q.name: q.default for q in prog.params}
            ov_lo = dict(ov_hi)
            ov_hi[p.name] = p.max
            ov_lo[p.name] = p.min
            f_hi_seq, _ = renderer.render_sequence(gl_a, vao_a, gl_img, vao_img, prog, p_specs, params_override=ov_hi)
            f_lo_seq, _ = renderer.render_sequence(gl_a, vao_a, gl_img, vao_img, prog, p_specs, params_override=ov_lo)
            f_hi = f_hi_seq[-1].astype(np.float32) / 255.0
            f_lo = f_lo_seq[-1].astype(np.float32) / 255.0
            diff = max(
                float(np.mean(np.abs(f_hi - base_p_frame))),
                float(np.mean(np.abs(f_lo - base_p_frame))),
                float(np.mean(np.abs(f_hi - f_lo))),
            )
            param_diffs.append(round(diff, 4))
        param_edit_score = (
            float(np.clip(np.mean([min(1.0, d / 0.04) for d in param_diffs]), 0.0, 1.0)) if param_diffs else 0.0
        )

        # Continuity score
        strobe_pen = max(0.0, 1.0 - strobe_ratio * 2.5)
        motion_health = float(np.clip(float(np.mean(raw_l1)) / 0.012, 0.0, 1.0))
        var_health = float(np.clip(spatial_var / 0.008, 0.0, 1.0))
        continuity_score = float(np.clip(0.40 * strobe_pen + 0.30 * motion_health + 0.30 * var_health, 0.0, 1.0))

        reasons: list[str] = []
        if spatial_var < 0.0018:
            reasons.append(f"Visual output nearly blank/flat (spatial_var={spatial_var:.5f})")
        if float(np.mean(raw_l1)) < 0.0010:
            reasons.append(f"Visual output frozen/static (mean_motion={float(np.mean(raw_l1)):.5f})")
        if strobe_ratio > 0.35:
            reasons.append(f"Excessive unmusical strobing (strobe_ratio={strobe_ratio:.2f})")
        if silent_l1 < 0.005:
            reasons.append(f"Audio-ignorant shader (silent_l1_diff={silent_l1:.5f} < 0.005)")
        if mean_inter_l1 < 0.015:
            reasons.append(f"Chapters do not visually evolve across the song (inter_chapter_l1={mean_inter_l1:.4f})")

        passed = len(reasons) == 0
        tel = V3VisualTelemetry(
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
            buffer_a_activity=round(buffer_a_activity, 4),
        )

        arc_path: str | None = None
        strip_path: str | None = None
        diag_path: str | None = None
        kf_paths: list[str] = []
        if out_dir is not None:
            od = Path(out_dir)
            od.mkdir(parents=True, exist_ok=True)
            for idx, fr in enumerate(ch_frames):
                p_kf = od / f"chapter_{idx:02d}.png"
                Image.fromarray(fr).save(str(p_kf))
                kf_paths.append(str(p_kf))
            arc_path = str(_save_arc_contact_sheet(ch_frames, ch_labels, od / "arc_sheet.png"))
            # Pick 8 consecutive frames spaced by 2 frames (0.133s apart) centered on the strongest kick
            kicks_arr = np.array([s["kick_env"] for s in drop_specs], dtype=np.float64)
            peak_idx = int(np.argmax(kicks_arr[12:36])) + 12
            start_idx = max(8, min(n_drop - 16, peak_idx - 4))
            strip_idxs = [start_idx + j * 2 for j in range(8)]
            strip_frames = [drop_frames[j] for j in strip_idxs]
            strip_ts = [float(drop_specs[j]["song_time"]) for j in strip_idxs]
            strip_ks = [float(drop_specs[j]["kick_env"]) for j in strip_idxs]
            strip_path = str(_save_motion_filmstrip(strip_frames, strip_ts, strip_ks, od / "motion_strip.png"))
            drop_t_arr = np.array([s["song_time"] for s in drop_specs[1:]], dtype=np.float64)
            diag_path = str(
                _save_v3_diagnostic_plot(
                    aud_arc.tolist(),
                    vis_arc.tolist(),
                    [f"CH{i + 1}" for i in range(len(ch_frames))],
                    drop_t_arr,
                    band_series["kick_env"],
                    flux,
                    od / "diagnostic.png",
                )
            )

        diag_txt = (
            f"GATE={'PASS' if passed else 'FAIL'} | "
            f"micro_sync={micro_sync_score:.3f} (best={best_band} r={best_xcorr:.3f}, sil_diff={silent_l1:.4f}, swp_diff={swapped_l1:.4f}) | "
            f"macro_arc={macro_arc_score:.3f} (corr={macro_corr:+.3f}, inter_ch_l1={mean_inter_l1:.4f}) | "
            f"continuity={continuity_score:.3f} (strobe={strobe_ratio:.2f}, var={spatial_var:.4f}) | "
            f"param_edit={param_edit_score:.3f} | bufA_std={buffer_a_activity:.4f}"
        )
        if reasons:
            diag_txt += "\nFAILURES:\n" + "\n".join(f"- {r}" for r in reasons)

        return V3SandboxResult(
            ok=passed,
            error="; ".join(reasons) if reasons else None,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            ast_gate=gate,
            telemetry=tel,
            arc_sheet_png_path=arc_path,
            motion_strip_png_path=strip_path,
            diagnostic_png_path=diag_path,
            chapter_keyframe_paths=kf_paths,
            diagnostics_text=diag_txt,
        )
    finally:
        for obj in (vao_img, gl_img, vao_a, gl_a):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        if owns_renderer:
            renderer.release()


def render_v3_full_song_mp4(
    prog: V3VisualProgram,
    profile: V3SongProfile,
    out_mp4_path: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    t_start: float = 0.0,
    max_duration_sec: float | None = None,
    warmup_frames: int = 24,
    params_override: dict[str, float] | None = None,
) -> Path:
    """Render continuous 2-pass visual film directly to H.264+AAC MP4 muxed with song audio."""
    out_mp4 = Path(out_mp4_path).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    t0 = max(0.0, min(float(t_start), max(0.0, profile.duration_sec - 1.0)))
    avail = max(1.0, profile.duration_sec - t0)
    dur = min(avail, max_duration_sec) if max_duration_sec else avail
    n_frames = max(1, int(round(dur * fps)))

    renderer = V3MultiPassRenderer(width=width, height=height)
    gl_a = vao_a = gl_img = vao_img = None
    proc = None
    try:
        gl_a, vao_a, gl_img, vao_img = renderer.compile_program(prog)
        renderer.clear_buffers()
        p_vals = [float(p.default) for p in prog.params]
        if params_override:
            for i, p in enumerate(prog.params):
                if p.name in params_override:
                    p_vals[i] = float(params_override[p.name])
        while len(p_vals) < 5:
            p_vals.append(0.5)

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
            "-ss", f"{t0:.3f}", "-i", str(profile.audio_path), "-t", f"{dur:.3f}",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        ping = 0
        # Warm up Buffer A feedback/PDE state cleanly prior to recording when starting mid-song
        n_warm = max(0, int(warmup_frames)) if t0 > 0.0 else 0
        for wi in range(n_warm):
            ts_w = max(0.0, t0 - (n_warm - wi) / float(fps))
            spec_w = {"song_time": ts_w, "time": ts_w, **profile.sample_at(ts_w)}
            ch_w = prog.evaluate_chapter_state(ts_w)
            prev_buf_tex = renderer.buf_a_0 if ping == 0 else renderer.buf_a_1
            dst_buf_tex = renderer.buf_a_1 if ping == 0 else renderer.buf_a_0
            dst_buf_fbo = renderer.fbo_a_1 if ping == 0 else renderer.fbo_a_0
            prev_img_tex = renderer.img_0 if ping == 0 else renderer.img_1
            dst_img_fbo = renderer.fbo_img_1 if ping == 0 else renderer.fbo_img_0
            dst_buf_fbo.use()
            prev_buf_tex.use(location=0)
            prev_img_tex.use(location=1)
            renderer._bind_common_uniforms(gl_a, spec_w, ch_w, p_vals, wi)
            vao_a.render(moderngl.TRIANGLE_STRIP)
            dst_img_fbo.use()
            dst_buf_tex.use(location=0)
            prev_img_tex.use(location=1)
            renderer._bind_common_uniforms(gl_img, spec_w, ch_w, p_vals, wi)
            vao_img.render(moderngl.TRIANGLE_STRIP)
            ping = 1 - ping

        for i in range(n_frames):
            ts = t0 + i / float(fps)
            spec = {"song_time": ts, "time": ts, **profile.sample_at(ts)}
            ch_state = prog.evaluate_chapter_state(ts)

            prev_buf_tex = renderer.buf_a_0 if ping == 0 else renderer.buf_a_1
            dst_buf_tex = renderer.buf_a_1 if ping == 0 else renderer.buf_a_0
            dst_buf_fbo = renderer.fbo_a_1 if ping == 0 else renderer.fbo_a_0
            prev_img_tex = renderer.img_0 if ping == 0 else renderer.img_1
            dst_img_fbo = renderer.fbo_img_1 if ping == 0 else renderer.fbo_img_0

            dst_buf_fbo.use()
            prev_buf_tex.use(location=0)
            prev_img_tex.use(location=1)
            renderer._bind_common_uniforms(gl_a, spec, ch_state, p_vals, n_warm + i)
            vao_a.render(moderngl.TRIANGLE_STRIP)

            dst_img_fbo.use()
            dst_buf_tex.use(location=0)
            prev_img_tex.use(location=1)
            renderer._bind_common_uniforms(gl_img, spec, ch_state, p_vals, n_warm + i)
            vao_img.render(moderngl.TRIANGLE_STRIP)

            raw = dst_img_fbo.read(components=3, alignment=1)
            arr = np.flipud(np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)))
            proc.stdin.write(arr.tobytes())
            ping = 1 - ping

        proc.stdin.close()
        rc = proc.wait(timeout=300)
        if rc != 0:
            raise RuntimeError(f"ffmpeg MP4 export failed with exit code {rc}")
        return out_mp4
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        for obj in (vao_img, gl_img, vao_a, gl_a):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        renderer.release()
