#!/usr/bin/env python3
"""PHASENRAUM v3 Universal Multi-Style 2-Pass WebGL2 Live-Coding Studio Server.

Serves `player/v3.html` on localhost AND provides:
- `GET /healthz` & `GET /api/v3/health`: Studio status, active v3 RL checkpoint, and 6-style registry.
- `GET /api/v3/styles`: All 6 visual aesthetics (4 train + 2 strict zero-shot holdout) + auto-direct option.
- `GET /api/v3/demos`: Multi-genre permissive CC demo tracks from `data/v3_dataset/corpus_manifest.json`.
- `GET /api/v3/stdlib.glsl`: Shared GLSL ES 3.00 / 330 core creative-coding stdlib for browser WebGL2 compilation.
- `POST /api/v3/upload-and-direct`: Upload any MP3/WAV/OGG/FLAC/M4A (or select a multi-genre demo track) + target style
  -> runs full-song acoustic analysis + optional LAION-CLAP timbre detection
  -> streams live SSE (`stage`, `analysis`, `thought`, `turn`, `done`) from the trained PHASENRAUM v3 Tinker RL
     checkpoint (`thinkingmachines/Inkling-2-Mini`, LoRA rank=32, effort=0.5) across Turn-1 + Turn-2 visual/motion
     self-repair (with deterministic `v3_gold_baselines` fallback when offline or requested)
  -> hot-loads the 2-pass (`Buffer A` RGBA16F ping-pong + `Image`) shader into the browser WebGL2 engine!
- `GET /api/v3/jobs/<job_id>/audio` & `GET /api/v3/demo-audio/<song_id>`: HTTP 206 Byte-Range audio streaming.
- `POST /api/v3/jobs/<job_id>/export-mp4` & `GET /api/v3/jobs/<job_id>/video.mp4`: Hardware ModernGL 2-pass
  1280x720@30fps full-song MP4 export muxed with original audio.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from datetime import datetime
import json
import mimetypes
import os
import re
import shutil
import signal
import tempfile
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from phasenraum.tinker_utils import extract_assistant_text, make_image_part_from_bytes
from phasenraum.tracking import load_project_env
from phasenraum.v3.ast_gate import check_v3_ast_gate
from phasenraum.v3.audio_analyzer import analyze_v3_song
from phasenraum.v3.gold_baselines import build_v3_gold_baseline
from phasenraum.v3.prompts import (
    build_v3_system_prompt,
    build_v3_turn1_prompt,
    build_v3_turn2_prompt,
)
from phasenraum.v3.renderer import (
    V3MultiPassRenderer,
    evaluate_v3_program_locally,
    render_v3_full_song_mp4,
)
from phasenraum.v3.schema import (
    V3SandboxResult,
    V3SongProfile,
    V3VisualProgram,
    parse_v3_program_from_text,
)
from phasenraum.v3.styles import (
    V3_ALL_STYLE_IDS,
    V3_CLAP_TIMBRE_PROMPTS,
    V3_HOLDOUT_STYLE_IDS,
    V3_STYLES,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAYER_DIR = REPO_ROOT / "player"
STDLIB_PATH = REPO_ROOT / "phasenraum" / "v3" / "stdlib.glsl"
V3_CORPUS_MANIFEST = REPO_ROOT / "data" / "v3_dataset" / "corpus_manifest.json"
STUDIO_JOBS_ROOT = Path(
    (os.environ.get("PHASENRAUM_V3_JOBS_DIR") or "").strip()
    or str(Path(tempfile.gettempdir()) / "phasenraum_v3_studio_jobs")
)
MAX_RETAINED_JOBS = max(1, int((os.environ.get("PHASENRAUM_STUDIO_MAX_JOBS") or "12").strip() or "12"))

DEFAULT_MODEL_NAME = "thinkingmachines/Inkling-2-Mini"
DEFAULT_V3_SAMPLER_URI = "tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/sampler_weights/final"
V3_CHECKPOINT_CANDIDATES = (
    REPO_ROOT / "artifacts" / "v3_universal_rl_r2" / "checkpoints.jsonl",
    REPO_ROOT / "artifacts" / "v3_universal_rl_r1" / "checkpoints.jsonl",
)

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
ALLOWED_AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".webm"}
MAX_UPLOAD_BYTES = 150 * 1024 * 1024
MAX_JSON_BODY_BYTES = 64 * 1024
CLAP_TIMEOUT_SEC = max(0.0, float((os.environ.get("PHASENRAUM_CLAP_TIMEOUT_SEC") or "8.0").strip() or "8.0"))


def _log(job_id: str, msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[v3 {ts}] [{job_id}] {msg}", flush=True)


def _extract_clap_with_timeout(
    wavs: dict[str, str],
    prompts: list[str],
    top_k: int,
    timeout_sec: float,
) -> dict[str, list[tuple[str, float]]] | None:
    """Run Modal LAION-CLAP timbre extraction under a hard wall-clock timeout."""
    if timeout_sec <= 0.0 or not wavs:
        return None
    call_ref: list[Any] = []

    def _run() -> dict[str, list[tuple[str, float]]]:
        import modal

        scorer = modal.Cls.from_name("phasenraum-scorer", "NeuralScorer")()
        call = scorer.extract_clap_timbres.spawn(wavs, prompts, top_k)
        call_ref.append(call)
        return call.get(timeout=timeout_sec)

    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(_run)
    try:
        return fut.result(timeout=timeout_sec)
    except FutureTimeoutError:
        if call_ref:
            try:
                call_ref[0].cancel()
            except Exception:
                pass
        return None
    except Exception:
        return None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _discover_latest_v3_sampler_uri() -> str | None:
    env_uri = os.environ.get("PHASENRAUM_V3_SAMPLER_URI", "").strip()
    if env_uri:
        return env_uri
    if DEFAULT_V3_SAMPLER_URI:
        return DEFAULT_V3_SAMPLER_URI
    for ckpt_file in V3_CHECKPOINT_CANDIDATES:
        if not ckpt_file.exists():
            continue
        lines = [ln.strip() for ln in ckpt_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for ln in reversed(lines):
            try:
                rec = json.loads(ln)
                sp = rec.get("sampler_path")
                if isinstance(sp, str) and sp.startswith("tinker://") and not sp.endswith("/000000"):
                    return sp
            except Exception:
                continue
    return None


def _extract_thinking(msg: dict[str, Any]) -> str:
    content = msg.get("content", "")
    if isinstance(content, list):
        parts = [str(it.get("thinking", "")) for it in content if isinstance(it, dict) and it.get("type") == "thinking"]
        return "\n".join(p for p in parts if p).strip()
    return ""


def _png_data_url(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _auto_select_style(profile: V3SongProfile) -> str:
    """Choose the highest-affinity visual style from genre + LAION-CLAP timbre profile."""
    genre = profile.genre.lower()
    top_tags = {t[0] for sec in profile.timbre_tags.values() for t in sec[:3]}
    if "acid_303" in top_tags or "crisp_hihats" in top_tags or genre == "techno":
        return "volumetric_laser_haze" if profile.percussive_ratio >= 0.45 else "macro_fluid_mineral"
    if genre == "dnb" or "breakbeat_snare" in top_tags or "distorted_bass" in top_tags:
        return "lidar_topography_grid"
    if genre == "jazz" or "brass_horn" in top_tags or "electric_piano" in top_tags:
        return "analog_oscilloscope_crt"
    if genre == "ambient" or "ambient_pad" in top_tags or "silky_reverb" in top_tags:
        return "reaction_diffusion_bio"
    if genre == "orchestral" or "orchestral_strings" in top_tags or "acoustic_piano" in top_tags:
        return "brutalist_raymarch_arch"
    if genre == "hiphop" or "hiphop_boom_bap" in top_tags or "trap_808" in top_tags:
        return "macro_fluid_mineral"
    return "volumetric_laser_haze"


def _load_v3_demos(limit_per_genre: int = 3) -> list[dict[str, Any]]:
    if not V3_CORPUS_MANIFEST.exists():
        return []
    m = json.loads(V3_CORPUS_MANIFEST.read_text(encoding="utf-8"))
    by_genre: dict[str, list[dict[str, Any]]] = {}
    # Prefer unseen holdout tracks first so demos showcase true generalization!
    tracks = sorted(m.get("tracks", []), key=lambda t: (0 if t.get("split") == "holdout" else 1, t["song_id"]))
    for t in tracks:
        g = t.get("genre", "electronic")
        if len(by_genre.setdefault(g, [])) >= limit_per_genre:
            continue
        if not Path(t.get("audio_path", "")).exists() or not Path(t.get("profile_path", "")).exists():
            continue
        by_genre[g].append(
            {
                "song_id": t["song_id"],
                "title": t["title"],
                "artist": t.get("artist", "CC Artist"),
                "genre": g,
                "bpm": round(float(t.get("bpm", 124.0)), 1),
                "duration_sec": round(float(t.get("duration_sec", 180.0)), 1),
                "license": t.get("license", "CC-BY"),
                "split": "UNSEEN HOLDOUT" if t.get("split") == "holdout" else "CC CORPUS",
                "audio_path": t["audio_path"],
                "profile_path": t["profile_path"],
            }
        )
    out: list[dict[str, Any]] = []
    for g in sorted(by_genre):
        out.extend(by_genre[g])
    return out


class V3StudioEngine:
    """Thread-safe Tinker v3 RL client + analyzer + 2-pass ModernGL verifier & MP4 exporter."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        sampler_uri: str | None = None,
        effort: float = 0.5,
        max_retained_jobs: int = MAX_RETAINED_JOBS,
    ) -> None:
        self.model_name = model_name
        self.sampler_uri = sampler_uri or _discover_latest_v3_sampler_uri()
        self.effort = effort
        self.max_retained_jobs = max(1, int(max_retained_jobs))
        self._init_lock = threading.Lock()
        self._gl_lock = threading.Lock()
        self._jobs_lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._job_order: list[str] = []
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        self._tinker: Any = None
        self._renderer_obj: Any = None
        self._client: Any = None
        STUDIO_JOBS_ROOT.mkdir(parents=True, exist_ok=True)

    def tinker_available(self) -> bool:
        return bool(os.environ.get("TINKER_API_KEY"))

    def active_checkpoint_label(self) -> str:
        if self.sampler_uri:
            tail = self.sampler_uri.split("/")[-1]
            return f"Inkling-2-Mini v3 RL ({tail})"
        return "Inkling-2-Mini (base)"

    def _ensure_tinker(self) -> None:
        if self._client is not None:
            return
        with self._init_lock:
            if self._client is not None:
                return
            import tinker
            from tinker_cookbook import model_info
            from tinker_cookbook.renderers import get_renderer
            from tinker_cookbook.tokenizer_utils import get_tokenizer

            self._tinker = tinker
            self._renderer_obj = get_renderer(
                model_info.get_recommended_renderer_name(self.model_name),
                get_tokenizer(self.model_name),
            )
            sc = tinker.ServiceClient()
            coro = (
                sc.create_sampling_client_async(model_path=self.sampler_uri)
                if self.sampler_uri
                else sc.create_sampling_client_async(base_model=self.model_name)
            )
            self._client = asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=60.0)

    def _sample_sync(self, messages: list[dict[str, Any]], temperature: float = 0.65, max_tokens: int = 10240):
        self._ensure_tinker()
        try:
            prompt = self._renderer_obj.build_generation_prompt(messages, effort=self.effort)
        except TypeError:
            prompt = self._renderer_obj.build_generation_prompt(messages)
        params = self._tinker.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            stop=self._renderer_obj.get_stop_sequences(),
        )
        fut = asyncio.run_coroutine_threadsafe(
            asyncio.wait_for(
                self._client.sample_async(prompt=prompt, num_samples=1, sampling_params=params),
                timeout=180.0,
            ),
            self._loop,
        )
        resp = fut.result(timeout=185.0)
        seq = resp.sequences[0]
        msg, term = self._renderer_obj.parse_response(seq.tokens)
        return msg, term, len(seq.tokens)

    def _eval_v3_sandbox(self, prog: V3VisualProgram, profile: V3SongProfile, out_dir: Path) -> V3SandboxResult:
        with self._gl_lock:
            gl_r = V3MultiPassRenderer(width=384, height=216)
            try:
                return evaluate_v3_program_locally(prog, profile, out_dir=out_dir, renderer=gl_r)
            finally:
                gl_r.release()

    def register_job(self, job_id: str, data: dict[str, Any]) -> None:
        evicted: list[Path] = []
        with self._jobs_lock:
            if job_id not in self._jobs:
                self._job_order.append(job_id)
            self._jobs[job_id] = data
            while len(self._job_order) > self.max_retained_jobs:
                old_id = self._job_order.pop(0)
                old = self._jobs.pop(old_id, None)
                if old and old.get("job_dir"):
                    evicted.append(Path(old["job_dir"]))
        for p in evicted:
            shutil.rmtree(p, ignore_errors=True)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def export_job_mp4(self, job_id: str, width: int = 1280, height: int = 720, fps: int = 30) -> Path:
        job = self.get_job(job_id)
        if not job:
            raise KeyError(f"Unknown job_id: {job_id}")
        out_mp4 = Path(job["job_dir"]) / "phasenraum_v3_full.mp4"
        if out_mp4.exists() and out_mp4.stat().st_size > 10_000:
            return out_mp4
        prog = V3VisualProgram.model_validate(job["program"])
        prof = V3SongProfile.model_validate(job["profile"])
        with self._gl_lock:
            render_v3_full_song_mp4(prog, prof, out_mp4, width=width, height=height, fps=fps)
        return out_mp4

    def direct_song_stream(
        self,
        *,
        job_id: str,
        job_dir: Path,
        audio_path: Path,
        song_title: str,
        style_id: str,
        genre: str,
        mode: str,
        max_turns: int,
        cached_profile_path: Path | None,
        emit: Any,
    ) -> None:
        t0 = time.perf_counter()
        _log(job_id, f"start title={song_title!r} style={style_id} mode={mode} cached={bool(cached_profile_path)}")
        emit("stage", {"key": "analyze", "stage": "analyzing", "message": f"Analyzing audio & 3-panel score sheet for '{song_title}'..."})

        t_an0 = time.perf_counter()
        if cached_profile_path and cached_profile_path.exists():
            profile = V3SongProfile.model_validate_json(cached_profile_path.read_text(encoding="utf-8"))
        else:
            profile = analyze_v3_song(
                audio_path,
                out_dir=job_dir / "analysis",
                song_id=job_id,
                title=song_title,
                genre=genre or "electronic",
                fps=10.0,
            )
            # Best-effort Modal LAION-CLAP timbre extraction with strict wall-clock cap
            if CLAP_TIMEOUT_SEC > 0.0 and os.environ.get("MODAL_TOKEN_ID") and profile.representative_clips:
                emit(
                    "stage",
                    {
                        "key": "analyze",
                        "stage": "clap",
                        "message": f"Extracting LAION-CLAP timbres (Modal GPU, {CLAP_TIMEOUT_SEC:.0f}s cap)...",
                    },
                )
                wavs = {
                    k: base64.b64encode(Path(v).read_bytes()).decode("ascii")
                    for k, v in profile.representative_clips.items()
                    if Path(v).exists()
                }
                t_cl0 = time.perf_counter()
                tags = _extract_clap_with_timeout(wavs, V3_CLAP_TIMBRE_PROMPTS, 6, CLAP_TIMEOUT_SEC)
                if tags:
                    profile.timbre_tags = tags
                    _log(job_id, f"clap ok in {time.perf_counter() - t_cl0:.1f}s")
                else:
                    _log(job_id, f"clap skipped after {time.perf_counter() - t_cl0:.1f}s (cold/unavailable); using local acoustic profile")
                    emit(
                        "stage",
                        {
                            "key": "analyze",
                            "stage": "clap_fallback",
                            "message": "Modal GPU cold; continuing with local HPSS + Log-Mel acoustic profile...",
                        },
                    )
        # Persist profile.json inside job_dir so in-place style re-direct skips all re-analysis
        analysis_dir = job_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        (analysis_dir / "profile.json").write_text(profile.model_dump_json(), encoding="utf-8")
        analyze_ms = int((time.perf_counter() - t_an0) * 1000)

        resolved_style = _auto_select_style(profile) if style_id == "auto" else style_id
        if resolved_style not in V3_STYLES:
            resolved_style = "macro_fluid_mineral"
        spec = V3_STYLES[resolved_style]
        _log(job_id, f"analyzed in {analyze_ms}ms -> style={resolved_style} bpm={profile.bpm:.1f} ch={len(profile.chapters)}")

        # Pre-register audio + profile so player can bind audio and support instant style re-direct
        self.register_job(
            job_id,
            {
                "job_id": job_id,
                "job_dir": str(job_dir),
                "audio_path": str(audio_path),
                "title": profile.title,
                "genre": profile.genre,
                "style_id": resolved_style,
                "profile": profile.model_dump(),
                "program": None,
            },
        )

        slim_profile = {
            "title": profile.title,
            "artist": profile.artist,
            "genre": profile.genre,
            "duration_sec": profile.duration_sec,
            "bpm": profile.bpm,
            "fps": profile.fps,
            "chapters": [c.model_dump() for c in profile.chapters],
            "times": profile.times,
            "sub": profile.sub,
            "low_mid": profile.low_mid,
            "high_mid": profile.high_mid,
            "high": profile.high,
            "energy": profile.energy,
            "kick_env": profile.kick_env,
            "onset": profile.onset,
            "harmonic": profile.harmonic,
            "percussive": profile.percussive,
            "centroid": profile.centroid,
            "section_energy": profile.section_energy,
        }

        emit(
            "analysis",
            {
                "job_id": job_id,
                "analyze_ms": analyze_ms,
                "checkpoint": self.active_checkpoint_label(),
                "style_id": resolved_style,
                "style_name": spec.name,
                "style_split": spec.split,
                "is_zero_shot": resolved_style in V3_HOLDOUT_STYLE_IDS,
                "title": profile.title,
                "artist": profile.artist,
                "genre": profile.genre,
                "bpm": profile.bpm,
                "key_estimate": profile.key_estimate,
                "duration_sec": profile.duration_sec,
                "timbre_tags": profile.timbre_tags,
                "chapters": [c.model_dump() for c in profile.chapters],
                "profile": slim_profile,
                "score_sheet_url": _png_data_url(profile.score_sheet_png_path),
                "audio_url": f"/api/v3/jobs/{job_id}/audio",
            },
        )

        best_prog: V3VisualProgram | None = None
        best_res: V3SandboxResult | None = None

        if mode == "gold" or not self.tinker_available():
            emit("stage", {"key": "verify", "stage": "gold", "message": f"Synthesizing deterministic 2-pass baseline ({spec.name})..."})
            t_sb0 = time.perf_counter()
            best_prog = build_v3_gold_baseline(profile, resolved_style)
            best_res = self._eval_v3_sandbox(best_prog, profile, job_dir / "turn1")
            sb_ms = int((time.perf_counter() - t_sb0) * 1000)
            arc_u = _png_data_url(best_res.arc_sheet_png_path)
            mot_u = _png_data_url(best_res.motion_strip_png_path)
            diag_u = _png_data_url(best_res.diagnostic_png_path)
            emit(
                "turn",
                {
                    "turn": 1,
                    "ok": best_res.ok,
                    "thinking": f"Deterministic 2-pass reference program synthesized for {spec.name} ({profile.genre}, {profile.bpm:.1f} BPM).",
                    "tokens": 0,
                    "sample_ms": 0,
                    "micro_sync": best_res.telemetry.micro_sync_score if best_res.telemetry else 0.0,
                    "macro_arc": best_res.telemetry.macro_arc_score if best_res.telemetry else 0.0,
                    "arc_sheet_url": arc_u,
                    "motion_strip_url": mot_u,
                    "diagnostic_url": diag_u,
                    "program": best_prog.model_dump(),
                    "sandbox": {
                        "ok": best_res.ok,
                        "error": best_res.error,
                        "elapsed_ms": sb_ms,
                        "telemetry": best_res.telemetry.model_dump() if best_res.telemetry else None,
                        "arc_sheet_url": arc_u,
                        "motion_strip_url": mot_u,
                        "diagnostic_url": diag_u,
                    },
                },
            )
        else:
            sheet_bytes = (
                Path(profile.score_sheet_png_path).read_bytes()
                if profile.score_sheet_png_path and Path(profile.score_sheet_png_path).exists()
                else b""
            )
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": build_v3_system_prompt()},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": build_v3_turn1_prompt(profile, resolved_style)},
                        *([] if not sheet_bytes else [make_image_part_from_bytes(sheet_bytes)]),
                    ],
                },
            ]

            for turn in range(1, max_turns + 1):
                emit(
                    "stage",
                    {
                        "key": "think" if turn == 1 else "repair",
                        "stage": f"turn_{turn}",
                        "message": f"Turn 0{turn}/{max_turns}: {self.active_checkpoint_label()} live-coding {spec.name}...",
                    },
                )
                t_samp0 = time.perf_counter()
                _log(job_id, f"turn {turn}: sampling on Tinker ({resolved_style})")
                msg, term, n_toks = self._sample_sync(messages)
                sample_ms = int((time.perf_counter() - t_samp0) * 1000)
                _log(job_id, f"turn {turn}: sampled {n_toks} tok in {sample_ms}ms")
                thinking = _extract_thinking(msg)
                raw_text = extract_assistant_text(msg)
                emit(
                    "thought",
                    {
                        "turn": turn,
                        "thinking": thinking[:6000] if thinking else "",
                        "tokens": n_toks,
                        "sample_ms": sample_ms,
                    },
                )
                messages.append(msg)

                prog, parse_err = parse_v3_program_from_text(raw_text)
                t_sb0 = time.perf_counter()
                if prog is None:
                    s_res = V3SandboxResult(ok=False, error=parse_err or "JSON parse failed")
                else:
                    ast_g = check_v3_ast_gate(prog, profile)
                    if not ast_g.passed:
                        s_res = V3SandboxResult(ok=False, error="; ".join(ast_g.errors[:3]) or "AST gate failed", ast_gate=ast_g)
                    else:
                        emit(
                            "stage",
                            {
                                "key": "verify" if turn == 1 else "repair",
                                "stage": f"verify_{turn}",
                                "message": f"Turn 0{turn}: Hardware 2-pass ModernGL GPU verification...",
                            },
                        )
                        s_res = self._eval_v3_sandbox(prog, profile, job_dir / f"turn{turn}")
                        if s_res.ast_gate is None:
                            s_res.ast_gate = ast_g
                sb_ms = int((time.perf_counter() - t_sb0) * 1000)
                _log(job_id, f"turn {turn}: sandbox ok={s_res.ok} in {sb_ms}ms err={s_res.error or 'none'}")

                if s_res.ok and prog is not None:
                    best_prog = prog
                    best_res = s_res

                arc_u = _png_data_url(s_res.arc_sheet_png_path)
                mot_u = _png_data_url(s_res.motion_strip_png_path)
                diag_u = _png_data_url(s_res.diagnostic_png_path)

                emit(
                    "turn",
                    {
                        "turn": turn,
                        "ok": s_res.ok,
                        "error": s_res.error,
                        "parse_error": parse_err,
                        "thinking": thinking[:6000] if thinking else "",
                        "tokens": n_toks,
                        "sample_ms": sample_ms,
                        "micro_sync": s_res.telemetry.micro_sync_score if s_res.telemetry else 0.0,
                        "macro_arc": s_res.telemetry.macro_arc_score if s_res.telemetry else 0.0,
                        "continuity": s_res.telemetry.continuity_score if s_res.telemetry else 0.0,
                        "param_edit": s_res.telemetry.param_edit_score if s_res.telemetry else 0.0,
                        "arc_sheet_url": arc_u,
                        "motion_strip_url": mot_u,
                        "diagnostic_url": diag_u,
                        "program": prog.model_dump() if prog else None,
                        "sandbox": {
                            "ok": s_res.ok,
                            "error": s_res.error,
                            "elapsed_ms": sb_ms,
                            "telemetry": s_res.telemetry.model_dump() if s_res.telemetry else None,
                            "arc_sheet_url": arc_u,
                            "motion_strip_url": mot_u,
                            "diagnostic_url": diag_u,
                        },
                    },
                )

                if turn < max_turns:
                    t2_parts: list[dict[str, Any]] = [
                        {"type": "text", "text": build_v3_turn2_prompt(resolved_style, s_res, None, None)}
                    ]
                    if s_res.ok:
                        for lbl, pth in (
                            ("Your Turn-1 6-Chapter Arc:", s_res.arc_sheet_png_path),
                            ("Your Turn-1 4x2 Beat-Locked Drop Motion Strip:", s_res.motion_strip_png_path),
                            ("Your Turn-1 Diagnostics:", s_res.diagnostic_png_path),
                        ):
                            if pth and Path(pth).exists():
                                t2_parts.append({"type": "text", "text": lbl})
                                t2_parts.append(make_image_part_from_bytes(Path(pth).read_bytes()))
                    messages.append({"role": "user", "content": t2_parts})

        if best_prog is None:
            emit("stage", {"key": "ready", "stage": "fallback", "message": "Model turns failed hard gate; using verified deterministic baseline."})
            best_prog = build_v3_gold_baseline(profile, resolved_style)
            best_res = self._eval_v3_sandbox(best_prog, profile, job_dir / "fallback")

        # Register final verified program for audio streaming + MP4 export
        self.register_job(
            job_id,
            {
                "job_id": job_id,
                "job_dir": str(job_dir),
                "audio_path": str(audio_path),
                "title": profile.title,
                "genre": profile.genre,
                "style_id": resolved_style,
                "profile": profile.model_dump(),
                "program": best_prog.model_dump(),
            },
        )
        _log(job_id, f"done in {time.perf_counter() - t0:.2f}s style={resolved_style}")
        emit(
            "done",
            {
                "job_id": job_id,
                "title": profile.title,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "style_id": resolved_style,
                "style_name": spec.name,
                "model_label": self.active_checkpoint_label() if mode != "gold" else "Deterministic Gold Baseline",
                "audio_url": f"/api/v3/jobs/{job_id}/audio",
                "export_mp4_url": f"/api/v3/jobs/{job_id}/export-mp4",
                "can_export_mp4": True,
                "profile": slim_profile,
                "program": best_prog.model_dump(),
                "telemetry": best_res.telemetry.model_dump() if (best_res and best_res.telemetry) else None,
            },
        )


def make_v3_handler(engine: V3StudioEngine) -> type[BaseHTTPRequestHandler]:
    demos = _load_v3_demos(limit_per_genre=3)
    demo_by_id = {d["song_id"]: d for d in demos}
    stdlib_text = STDLIB_PATH.read_text(encoding="utf-8")

    class V3Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _serve_range_file(self, path: Path, fallback_mime: str = "audio/mpeg") -> None:
            if not path.exists():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            size = path.stat().st_size
            mime = mimetypes.guess_type(str(path))[0] or fallback_mime
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes=") and size > 0:
                spec = rng.replace("bytes=", "").split(",")[0].strip()
                start_s, _, end_s = spec.partition("-")
                try:
                    start = int(start_s) if start_s else 0
                    end = int(end_s) if end_s else size - 1
                except ValueError:
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    return
                start = max(0, min(start, size - 1))
                end = max(start, min(end, size - 1))
                length = end - start + 1
                with path.open("rb") as f:
                    f.seek(start)
                    data = f.read(length)
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", mime)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                data = path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/v3", "/v3.html"):
                html_p = PLAYER_DIR / "v3.html"
                raw = html_p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path in ("/healthz", "/api/v3/health"):
                self._send_json(
                    {
                        "ok": True,
                        "engine": "phasenraum_v3_2pass",
                        "tinker_enabled": engine.tinker_available(),
                        "model_label": engine.active_checkpoint_label(),
                        "sampler_uri": engine.sampler_uri,
                        "styles_count": len(V3_ALL_STYLE_IDS),
                    }
                )
                return
            if path == "/api/v3/styles":
                self._send_json(
                    {
                        "styles": [
                            {
                                "id": V3_STYLES[s].id,
                                "name": V3_STYLES[s].name,
                                "split": V3_STYLES[s].split,
                                "is_zero_shot": s in V3_HOLDOUT_STYLE_IDS,
                                "brief": V3_STYLES[s].director_brief,
                                "recommended_genres": list(V3_STYLES[s].recommended_genres),
                            }
                            for s in V3_ALL_STYLE_IDS
                        ]
                    }
                )
                return
            if path == "/api/v3/demos":
                self._send_json(
                    {
                        "demos": [
                            {k: v for k, v in d.items() if k not in ("audio_path", "profile_path")}
                            for d in demos
                        ]
                    }
                )
                return
            if path == "/api/v3/stdlib.glsl":
                raw = stdlib_text.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path.startswith("/api/v3/demo-audio/"):
                sid = path.split("/")[-1]
                if not SAFE_ID_RE.fullmatch(sid) or sid not in demo_by_id:
                    self.send_error(404)
                    return
                self._serve_range_file(Path(demo_by_id[sid]["audio_path"]))
                return
            if path.startswith("/api/v3/jobs/") and path.endswith("/audio"):
                parts = path.split("/")
                jid = parts[4] if len(parts) >= 6 else ""
                job = engine.get_job(jid) if SAFE_ID_RE.fullmatch(jid) else None
                if not job:
                    self.send_error(404)
                    return
                self._serve_range_file(Path(job["audio_path"]))
                return
            if path.startswith("/api/v3/jobs/") and path.endswith("/video.mp4"):
                parts = path.split("/")
                jid = parts[4] if len(parts) >= 6 else ""
                job = engine.get_job(jid) if SAFE_ID_RE.fullmatch(jid) else None
                if not job:
                    self.send_error(404)
                    return
                self._serve_range_file(Path(job["job_dir"]) / "phasenraum_v3_full.mp4", fallback_mime="video/mp4")
                return
            self.send_error(404)

        def _stream_direct_sse(
            self,
            *,
            job_id: str,
            job_dir: Path,
            audio_path: Path,
            song_title: str,
            style_id: str,
            genre: str,
            mode: str,
            max_turns: int,
            cached_profile: Path | None,
        ) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            def emit(event: str, data: dict[str, Any]) -> None:
                chunk = f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()

            try:
                engine.direct_song_stream(
                    job_id=job_id,
                    job_dir=job_dir,
                    audio_path=audio_path,
                    song_title=song_title,
                    style_id=style_id,
                    genre=genre,
                    mode=mode,
                    max_turns=max_turns,
                    cached_profile_path=cached_profile,
                    emit=emit,
                )
            except BrokenPipeError:
                pass
            except Exception as exc:
                try:
                    emit("error", {"message": str(exc)})
                except Exception:
                    pass

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path.startswith("/api/v3/jobs/") and path.endswith("/export-mp4"):
                parts = path.split("/")
                jid = parts[4] if len(parts) >= 6 else ""
                if not SAFE_ID_RE.fullmatch(jid) or not engine.get_job(jid):
                    self._send_json({"error": "Unknown job_id"}, status=404)
                    return
                try:
                    mp4 = engine.export_job_mp4(jid)
                    self._send_json({"ok": True, "video_url": f"/api/v3/jobs/{jid}/video.mp4", "bytes": mp4.stat().st_size})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return

            if path.startswith("/api/v3/jobs/") and path.endswith("/redirect"):
                parts = path.split("/")
                src_jid = parts[4] if len(parts) >= 6 else ""
                src_job = engine.get_job(src_jid) if SAFE_ID_RE.fullmatch(src_jid) else None
                if not src_job or not src_job.get("profile"):
                    self._send_json({"error": "Unknown or unanalyzed job_id"}, status=404)
                    return
                src_audio = Path(src_job["audio_path"])
                if not src_audio.exists():
                    self._send_json({"error": "Source audio no longer exists"}, status=404)
                    return
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send_json({"error": "Invalid Content-Length"}, status=400)
                    return
                if length <= 0 or length > MAX_JSON_BODY_BYTES:
                    self._send_json({"error": "Invalid Content-Length"}, status=400)
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except Exception:
                    self._send_json({"error": "Malformed JSON body"}, status=400)
                    return
                style_id = str(body.get("style_id", "auto")).strip()
                if style_id != "auto" and style_id not in V3_STYLES:
                    self._send_json({"error": f"Unknown style_id: {style_id}"}, status=400)
                    return
                mode = str(body.get("mode", "model")).strip()[:16] or "model"
                try:
                    max_turns = max(1, min(2, int(body.get("max_turns", 2))))
                except (TypeError, ValueError):
                    max_turns = 2

                new_job_id = f"v3_{uuid.uuid4().hex[:12]}"
                new_job_dir = STUDIO_JOBS_ROOT / new_job_id
                new_analysis_dir = new_job_dir / "analysis"
                new_analysis_dir.mkdir(parents=True, exist_ok=True)
                try:
                    new_audio = new_job_dir / src_audio.name
                    shutil.copy2(src_audio, new_audio)
                    prof = V3SongProfile.model_validate(src_job["profile"])
                    prof.song_id = new_job_id
                    prof.audio_path = str(new_audio)
                    if prof.score_sheet_png_path and Path(prof.score_sheet_png_path).exists():
                        dst_sheet = new_analysis_dir / Path(prof.score_sheet_png_path).name
                        shutil.copy2(Path(prof.score_sheet_png_path), dst_sheet)
                        prof.score_sheet_png_path = str(dst_sheet)
                    cached_profile = new_analysis_dir / "profile.json"
                    cached_profile.write_text(prof.model_dump_json(), encoding="utf-8")
                except Exception as exc:
                    shutil.rmtree(new_job_dir, ignore_errors=True)
                    self._send_json({"error": f"Failed to clone job for style redirect: {exc}"}, status=500)
                    return

                self._stream_direct_sse(
                    job_id=new_job_id,
                    job_dir=new_job_dir,
                    audio_path=new_audio,
                    song_title=prof.title,
                    style_id=style_id,
                    genre=prof.genre,
                    mode=mode,
                    max_turns=max_turns,
                    cached_profile=cached_profile,
                )
                return

            if path != "/api/v3/upload-and-direct":
                self.send_error(404)
                return

            ctype = self.headers.get("Content-Type") or ""
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json({"error": "Invalid Content-Length"}, status=400)
                return
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                self._send_json({"error": "Invalid Content-Length"}, status=400)
                return

            job_id = f"v3_{uuid.uuid4().hex[:12]}"
            job_dir = STUDIO_JOBS_ROOT / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            cached_profile: Path | None = None

            if "application/json" in ctype:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                sid = str(body.get("demo_song_id", ""))
                d = demo_by_id.get(sid)
                if not d:
                    shutil.rmtree(job_dir, ignore_errors=True)
                    self._send_json({"error": f"Unknown demo_song_id: {sid}"}, status=404)
                    return
                audio_path = Path(d["audio_path"])
                song_title = str(d["title"])
                genre = str(d.get("genre", "electronic"))
                style_id = str(body.get("style_id", "auto"))
                mode = str(body.get("mode", "model"))
                try:
                    max_turns = max(1, min(2, int(body.get("max_turns", 2))))
                except (TypeError, ValueError):
                    max_turns = 2
                cached_profile = Path(d["profile_path"])
            else:
                raw_name = unquote(self.headers.get("X-Song-Filename") or "uploaded_track.mp3")
                clean_name = Path(raw_name).name
                ext = Path(clean_name).suffix.lower()
                if ext not in ALLOWED_AUDIO_EXTS:
                    ext = ".mp3"
                audio_path = job_dir / f"upload{ext}"
                rem = length
                with audio_path.open("wb") as f:
                    while rem > 0:
                        chunk = self.rfile.read(min(131072, rem))
                        if not chunk:
                            break
                        f.write(chunk)
                        rem -= len(chunk)
                song_title = Path(clean_name).stem.replace("_", " ").replace("-", " ").strip()[:80] or "Uploaded Track"
                genre = unquote(self.headers.get("X-Song-Genre") or "electronic")[:32]
                style_id = unquote(self.headers.get("X-Style-Id") or "auto")[:64]
                mode = unquote(self.headers.get("X-Direct-Mode") or "model")[:16]
                try:
                    max_turns = max(1, min(2, int(self.headers.get("X-Max-Turns") or "2")))
                except ValueError:
                    max_turns = 2

            self._stream_direct_sse(
                job_id=job_id,
                job_dir=job_dir,
                audio_path=audio_path,
                song_title=song_title,
                style_id=style_id,
                genre=genre,
                mode=mode,
                max_turns=max_turns,
                cached_profile=cached_profile,
            )

    return V3Handler


def main() -> None:
    load_project_env()
    ap = argparse.ArgumentParser(description="PHASENRAUM v3 Multi-Style 2-Pass WebGL2 Live Studio")
    ap.add_argument("--host", default=os.environ.get("HOST") or "127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT") or "8083"))
    ap.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    ap.add_argument("--sampler-uri", default=None)
    ap.add_argument("--effort", type=float, default=0.5)
    args = ap.parse_args()

    engine = V3StudioEngine(model_name=args.model_name, sampler_uri=args.sampler_uri, effort=args.effort)
    server = ThreadingHTTPServer((args.host, args.port), make_v3_handler(engine))

    def _sigterm(_s: int, _f: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sigterm)
    print(f"PHASENRAUM v3 2-Pass Multi-Style Studio running at http://{args.host}:{args.port}", flush=True)
    print(f"  Active Policy : {engine.active_checkpoint_label()}", flush=True)
    print(f"  Sampler URI   : {engine.sampler_uri or '(base / local gold)'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
