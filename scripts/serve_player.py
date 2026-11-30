#!/usr/bin/env python3
"""PHASENRAUM v2 Full-Song MP3-to-Macro-Fluid Live-Coding Studio Server.

Serves `player/` on localhost AND provides:
- `POST /api/v2/upload-and-direct`: Upload any full-length techno MP3/WAV/OGG/M4A/FLAC (or pick a demo song)
  -> decodes + analyzes the entire song's chapters/BPM/HPSS/Mel spectrogram
  -> streams live SSE events (`stage`, `analysis`, `thought`, `turn`, `done`) from the trained
     PHASENRAUM v2 Tinker RL checkpoint (`thinkingmachines/Inkling-2-Mini`, LoRA rank=32, effort=0.7)
  -> executes Turn-1 synthesis + hardware ModernGL 6-chapter verification + Turn-2 visual self-repair
  -> hot-loads the live-coded `SongVisualProgram` directly into the full-bleed WebGL2 canvas.
- `GET /api/v2/jobs/<job_id>/audio`: HTTP 206 Byte-Range audio stream for instant seeking across the song.
- `POST /api/v2/jobs/<job_id>/export-mp4`: Hardware ModernGL 1280x720@30fps full-song MP4 video export
  muxed with the original uploaded song audio (`GET /api/v2/jobs/<job_id>/video.mp4`).
- `GET /api/v2/demo-audio/<song_id>`: HTTP 206 Byte-Range audio stream for built-in CC techno demo tracks.
- `GET /api/v2/health` & `GET /api/v2/demos`: Studio status, active checkpoint, and demo catalog.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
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
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from phasenraum.tinker_utils import extract_assistant_text, make_image_part
from phasenraum.tracking import load_project_env
from phasenraum.v2.audio_analyzer import analyze_full_song
from phasenraum.v2.gold_programs import build_gold_macro_fluid_program
from phasenraum.v2.prompts import V2_SYSTEM_PROMPT, build_v2_turn1_prompt, build_v2_turn2_prompt
from phasenraum.v2.renderer import (
    V2MacroFluidRenderer,
    evaluate_v2_program_locally,
    render_full_song_mp4,
)
from phasenraum.v2.schema import (
    SongAudioProfile,
    SongVisualProgram,
    V2SandboxResult,
    parse_v2_program_from_text,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAYER_DIR = REPO_ROOT / "player"
V2_DATA_ROOT = REPO_ROOT / "data" / "v2_dataset"
V2_MANIFEST_PATH = V2_DATA_ROOT / "manifest.json"
V2_BUNDLED_REF_SHEET_PATH = REPO_ROOT / "phasenraum" / "v2" / "assets" / "macro_fluid_ref_sheet.png"
V2_REF_SHEET_PATH = (
    V2_DATA_ROOT / "macro_fluid_ref_sheet.png"
    if (V2_DATA_ROOT / "macro_fluid_ref_sheet.png").exists()
    else V2_BUNDLED_REF_SHEET_PATH
)
_JOBS_DIR_ENV = (os.environ.get("PHASENRAUM_STUDIO_JOBS_DIR") or "").strip()
STUDIO_JOBS_ROOT = Path(
    _JOBS_DIR_ENV if _JOBS_DIR_ENV else str(Path(tempfile.gettempdir()) / "phasenraum_v2_studio_jobs")
)
MAX_RETAINED_JOBS = max(1, int((os.environ.get("PHASENRAUM_STUDIO_MAX_JOBS") or "12").strip() or "12"))

DEFAULT_MODEL_NAME = "thinkingmachines/Inkling-2-Mini"
# Best verified multi-objective holdout checkpoint (8-ep holdout: total=0.5801, micro_sync=0.5075,
# macro_arc=0.8525, gate=1.00; single-song peak aes=0.755, beats gold 2-0 on unseen tracks).
DEFAULT_V2_SAMPLER_URI = "tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020"
V2_CHECKPOINT_CANDIDATES = (
    REPO_ROOT / "artifacts" / "v2_macro_fluid_rl_r2" / "checkpoints.jsonl",
    REPO_ROOT / "artifacts" / "v2_macro_fluid_rl" / "checkpoints.jsonl",
)

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ALLOWED_AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".webm"}
MAX_UPLOAD_BYTES = 150 * 1024 * 1024  # 150 MB (supports full-length uncompressed WAV/FLAC masters)


def _discover_latest_v2_sampler_uri() -> str | None:
    """Resolve active trained v2 RL sampler checkpoint (env override -> verified best -> checkpoints.jsonl)."""
    env_uri = os.environ.get("PHASENRAUM_V2_SAMPLER_URI", "").strip()
    if env_uri:
        return env_uri
    if DEFAULT_V2_SAMPLER_URI:
        return DEFAULT_V2_SAMPLER_URI
    for ckpt_file in V2_CHECKPOINT_CANDIDATES:
        if not ckpt_file.exists():
            continue
        lines = [ln.strip() for ln in ckpt_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for ln in reversed(lines):
            try:
                rec = json.loads(ln)
                sp = rec.get("sampler_path")
                if isinstance(sp, str) and sp.startswith("tinker://"):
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


def _load_demo_catalog() -> list[dict[str, Any]]:
    if not V2_MANIFEST_PATH.exists():
        return []
    m = json.loads(V2_MANIFEST_PATH.read_text(encoding="utf-8"))
    out = []
    for split_key, badge in (("holdout_songs", "UNSEEN HOLDOUT"), ("train_songs", "CC DATASET")):
        for s in m.get(split_key, []):
            out.append(
                {
                    "song_id": s["song_id"],
                    "title": s["title"],
                    "artist": s.get("artist", "CC Netlabel"),
                    "bpm": round(float(s.get("bpm", 128.0)), 1),
                    "duration_sec": round(float(s.get("duration_sec", 180.0)), 1),
                    "chapters": len(s.get("chapter_roles", [])),
                    "split": badge,
                    "audio_path": s["audio_path"],
                    "profile_path": s["profile_path"],
                }
            )
    return out


class V2StudioEngine:
    """Thread-safe Tinker v2 RL client + full-song analyzer + hardware ModernGL verifier/MP4 exporter."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        sampler_uri: str | None = None,
        effort: float = 0.7,
        max_retained_jobs: int = MAX_RETAINED_JOBS,
    ) -> None:
        self.model_name = model_name
        self.sampler_uri = sampler_uri or _discover_latest_v2_sampler_uri()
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
            return f"Inkling-2-Mini v2 RL ({tail})"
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

    def _sample_sync(self, messages: list[dict[str, Any]], temperature: float = 0.65, max_tokens: int = 8192):
        self._ensure_tinker()
        prompt = self._renderer_obj.build_generation_prompt(messages, effort=self.effort)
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

    def _eval_v2_sandbox(self, prog: SongVisualProgram, profile: SongAudioProfile, out_dir: Path) -> V2SandboxResult:
        with self._gl_lock:
            gl_r = V2MacroFluidRenderer(width=384, height=216)
            try:
                return evaluate_v2_program_locally(prog, profile, out_dir=out_dir, renderer=gl_r)
            finally:
                gl_r.release()

    def register_job(self, job_id: str, data: dict[str, Any]) -> None:
        evicted_dirs: list[Path] = []
        with self._jobs_lock:
            if job_id not in self._jobs:
                self._job_order.append(job_id)
            self._jobs[job_id] = data
            while len(self._job_order) > self.max_retained_jobs:
                old_id = self._job_order.pop(0)
                old_job = self._jobs.pop(old_id, None)
                if old_job and old_job.get("job_dir"):
                    evicted_dirs.append(Path(old_job["job_dir"]))
        root_resolved = STUDIO_JOBS_ROOT.resolve()
        for old_dir in evicted_dirs:
            try:
                resolved = old_dir.resolve()
                if resolved != root_resolved and root_resolved in resolved.parents:
                    shutil.rmtree(resolved, ignore_errors=True)
            except Exception:
                pass

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        if not SAFE_ID_RE.fullmatch(job_id):
            return None
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def direct_song_stream(
        self,
        *,
        job_id: str,
        job_dir: Path,
        audio_path: Path,
        song_title: str,
        custom_note: str,
        max_turns: int,
        cached_profile_path: Path | None,
        emit,
    ) -> None:
        # Stage 1: Full-Song Acoustic Deconstruction
        emit(
            "stage",
            {
                "step": 1,
                "key": "analyze",
                "job_id": job_id,
                "message": f"Listening to full track '{song_title}': HPSS separation, beat grid, Mel spectrogram & chapters...",
            },
        )
        t_an0 = time.perf_counter()
        if cached_profile_path is not None and cached_profile_path.exists():
            profile = SongAudioProfile.model_validate_json(cached_profile_path.read_text(encoding="utf-8"))
        else:
            profile = analyze_full_song(
                audio_path,
                out_dir=job_dir / "analysis",
                song_id=job_id,
                title=song_title,
                export_slices=False,
                max_duration_sec=540.0,
            )
        analyze_ms = round((time.perf_counter() - t_an0) * 1000.0, 1)

        audio_url = f"/api/v2/jobs/{job_id}/audio"
        self.register_job(
            job_id,
            {
                "job_id": job_id,
                "job_dir": str(job_dir),
                "audio_path": str(audio_path),
                "profile": profile,
                "program": None,
                "mp4_path": None,
            },
        )

        # Immediately ship full timeline profile + score sheet to browser so audio & timeline are ready
        emit(
            "analysis",
            {
                "job_id": job_id,
                "analyze_ms": analyze_ms,
                "audio_url": audio_url,
                "score_sheet_data_url": _png_data_url(profile.score_sheet_png_path),
                "profile": profile.model_dump(exclude={"audio_path", "score_sheet_png_path", "representative_clips"}),
                "checkpoint": self.active_checkpoint_label(),
                "sampler_uri": self.sampler_uri,
            },
        )

        # If Tinker API key is absent, smoothly fall back to verified Gold Macro-Fluid synthesizer
        if not self.tinker_available():
            emit(
                "stage",
                {
                    "step": 2,
                    "key": "think",
                    "message": "TINKER_API_KEY not set — synthesizing verified local Macro-Fluid director story...",
                },
            )
            gold_prog = build_gold_macro_fluid_program(profile, kernel_name="innerbloom_arc")
            sres = self._eval_v2_sandbox(gold_prog, profile, job_dir / "turn_1")
            with self._jobs_lock:
                self._jobs[job_id]["program"] = gold_prog
            emit(
                "turn",
                {
                    "turn": 1,
                    "thinking": "Local deterministic macro-fluid choreography aligned to detected song chapters.",
                    "program": gold_prog.model_dump(),
                    "sandbox": {
                        "ok": sres.ok,
                        "error": sres.error,
                        "diagnostics_text": sres.diagnostics_text,
                        "telemetry": sres.telemetry.model_dump() if sres.telemetry else None,
                        "arc_sheet_data_url": _png_data_url(sres.arc_sheet_png_path),
                        "diagnostic_data_url": _png_data_url(sres.diagnostic_png_path),
                    },
                },
            )
            emit("done", {"ok": True, "job_id": job_id, "title": gold_prog.meta.title, "can_export_mp4": True})
            return

        # Build multimodal Turn-1 observation (Score Sheet + Macro-Fluid Reference Sheet)
        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": build_v2_turn1_prompt(profile, custom_note=custom_note)}
        ]
        if profile.score_sheet_png_path and Path(profile.score_sheet_png_path).exists():
            user_content.append(make_image_part(profile.score_sheet_png_path))
        if V2_REF_SHEET_PATH.exists():
            user_content.append(make_image_part(V2_REF_SHEET_PATH))

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": V2_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        best_valid_prog: SongVisualProgram | None = None
        turn1_failed = False
        max_turns = 2 if max_turns >= 2 else 1

        for turn in range(1, max_turns + 1):
            emit(
                "stage",
                {
                    "step": 2 if turn == 1 else 4,
                    "key": "think" if turn == 1 else "repair",
                    "turn": turn,
                    "message": (
                        f"Turn {turn}: {self.active_checkpoint_label()} inspecting full-song spectrogram & live-coding macro-fluid story..."
                        if turn == 1
                        else (
                            f"Turn {turn}: Self-repairing Turn-1 AST/compile error and re-verifying on GPU..."
                            if turn1_failed
                            else f"Turn {turn}: Model visually inspecting its 6-chapter film + sync plot and refining..."
                        )
                    ),
                },
            )
            t0 = time.perf_counter()
            try:
                msg, term, n_toks = self._sample_sync(messages)
            except Exception as exc:
                emit("error", {"message": f"Turn {turn} Tinker sampling failed: {exc}"})
                return
            sample_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            thinking = _extract_thinking(msg)
            raw_text = extract_assistant_text(msg)
            emit(
                "thought",
                {
                    "turn": turn,
                    "thinking": thinking,
                    "tokens": n_toks,
                    "sample_ms": sample_ms,
                    "termination": str(term),
                },
            )

            prog, parse_err = parse_v2_program_from_text(raw_text)
            sres: V2SandboxResult | None = None
            sb_summary: dict[str, Any] = {"ok": False, "error": parse_err}

            if prog is not None:
                emit(
                    "stage",
                    {
                        "step": 3 if turn == 1 else 5,
                        "key": "verify",
                        "turn": turn,
                        "message": f"Turn {turn}: Compiling live-coded GLSL on GPU & verifying 6-chapter arc + beat sync...",
                    },
                )
                sres = self._eval_v2_sandbox(prog, profile, job_dir / f"turn_{turn}")
                sb_summary = {
                    "ok": bool(sres.ok),
                    "error": sres.error,
                    "elapsed_ms": sres.elapsed_ms,
                    "diagnostics_text": sres.diagnostics_text,
                    "telemetry": sres.telemetry.model_dump() if sres.telemetry else None,
                    "arc_sheet_data_url": _png_data_url(sres.arc_sheet_png_path),
                    "diagnostic_data_url": _png_data_url(sres.diagnostic_png_path),
                }
                if sres.ok:
                    best_valid_prog = prog
                    with self._jobs_lock:
                        self._jobs[job_id]["program"] = prog

            if turn == 1 and not sb_summary.get("ok"):
                turn1_failed = True

            emit(
                "turn",
                {
                    "turn": turn,
                    "thinking": thinking,
                    "tokens": n_toks,
                    "sample_ms": sample_ms,
                    "program": prog.model_dump() if prog is not None else None,
                    "parse_error": parse_err,
                    "sandbox": sb_summary,
                    "repaired_from_turn1_error": bool(turn == 2 and turn1_failed and sb_summary.get("ok")),
                },
            )

            if turn < max_turns:
                messages.append({"role": "assistant", "content": msg.get("content", raw_text)})
                fb_txt = (
                    build_v2_turn2_prompt(sres, turn1_error=sres.error if not sres.ok else None)
                    if sres is not None
                    else build_v2_turn2_prompt(V2SandboxResult(ok=False, error=parse_err), turn1_error=parse_err)
                )
                fb_parts: list[dict[str, Any]] = [{"type": "text", "text": fb_txt}]
                if sres is not None and sres.arc_sheet_png_path and Path(sres.arc_sheet_png_path).exists():
                    fb_parts.append(make_image_part(sres.arc_sheet_png_path))
                if sres is not None and sres.diagnostic_png_path and Path(sres.diagnostic_png_path).exists():
                    fb_parts.append(make_image_part(sres.diagnostic_png_path))
                messages.append({"role": "user", "content": fb_parts})

        # Safety net: if both turns somehow failed compile, never leave user empty-handed
        if best_valid_prog is None:
            fallback = build_gold_macro_fluid_program(profile, kernel_name="innerbloom_arc")
            with self._jobs_lock:
                self._jobs[job_id]["program"] = fallback
            emit(
                "turn",
                {
                    "turn": max_turns + 1,
                    "thinking": "Fallback safety net engaged after compile rejection.",
                    "program": fallback.model_dump(),
                    "sandbox": {"ok": True, "diagnostics_text": "Verified macro-fluid safety fallback active."},
                },
            )
            best_valid_prog = fallback

        emit(
            "done",
            {
                "ok": True,
                "job_id": job_id,
                "title": best_valid_prog.meta.title,
                "can_export_mp4": True,
            },
        )

    def export_job_mp4(
        self,
        job_id: str,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        max_duration_sec: float | None = None,
    ) -> Path:
        job = self.get_job(job_id)
        if not job or not job.get("program"):
            raise ValueError("No verified visual program found for this job")
        width = max(320, min(1920, int(width)))
        height = max(180, min(1080, int(height)))
        fps = max(10, min(60, int(fps)))
        if max_duration_sec is not None:
            max_duration_sec = max(1.0, min(600.0, float(max_duration_sec)))
        out_mp4 = Path(job["job_dir"]) / f"{job_id}_phasenraum_v2.mp4"
        with self._gl_lock:
            render_full_song_mp4(
                job["program"],
                job["profile"],
                out_mp4,
                width=width,
                height=height,
                fps=fps,
                max_duration_sec=max_duration_sec,
            )
        with self._jobs_lock:
            self._jobs[job_id]["mp4_path"] = str(out_mp4)
        return out_mp4


def make_handler(engine: V2StudioEngine):
    demos = _load_demo_catalog()
    demo_by_id = {d["song_id"]: d for d in demos}

    class StudioHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(PLAYER_DIR), **kwargs)

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            super().end_headers()

        def log_message(self, format: str, *args) -> None:
            if args and "/favicon.ico" in str(args[0]):
                return
            super().log_message(format, *args)

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _serve_file_with_ranges(self, file_path: Path, download_name: str | None = None) -> None:
            if not file_path.exists():
                self._send_json({"error": "File not found"}, status=404)
                return
            size = file_path.stat().st_size
            ctype, _ = mimetypes.guess_type(str(file_path))
            ctype = ctype or "application/octet-stream"
            range_hdr = self.headers.get("Range")
            start = 0
            end = max(0, size - 1)
            status = 200
            if size == 0:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr[6:].split(",")[0].strip()
                a, sep, b = spec.partition("-")
                if sep:
                    try:
                        if a == "" and b != "":
                            suffix = int(b)
                            if suffix <= 0:
                                raise ValueError("Invalid suffix range")
                            start = max(0, size - suffix)
                            end = size - 1
                        else:
                            start = int(a) if a else 0
                            end = int(b) if b else (size - 1)
                            if start < 0 or start >= size or end < start:
                                raise ValueError("Out of bounds range")
                            end = min(size - 1, end)
                        status = 206
                    except ValueError:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return

            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()
            with file_path.open("rb") as f:
                f.seek(start)
                rem = length
                while rem > 0:
                    chunk = f.read(min(131072, rem))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except BrokenPipeError:
                        return
                    rem -= len(chunk)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return

            if path == "/api/v2/demos":
                self._send_json(
                    {
                        "ok": True,
                        "demos": [
                            {k: v for k, v in d.items() if k not in ("audio_path", "profile_path")}
                            for d in demos
                        ],
                    }
                )
                return

            if path == "/healthz":
                self._send_json(
                    {
                        "ok": True,
                        "version": "v2",
                        "release": "2.0.0",
                        "live_tinker": engine.tinker_available(),
                    }
                )
                return

            if path == "/api/v2/health":
                self._send_json(
                    {
                        "ok": True,
                        "version": "v2",
                        "release": "2.0.0",
                        "live_tinker": engine.tinker_available(),
                        "model": engine.model_name,
                        "checkpoint": engine.active_checkpoint_label(),
                        "sampler_uri": engine.sampler_uri,
                        "effort": engine.effort,
                        "demos": [
                            {k: v for k, v in d.items() if k not in ("audio_path", "profile_path")}
                            for d in demos
                        ],
                    }
                )
                return

            m_demo = re.fullmatch(r"/api/v2/demo-audio/([A-Za-z0-9_-]+)", path)
            if m_demo:
                d = demo_by_id.get(m_demo.group(1))
                if not d:
                    self._send_json({"error": "Unknown demo song"}, status=404)
                    return
                self._serve_file_with_ranges(Path(d["audio_path"]))
                return

            m_aud = re.fullmatch(r"/api/v2/jobs/([A-Za-z0-9_-]+)/audio", path)
            if m_aud:
                job = engine.get_job(m_aud.group(1))
                if not job:
                    self._send_json({"error": "Unknown job"}, status=404)
                    return
                self._serve_file_with_ranges(Path(job["audio_path"]))
                return

            m_mp4 = re.fullmatch(r"/api/v2/jobs/([A-Za-z0-9_-]+)/video\.mp4", path)
            if m_mp4:
                job = engine.get_job(m_mp4.group(1))
                if not job or not job.get("mp4_path"):
                    self._send_json({"error": "MP4 not rendered yet"}, status=404)
                    return
                self._serve_file_with_ranges(Path(job["mp4_path"]), download_name=f"phasenraum_{m_mp4.group(1)}.mp4")
                return

            super().do_GET()

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]

            # Offline full-song MP4 export
            m_exp = re.fullmatch(r"/api/v2/jobs/([A-Za-z0-9_-]+)/export-mp4", path)
            if m_exp:
                job_id = m_exp.group(1)
                exp_opts: dict[str, Any] = {}
                try:
                    raw_len = int(self.headers.get("Content-Length", "0") or "0")
                except ValueError:
                    self._send_json({"ok": False, "error": "Invalid Content-Length"}, status=400)
                    return
                if 0 < raw_len <= 4096:
                    try:
                        exp_opts = json.loads(self.rfile.read(raw_len).decode("utf-8"))
                    except Exception:
                        self._send_json({"ok": False, "error": "Invalid JSON export options"}, status=400)
                        return
                try:
                    out_mp4 = engine.export_job_mp4(
                        job_id,
                        width=int(exp_opts.get("width", 1280)),
                        height=int(exp_opts.get("height", 720)),
                        fps=int(exp_opts.get("fps", 30)),
                        max_duration_sec=exp_opts.get("max_duration_sec"),
                    )
                    self._send_json(
                        {
                            "ok": True,
                            "download_url": f"/api/v2/jobs/{job_id}/video.mp4",
                            "size_bytes": out_mp4.stat().st_size,
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                return

            if path != "/api/v2/upload-and-direct":
                self._send_json({"error": "Not found"}, status=404)
                return

            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
            except ValueError:
                self._send_json({"error": "Invalid Content-Length"}, status=400)
                return
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                self._send_json({"error": f"Audio file size must be 1B..{MAX_UPLOAD_BYTES // (1024*1024)}MB"}, status=400)
                return

            ctype = (self.headers.get("Content-Type") or "").lower()
            job_id = f"song_{uuid.uuid4().hex[:10]}"
            job_dir = STUDIO_JOBS_ROOT / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            cached_profile: Path | None = None

            if "application/json" in ctype:
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except Exception:
                    shutil.rmtree(job_dir, ignore_errors=True)
                    self._send_json({"error": "Invalid JSON body"}, status=400)
                    return
                sid = str(body.get("demo_song_id", ""))
                d = demo_by_id.get(sid)
                if not d:
                    shutil.rmtree(job_dir, ignore_errors=True)
                    self._send_json({"error": f"Unknown demo_song_id: {sid}"}, status=404)
                    return
                audio_path = Path(d["audio_path"])
                song_title = str(d["title"])
                custom_note = str(body.get("custom_note", ""))[:400]
                try:
                    max_turns = max(1, min(2, int(body.get("max_turns", 2))))
                except (TypeError, ValueError):
                    max_turns = 2
                cached_profile = Path(d["profile_path"])
            else:
                raw_name = unquote(self.headers.get("X-Song-Filename") or "uploaded_techno.mp3")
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
                song_title = Path(clean_name).stem.replace("_", " ").replace("-", " ").strip()[:80] or "Uploaded Techno"
                custom_note = unquote(self.headers.get("X-Custom-Note") or "")[:400]
                try:
                    max_turns = max(1, min(2, int(self.headers.get("X-Max-Turns") or "2")))
                except ValueError:
                    max_turns = 2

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
                    custom_note=custom_note,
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

    return StudioHandler


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description="PHASENRAUM v2 Full-Song MP3-to-Macro-Fluid Live Studio Server")
    parser.add_argument("--host", default=os.environ.get("HOST") or "127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT") or "8080"))
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--sampler-uri", default=None, help="Explicit Tinker v2 RL sampler_weights URI")
    parser.add_argument("--effort", type=float, default=0.7)
    args = parser.parse_args()

    engine = V2StudioEngine(
        model_name=args.model_name,
        sampler_uri=args.sampler_uri,
        effort=args.effort,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sigterm)

    print(f"PHASENRAUM v2 Studio running at http://{args.host}:{args.port}", flush=True)
    print(f"  Live Tinker API : {'ENABLED' if engine.tinker_available() else 'LOCAL GOLD FALLBACK'}", flush=True)
    print(f"  Active Model    : {engine.active_checkpoint_label()}", flush=True)
    print(f"  Sampler URI     : {engine.sampler_uri or '(base model)'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down PHASENRAUM v2 Studio.")
        server.shutdown()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
