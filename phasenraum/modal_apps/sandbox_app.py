"""Modal GPU Headless Sandbox App (Hardware EGL OpenGL + Node Offline Techno DSP).

Deploy with:
    modal deploy phasenraum/modal_apps/sandbox_app.py

Runs 64+ RL rollouts concurrently across L4/T4 GPU containers in <8s wall-clock.
"""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path
from typing import Any

import modal

app = modal.App("phasenraum-sandbox")

sandbox_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-runtime-ubuntu22.04", add_python="3.11")
    .apt_install(
        "curl",
        "ffmpeg",
        "libegl1",
        "libegl1-mesa-dev",
        "libgl1-mesa-dev",
        "libgles2-mesa-dev",
        "libglib2.0-0",
    )
    .run_commands(
        "curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && apt-get install -y nodejs"
    )
    .pip_install(
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "pillow>=10.3.0",
        "matplotlib>=3.9.0",
        "moderngl>=5.11.0",
        "pydantic>=2.7.0",
        "fastapi[standard]>=0.115.0",
    )
    .env({"PHASENRAUM_GL_BACKEND": "egl"})
    .add_local_python_source("phasenraum")
    .add_local_dir("phasenraum/runtime", remote_path="/root/phasenraum/runtime")
    .add_local_dir("phasenraum/v2", remote_path="/root/phasenraum/v2")
    .add_local_dir("phasenraum/v3", remote_path="/root/phasenraum/v3")
)

data_vol = modal.Volume.from_name("phasenraum-data", create_if_missing=True)


def _b64_file(path: str | None) -> str | None:
    if not path or not Path(path).exists():
        return None
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


@app.cls(
    image=sandbox_image,
    gpu=["L4", "T4", "A10G"],
    cpu=2.0,
    scaledown_window=180,
    max_containers=32,
    volumes={"/vol/data": data_vol},
)
class SandboxWorker:
    # Single-input concurrency per container prevents EGL context thread-affinity errors
    # (`eglMakeCurrent` binds the OpenGL context to the `@modal.enter` thread).
    # Horizontal throughput scales via `max_containers=32`.
    @modal.enter()
    def startup(self) -> None:
        from phasenraum.runtime.gpu_renderer import HeadlessShaderRenderer
        from phasenraum.v2.renderer import V2MacroFluidRenderer
        from phasenraum.v3.renderer import V3MultiPassRenderer

        self.renderer = HeadlessShaderRenderer(width=256, height=256)
        self.v2_renderer = V2MacroFluidRenderer(width=384, height=216, backend="egl")
        self.v3_renderer = V3MultiPassRenderer(width=384, height=216, backend="egl")
        self.gl_renderer_name = self.renderer.renderer_info

    @modal.exit()
    def teardown(self) -> None:
        for attr in ("renderer", "v2_renderer", "v3_renderer"):
            obj = getattr(self, attr, None)
            if obj is not None:
                obj.release()

    def _ensure_healthy_v3_renderer(self) -> None:
        from phasenraum.v3.renderer import V3MultiPassRenderer

        r3 = getattr(self, "v3_renderer", None)
        if r3 is None:
            self.v3_renderer = V3MultiPassRenderer(width=384, height=216, backend="egl")
            return
        try:
            err = r3.ctx.error
        except Exception:
            err = "GL_CONTEXT_LOST"
        if err != "GL_NO_ERROR":
            try:
                r3.release()
            except Exception:
                pass
            self.v3_renderer = V3MultiPassRenderer(width=384, height=216, backend="egl")

    def _ensure_healthy_v2_renderer(self) -> None:
        from phasenraum.v2.renderer import V2MacroFluidRenderer

        r2 = getattr(self, "v2_renderer", None)
        if r2 is None:
            self.v2_renderer = V2MacroFluidRenderer(width=384, height=216, backend="egl")
            return
        try:
            err = r2.ctx.error
        except Exception:
            err = "GL_CONTEXT_LOST"
        if err != "GL_NO_ERROR":
            try:
                r2.release()
            except Exception:
                pass
            self.v2_renderer = V2MacroFluidRenderer(width=384, height=216, backend="egl")

    def _ensure_healthy_renderer(self) -> None:
        from phasenraum.runtime.gpu_renderer import HeadlessShaderRenderer

        renderer = getattr(self, "renderer", None)
        if renderer is None:
            self.renderer = HeadlessShaderRenderer(width=256, height=256)
            self.gl_renderer_name = self.renderer.renderer_info
            return
        try:
            err = renderer.ctx.error
        except Exception:
            err = "GL_CONTEXT_LOST"
        if err != "GL_NO_ERROR":
            try:
                renderer.release()
            except Exception:
                pass
            self.renderer = HeadlessShaderRenderer(width=256, height=256)
            self.gl_renderer_name = self.renderer.renderer_info

    @modal.method()
    def health(self) -> dict[str, Any]:
        low = self.gl_renderer_name.lower()
        is_sw = any(s in low for s in ("llvmpipe", "softpipe", "swrast"))
        is_hw = (not is_sw) and any(
            h in low for h in ("nvidia", "tesla", "geforce", "quadro", "rtx", "l4", "a10", "a100", "h100")
        )
        return {
            "ok": True,
            "gl_renderer": self.gl_renderer_name,
            "hardware_egl": is_hw,
        }

    @modal.method()
    def evaluate_artifact(
        self,
        artifact_dict: dict[str, Any],
        external_wav_b64: str | None = None,
        alt_wav_b64: str | None = None,
        return_media: bool = True,
    ) -> dict[str, Any]:
        from phasenraum.runtime.gpu_renderer import evaluate_artifact_locally
        from phasenraum.schema import SynaesthesiaArtifact

        self._ensure_healthy_renderer()
        artifact = SynaesthesiaArtifact.model_validate(artifact_dict)
        with tempfile.TemporaryDirectory(prefix="pr_modal_") as tmp:
            tmp_path = Path(tmp)
            ext_wav = None
            alt_wav = None
            if external_wav_b64:
                ext_wav = tmp_path / "ext_input.wav"
                ext_wav.write_bytes(base64.b64decode(external_wav_b64))
            if alt_wav_b64:
                alt_wav = tmp_path / "alt_swap.wav"
                alt_wav.write_bytes(base64.b64decode(alt_wav_b64))

            res = evaluate_artifact_locally(
                artifact=artifact,
                out_dir=tmp_path / "out",
                external_wav_path=ext_wav,
                alt_wav_path=alt_wav,
                renderer=self.renderer,
                render_size=256,
            )

            # Encode media before clearing container-ephemeral /tmp paths
            media_payload = None
            if return_media:
                media_payload = {
                    "wav_b64": _b64_file(res.wav_path),
                    "contact_sheet_b64": _b64_file(res.contact_sheet_png_path),
                    "diagnostic_plot_b64": _b64_file(res.diagnostic_png_path),
                    "keyframes_b64": [
                        b for kp in res.keyframe_paths if (b := _b64_file(kp)) is not None
                    ],
                    "perturbed_b64": [
                        b for pp in res.perturbed_keyframe_paths if (b := _b64_file(pp)) is not None
                    ],
                }

            result_dump = res.model_dump()
            # Clear ephemeral container paths that vanish upon TemporaryDirectory exit
            result_dump["wav_path"] = None
            result_dump["contact_sheet_png_path"] = None
            result_dump["diagnostic_png_path"] = None
            result_dump["keyframe_paths"] = []
            result_dump["perturbed_keyframe_paths"] = []

            # Verify EGL context health after untrusted shader execution
            self._ensure_healthy_renderer()

            payload: dict[str, Any] = {
                "result": result_dump,
                "gl_renderer": self.gl_renderer_name,
            }
            if media_payload is not None:
                payload["media"] = media_payload
            return payload

    @modal.method()
    def evaluate_v2_program(
        self,
        program_dict: dict[str, Any],
        profile_dict: dict[str, Any],
        return_media: bool = True,
    ) -> dict[str, Any]:
        """Hardware EGL GPU evaluation for PHASENRAUM v2 full-song macro-fluid programs."""
        from phasenraum.v2.renderer import evaluate_v2_program_locally
        from phasenraum.v2.schema import SongAudioProfile, SongVisualProgram

        self._ensure_healthy_v2_renderer()
        prog = SongVisualProgram.model_validate(program_dict)
        profile = SongAudioProfile.model_validate(profile_dict)
        with tempfile.TemporaryDirectory(prefix="pr_v2_modal_") as tmp:
            tmp_path = Path(tmp)
            res = evaluate_v2_program_locally(
                prog=prog,
                profile=profile,
                out_dir=tmp_path / "out",
                renderer=self.v2_renderer,
            )
            media_payload = None
            if return_media:
                media_payload = {
                    "arc_sheet_b64": _b64_file(res.arc_sheet_png_path),
                    "diagnostic_plot_b64": _b64_file(res.diagnostic_png_path),
                    "chapter_keyframes_b64": [
                        b for kp in res.chapter_keyframe_paths if (b := _b64_file(kp)) is not None
                    ],
                }
            result_dump = res.model_dump()
            result_dump["arc_sheet_png_path"] = None
            result_dump["diagnostic_png_path"] = None
            result_dump["chapter_keyframe_paths"] = []

            self._ensure_healthy_v2_renderer()
            payload: dict[str, Any] = {
                "result": result_dump,
                "gl_renderer": self.gl_renderer_name,
            }
            if media_payload is not None:
                payload["media"] = media_payload
            return payload

    @modal.method()
    def evaluate_v3_program(
        self,
        program_dict: dict[str, Any],
        profile_dict: dict[str, Any],
        return_media: bool = True,
    ) -> dict[str, Any]:
        """Hardware EGL GPU evaluation for PHASENRAUM v3 2-pass multi-style programs."""
        from phasenraum.v3.renderer import evaluate_v3_program_locally
        from phasenraum.v3.schema import V3SongProfile, V3VisualProgram

        self._ensure_healthy_v3_renderer()
        prog = V3VisualProgram.model_validate(program_dict)
        profile = V3SongProfile.model_validate(profile_dict)
        with tempfile.TemporaryDirectory(prefix="pr_v3_modal_") as tmp:
            tmp_path = Path(tmp)
            res = evaluate_v3_program_locally(
                prog=prog,
                profile=profile,
                out_dir=tmp_path / "out",
                renderer=self.v3_renderer,
            )
            media_payload = None
            if return_media:
                media_payload = {
                    "arc_sheet_b64": _b64_file(res.arc_sheet_png_path),
                    "motion_strip_b64": _b64_file(res.motion_strip_png_path),
                    "diagnostic_plot_b64": _b64_file(res.diagnostic_png_path),
                    "chapter_keyframes_b64": [
                        b for kp in res.chapter_keyframe_paths if (b := _b64_file(kp)) is not None
                    ],
                }
            result_dump = res.model_dump()
            result_dump["arc_sheet_png_path"] = None
            result_dump["motion_strip_png_path"] = None
            result_dump["diagnostic_png_path"] = None
            result_dump["chapter_keyframe_paths"] = []

            self._ensure_healthy_v3_renderer()
            payload: dict[str, Any] = {
                "result": result_dump,
                "gl_renderer": self.gl_renderer_name,
            }
            if media_payload is not None:
                payload["media"] = media_payload
            return payload


@app.local_entrypoint()
def verify_modal_sandbox() -> None:
    """Phase 0/1 smoke check: verifies NVIDIA EGL context and benchmarks 8 gold styles on Modal."""
    import time

    from phasenraum.fixtures.gold_artifacts import get_gold_artifacts

    worker = SandboxWorker()
    info = worker.health.remote()
    print("Modal EGL Health:", info)

    golds = get_gold_artifacts()
    items = [art.model_dump() for art in golds.values()]
    t0 = time.perf_counter()
    results = list(worker.evaluate_artifact.map(items, kwargs={"return_media": False}))
    wall = time.perf_counter() - t0
    passed = sum(1 for r in results if r["result"]["ok"])
    print(f"Evaluated {len(items)} gold styles concurrently in {wall:.2f}s | passed={passed}/{len(items)}")
