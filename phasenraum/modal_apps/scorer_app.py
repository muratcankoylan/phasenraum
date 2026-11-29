"""Modal GPU Batched Neural Scorer Service (DINOv3 ViT-L/16 + SigLIP 2 SO400M + LAION-CLAP).

Deploy with:
    modal deploy phasenraum/modal_apps/scorer_app.py

Replaces 2023 DINOv2-Large with 2025/2026 ungated encoders:
1. Meta DINOv3 ViT-L/16 (`timm/vit_large_patch16_dinov3.lvd1689m`): Gram-anchored dense geometry,
   shadow structure, and surface materiality features (1024-d, FP32).
2. Google SigLIP 2 SO400M (`google/siglip2-so400m-patch14-384`, Apache-2.0): Fused visual style
   embedding (1152-d) PLUS zero-shot dark underground techno aesthetic quality scoring (`r_aesthetic`).
3. LAION-CLAP Unfused (`laion/clap-htsat-unfused`, Apache-2.0): Audio-text alignment.
"""

from __future__ import annotations

import base64
import io
import tempfile
import threading
from typing import Any

import modal

app = modal.App("phasenraum-scorer")

hf_secret = modal.Secret.from_name("phasenraum-hf")

scorer_image = (
    modal.Image.from_registry("python:3.11-slim-bookworm")
    .apt_install("libsndfile1", "ffmpeg")
    .pip_install(
        "torch>=2.5.0",
        "torchvision>=0.20.0",
        "timm>=1.0.19",
        "transformers>=4.51.0",
        "pillow>=10.3.0",
        "numpy>=1.26.0",
        "soundfile>=0.12.1",
        "librosa>=0.10.2",
        "fastapi[standard]>=0.115.0",
    )
)

hf_cache = modal.Volume.from_name("phasenraum-hf-cache", create_if_missing=True)

DARK_TECHNO_AESTHETIC_POS = [
    "dark underground Berlin techno generative art, architectural shadow contrast, high-craft precision geometry",
    "moody monochrome or restrained accent minimal visual composition with depth, texture, and clean focal structure",
]
DARK_TECHNO_AESTHETIC_NEG = [
    "generic bright rainbow neon screensaver, garish oversaturated clashing colors",
    "blurry washed out low-contrast static noise or blank flat empty frame",
]
FUSED_EMBED_DIM = 1024 + 1152


def _decode_rgb_images(images_b64: list[str]) -> list[Any]:
    from PIL import Image

    imgs = []
    for idx, b in enumerate(images_b64):
        if not isinstance(b, str) or not b:
            raise ValueError(f"Empty or non-string base64 image at index {idx}")
        raw = base64.b64decode(b)
        with Image.open(io.BytesIO(raw)) as im:
            imgs.append(im.convert("RGB"))
    return imgs


def _validate_unit_vec(vec: list[float], expected_dim: int, name: str):
    import numpy as np

    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != expected_dim:
        raise ValueError(f"{name} shape mismatch: expected ({expected_dim},), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or Inf values")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        raise ValueError(f"{name} has near-zero norm")
    return arr / norm


@app.cls(
    image=scorer_image,
    gpu=["L4", "A10G", "T4"],
    scaledown_window=300,
    max_containers=4,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[hf_secret],
)
@modal.concurrent(max_inputs=4)
class NeuralScorer:
    @modal.enter()
    def load_models(self) -> None:
        import timm
        import torch
        from transformers import AutoModel, AutoProcessor, ClapModel, ClapProcessor

        self._inference_lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Run DINOv3 in FP32 (RoPE + LayerScale safe on all NVIDIA GPUs including T4/L4);
        # SigLIP2 runs in BF16 on Ampere/Ada GPUs else FP32. Total VRAM ~4.5GB (fits T4 16GB & L4 24GB).
        self.siglip_dtype = (
            torch.bfloat16
            if (self.device == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )

        # 1. Meta DINOv3 ViT-L/16 (ungated timm weights, Gram-anchored dense geometry/texture)
        self.dinov3_id = "hf-hub:timm/vit_large_patch16_dinov3.lvd1689m"
        self.dinov3_model = (
            timm.create_model(self.dinov3_id, pretrained=True, num_classes=0)
            .to(device=self.device, dtype=torch.float32)
            .eval()
        )
        data_cfg = timm.data.resolve_model_data_config(self.dinov3_model)
        self.dinov3_transform = timm.data.create_transform(**data_cfg, is_training=False)

        # 2. Google SigLIP 2 SO400M (Apache-2.0, ungated: style semantics + dark aesthetic scoring)
        self.siglip_id = "google/siglip2-so400m-patch14-384"
        self.siglip_proc = AutoProcessor.from_pretrained(self.siglip_id)
        self.siglip_model = (
            AutoModel.from_pretrained(self.siglip_id, dtype=self.siglip_dtype).to(self.device).eval()
        )

        # Precompute normalized text embeddings for dark underground techno aesthetic quality
        aes_prompts = DARK_TECHNO_AESTHETIC_POS + DARK_TECHNO_AESTHETIC_NEG
        aes_in = self.siglip_proc(
            text=aes_prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            t_out = self.siglip_model.get_text_features(**aes_in)
            t_feat = t_out.pooler_output if hasattr(t_out, "pooler_output") else t_out
            self.aes_text_embs = torch.nn.functional.normalize(t_feat.float(), dim=-1)
        if not torch.isfinite(self.aes_text_embs).all():
            raise RuntimeError("Non-finite values in SigLIP2 aesthetic text embeddings")

        # 3. LAION-CLAP Unfused (enable_fusion=False, verified in transformers 5.x for club audio alignment)
        self.clap_id = "laion/clap-htsat-unfused"
        self.clap_proc = ClapProcessor.from_pretrained(self.clap_id)
        self.clap_model = ClapModel.from_pretrained(self.clap_id).to(self.device).eval()

    def _encode_fused_vision_cpu(self, imgs: list[Any]):
        """Serialize processor + GPU forward passes under lock and return finite CPU float32 numpy arrays."""
        import numpy as np
        import torch

        if not imgs:
            raise ValueError("Cannot encode an empty list of images")

        with self._inference_lock, torch.inference_mode():
            # DINOv3 ViT-L/16 geometry/material vector (FP32, L2-normalized)
            dino_batch = torch.stack([self.dinov3_transform(im) for im in imgs]).to(
                device=self.device, dtype=torch.float32
            )
            d_feat = self.dinov3_model(dino_batch).float()
            d_feat = torch.nn.functional.normalize(d_feat, dim=-1)

            # SigLIP 2 SO400M image vector (L2-normalized)
            sig_in = self.siglip_proc(images=imgs, return_tensors="pt").to(self.device)
            if "pixel_values" in sig_in:
                sig_in["pixel_values"] = sig_in["pixel_values"].to(dtype=self.siglip_dtype)
            s_out = self.siglip_model.get_image_features(**sig_in)
            s_feat = (s_out.pooler_output if hasattr(s_out, "pooler_output") else s_out).float()
            s_feat = torch.nn.functional.normalize(s_feat, dim=-1)

            # Equal-weight 50/50 concatenation -> L2-normalized joint DINOv3 + SigLIP2 embedding
            fused = torch.cat([d_feat, s_feat], dim=-1)
            fused = torch.nn.functional.normalize(fused, dim=-1)
            aes_sims = (s_feat @ self.aes_text_embs.T).mean(dim=0)

            if not (torch.isfinite(fused).all() and torch.isfinite(aes_sims).all()):
                raise RuntimeError("Non-finite GPU outputs from DINOv3/SigLIP2 encoder")

            fused_np = fused.cpu().numpy().astype(np.float32)
            aes_np = aes_sims.cpu().numpy().astype(np.float32)

        return fused_np, aes_np

    @modal.method()
    def diagnostics(self) -> dict[str, Any]:
        import torch

        return {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dinov3_id": self.dinov3_id,
            "siglip_id": self.siglip_id,
            "siglip_dtype": str(self.siglip_dtype),
            "clap_id": self.clap_id,
            "aes_text_nan": bool(torch.isnan(self.aes_text_embs).any().item()),
        }

    @modal.method()
    def embed_images_style(self, images_b64: list[str]) -> list[list[float]]:
        """Return fused L2-normalized DINOv3-ViT-L/16 + SigLIP2-SO400M style embeddings."""
        if not images_b64:
            return []
        imgs = _decode_rgb_images(images_b64)
        fused_np, _ = self._encode_fused_vision_cpu(imgs)
        return fused_np.tolist()

    @modal.method()
    def embed_images_dino(self, images_b64: list[str]) -> list[list[float]]:
        """Backwards-compatible alias delegating to fused DINOv3 + SigLIP2 style embeddings."""
        return self.embed_images_style.local(images_b64)

    @modal.method()
    def score_contrastive_style(
        self,
        keyframe_images_b64: list[str],
        target_embedding: list[float],
        negative_centroids: list[list[float]],
        perturbed_images_b64: list[str] | None = None,
        dual_target_embeddings: list[list[float]] | None = None,
    ) -> dict[str, float]:
        import numpy as np

        if not keyframe_images_b64:
            raise ValueError("keyframe_images_b64 must be non-empty")

        imgs = _decode_rgb_images(keyframe_images_b64)
        kf_embs, aes_sims = self._encode_fused_vision_cpu(imgs)
        embed_dim = int(kf_embs.shape[1])

        mean_emb = kf_embs.mean(axis=0)
        mean_norm = float(np.linalg.norm(mean_emb))
        if not np.isfinite(mean_norm) or mean_norm <= 1e-8:
            raise RuntimeError("Degenerate keyframe style embedding norm")
        mean_emb = mean_emb / mean_norm

        tgt = _validate_unit_vec(target_embedding, embed_dim, "target_embedding")
        target_cos = float(np.dot(mean_emb, tgt))

        if negative_centroids:
            max_neg = -1.0
            for idx, neg in enumerate(negative_centroids):
                nv = _validate_unit_vec(neg, embed_dim, f"negative_centroids[{idx}]")
                max_neg = max(max_neg, float(np.dot(mean_emb, nv)))
            margin = target_cos - max_neg
            contrastive_score = float(np.clip((margin + 0.04) / 0.22, 0.0, 1.0))
        else:
            max_neg = 0.0
            margin = target_cos
            contrastive_score = float(np.clip((target_cos - 0.35) / 0.45, 0.0, 1.0))

        dual_min = 0.0
        if dual_target_embeddings and len(dual_target_embeddings) == 2:
            d0 = _validate_unit_vec(dual_target_embeddings[0], embed_dim, "dual_target_embeddings[0]")
            d1 = _validate_unit_vec(dual_target_embeddings[1], embed_dim, "dual_target_embeddings[1]")
            c0 = float(np.dot(mean_emb, d0))
            c1 = float(np.dot(mean_emb, d1))
            dual_min = min(c0, c1)
            pair_gate = float(np.clip((dual_min - 0.35) / 0.25, 0.0, 1.0))
            contrastive_score = 0.65 * contrastive_score + 0.35 * pair_gate

        # Zero-shot SigLIP 2 dark underground techno aesthetic quality score
        n_pos = len(DARK_TECHNO_AESTHETIC_POS)
        aes_pos = float(np.max(aes_sims[:n_pos]))
        aes_neg = float(np.max(aes_sims[n_pos:]))
        r_aesthetic = float(np.clip(((aes_pos - aes_neg) + 0.03) / 0.14, 0.0, 1.0))

        retention = 1.0
        if perturbed_images_b64:
            p_imgs = _decode_rgb_images(perturbed_images_b64)
            p_embs, _ = self._encode_fused_vision_cpu(p_imgs)
            p_sims = [float(np.dot(pe, mean_emb)) for pe in p_embs]
            retention = float(np.clip(np.mean(p_sims) / 0.85, 0.0, 1.0))

        out = {
            "target_cos": round(target_cos, 4),
            "max_neg_cos": round(max_neg, 4),
            "margin": round(margin, 4),
            "r_style_contrast": round(contrastive_score, 4),
            "r_aesthetic": round(r_aesthetic, 4),
            "dual_min_cos": round(dual_min, 4),
            "perturbed_style_retention": round(retention, 4),
        }
        if not all(np.isfinite(v) for v in out.values()):
            raise RuntimeError(f"Non-finite style scorer output: {out}")
        return out

    @modal.method()
    def score_audio_clap(self, wav_b64: str, text_prompts: list[str]) -> dict[str, float]:
        import librosa
        import numpy as np
        import torch

        if not text_prompts:
            raise ValueError("text_prompts must be non-empty")
        if not isinstance(wav_b64, str) or not wav_b64:
            raise ValueError("wav_b64 must be a non-empty base64 string")

        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            tmp.write(base64.b64decode(wav_b64))
            tmp.flush()
            audio, _ = librosa.load(tmp.name, sr=48000, mono=True)

        if audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError("Decoded audio is empty or contains non-finite samples")

        with self._inference_lock, torch.inference_mode():
            inputs = self.clap_proc(
                text=text_prompts, audio=[audio], sampling_rate=48000, return_tensors="pt", padding=True
            ).to(self.device)
            out = self.clap_model(**inputs)
            a_emb = torch.nn.functional.normalize(out.audio_embeds.float(), dim=-1)
            t_emb = torch.nn.functional.normalize(out.text_embeds.float(), dim=-1)
            sims_t = (a_emb @ t_emb.T).squeeze(0)
            if not torch.isfinite(sims_t).all():
                raise RuntimeError("Non-finite GPU outputs from CLAP scorer")
            sims = sims_t.cpu().numpy()

        pos_sim = float(sims[0])
        neg_sim = float(np.max(sims[1:])) if len(sims) > 1 else 0.0
        abs_score = float(np.clip((pos_sim - 0.10) / 0.38, 0.0, 1.0))
        rel_score = float(np.clip(((pos_sim - neg_sim) + 0.05) / 0.25, 0.0, 1.0))
        res = {
            "clap_pos_cos": round(pos_sim, 4),
            "clap_neg_cos": round(neg_sim, 4),
            "clap_score": round(0.55 * abs_score + 0.45 * rel_score, 4),
        }
        if not all(np.isfinite(v) for v in res.values()):
            raise RuntimeError(f"Non-finite CLAP scorer output: {res}")
        return res


@app.local_entrypoint()
def verify_scorer() -> None:
    scorer = NeuralScorer()
    print("NeuralScorer (DINOv3 ViT-L/16 + SigLIP2 SO400M + LAION-CLAP) initialized on Modal GPU.")
