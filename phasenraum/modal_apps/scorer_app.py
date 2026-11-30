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
MACRO_FLUID_AESTHETIC_POS = [
    "macro photography of glossy viscous metallic liquid paint, copper gold mica mineral pigment dust, obsidian ink swirling in dark studio lighting",
    "cinematic macro fluid art, wet reflective mercury pewter oil droplets and iridescent ochre pigment clouds with 3D surface tension",
]
MACRO_FLUID_AESTHETIC_NEG = [
    "flat neon wireframe grid, garish bright rainbow cartoon graphic, simple 2D vector circle",
    "blank uniform solid screen, harsh white overexposed strobe, grainy low-contrast television static",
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
    max_containers=6,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[hf_secret],
)
@modal.concurrent(max_inputs=8)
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

        # Precompute normalized text embeddings for v1 dark techno & v2 macro-fluid aesthetic quality
        aes_prompts = DARK_TECHNO_AESTHETIC_POS + DARK_TECHNO_AESTHETIC_NEG
        aes_in = self.siglip_proc(
            text=aes_prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(self.device)
        mf_prompts = MACRO_FLUID_AESTHETIC_POS + MACRO_FLUID_AESTHETIC_NEG
        mf_in = self.siglip_proc(
            text=mf_prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            t_out = self.siglip_model.get_text_features(**aes_in)
            t_feat = t_out.pooler_output if hasattr(t_out, "pooler_output") else t_out
            self.aes_text_embs = torch.nn.functional.normalize(t_feat.float(), dim=-1)

            mf_out = self.siglip_model.get_text_features(**mf_in)
            mf_feat = mf_out.pooler_output if hasattr(mf_out, "pooler_output") else mf_out
            self.mf_text_embs = torch.nn.functional.normalize(mf_feat.float(), dim=-1)
        if not (torch.isfinite(self.aes_text_embs).all() and torch.isfinite(self.mf_text_embs).all()):
            raise RuntimeError("Non-finite values in SigLIP2 aesthetic text embeddings")

        # 3. LAION-CLAP Unfused (enable_fusion=False, verified in transformers 5.x for club audio alignment)
        self.clap_id = "laion/clap-htsat-unfused"
        self.clap_proc = ClapProcessor.from_pretrained(self.clap_id)
        self.clap_model = ClapModel.from_pretrained(self.clap_id).to(self.device).eval()
        self._siglip_text_cache: dict[tuple[str, ...], Any] = {}
        self._clap_text_cache: dict[tuple[str, ...], Any] = {}

    def _encode_fused_vision_cpu(self, imgs: list[Any], *, use_macro_fluid_text: bool = False):
        """Serialize processor + GPU forward passes under lock and return finite CPU float32 numpy arrays."""
        import numpy as np
        import torch

        if not imgs:
            raise ValueError("Cannot encode an empty list of images")

        text_bank = self.mf_text_embs if use_macro_fluid_text else self.aes_text_embs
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
            aes_sims = (s_feat @ text_bank.T).mean(dim=0)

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
    def rank_images_by_text(
        self,
        images_b64: list[str],
        pos_prompts: list[str],
        neg_prompts: list[str],
    ) -> list[float]:
        """Score candidate CC0 images by SigLIP 2 (max_pos - max_neg) alignment for clean bank curation."""
        import torch

        if not images_b64:
            return []
        imgs = _decode_rgb_images(images_b64)
        all_prompts = list(pos_prompts) + list(neg_prompts)
        n_pos = len(pos_prompts)
        with self._inference_lock, torch.inference_mode():
            si = self.siglip_proc(images=imgs, return_tensors="pt").to(self.device)
            if "pixel_values" in si:
                si["pixel_values"] = si["pixel_values"].to(dtype=self.siglip_dtype)
            so = self.siglip_model.get_image_features(**si)
            sf = torch.nn.functional.normalize(
                (so.pooler_output if hasattr(so, "pooler_output") else so).float(), dim=-1
            )
            ti = self.siglip_proc(
                text=all_prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
            ).to(self.device)
            to = self.siglip_model.get_text_features(**ti)
            tf = torch.nn.functional.normalize(
                (to.pooler_output if hasattr(to, "pooler_output") else to).float(), dim=-1
            )
            sims = (sf @ tf.T).cpu().numpy()
        scores: list[float] = []
        for row in sims:
            p_max = float(row[:n_pos].max()) if n_pos > 0 else 0.0
            n_max = float(row[n_pos:].max()) if len(row) > n_pos else 0.0
            scores.append(round(p_max - n_max, 4))
        return scores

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
    def score_v2_macro_fluid(
        self,
        chapter_images_b64: list[str],
        positive_bank_vecs: list[list[float]],
        negative_bank_vecs: list[list[float]],
    ) -> dict[str, float]:
        """Score a 6-chapter v2 macro-fluid visual arc against the DINOv3+SigLIP2 macro-fluid bank."""
        import numpy as np

        if not chapter_images_b64:
            raise ValueError("chapter_images_b64 must be non-empty")
        imgs = _decode_rgb_images(chapter_images_b64)
        embs, mf_sims = self._encode_fused_vision_cpu(imgs, use_macro_fluid_text=True)
        embed_dim = int(embs.shape[1])

        pos_mat = np.stack(
            [_validate_unit_vec(v, embed_dim, f"pos[{i}]") for i, v in enumerate(positive_bank_vecs)],
            axis=0,
        )
        neg_mat = np.stack(
            [_validate_unit_vec(v, embed_dim, f"neg[{i}]") for i, v in enumerate(negative_bank_vecs)],
            axis=0,
        )

        # For each chapter frame, compute top-3 similarity to macro-fluid positive anchors vs max anti-taste neg
        pos_cos = embs @ pos_mat.T  # (C, P)
        neg_cos = embs @ neg_mat.T  # (C, N)
        k = min(3, pos_cos.shape[1])
        top_k_pos = np.sort(pos_cos, axis=1)[:, -k:].mean(axis=1)
        max_neg = neg_cos.max(axis=1)

        mean_pos = float(np.mean(top_k_pos))
        mean_neg = float(np.mean(max_neg))
        margin = mean_pos - mean_neg

        # Absolute affinity + contrastive margin against anti-taste bank (tight high-craft range)
        abs_bank = float(np.clip((mean_pos - 0.54) / 0.39, 0.0, 1.0))
        rel_bank = float(np.clip((margin + 0.02) / 0.34, 0.0, 1.0))

        # SigLIP2 macro-fluid photographic quality text alignment
        n_pos = len(MACRO_FLUID_AESTHETIC_POS)
        txt_pos = float(np.max(mf_sims[:n_pos]))
        txt_neg = float(np.max(mf_sims[n_pos:]))
        r_text = float(np.clip(((txt_pos - txt_neg) + 0.02) / 0.14, 0.0, 1.0))

        # Photographic chiaroscuro, obsidian-ground, and multi-chapter palette spread
        chiaro_scores: list[float] = []
        ch_mean_rgbs: list[np.ndarray] = []
        for im in imgs:
            arr = np.asarray(im, dtype=np.float32) / 255.0
            ch_mean_rgbs.append(arr.mean(axis=(0, 1)))
            luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
            p10 = float(np.percentile(luma, 10))
            p95 = float(np.percentile(luma, 95))
            mean_l = float(np.mean(luma))
            dyn = float(np.clip((p95 - p10) / 0.48, 0.0, 1.0))
            # Reward rich dark shadows (p10 <= 0.14) and strictly penalize washed-out cream/beige (mean_l > 0.48)
            dark_ground = float(np.clip(1.0 - max(0.0, p10 - 0.12) / 0.26, 0.0, 1.0))
            not_washed = float(np.clip(1.0 - max(0.0, mean_l - 0.46) / 0.22, 0.0, 1.0))
            chiaro_scores.append(0.42 * dyn + 0.36 * dark_ground + 0.22 * not_washed)
        r_chiaroscuro = float(np.mean(chiaro_scores))

        # Palette chromatic evolution across chapters (rewards cool chrome/crimson/gold/obsidian arc vs monotone brown)
        if len(ch_mean_rgbs) >= 2:
            rgb_mat = np.stack(ch_mean_rgbs, axis=0)  # (C, 3)
            # Normalized hue direction spread + brightness spread across chapters
            rgb_norm = rgb_mat / (np.linalg.norm(rgb_mat, axis=1, keepdims=True) + 1e-5)
            hue_spread = float(np.mean(np.std(rgb_norm, axis=0)))
            r_palette_arc = float(np.clip(hue_spread / 0.085, 0.0, 1.0))
        else:
            r_palette_arc = 0.5

        # Chapter visual narrative spread within the macro-fluid medium (penalize monotone beige repetition)
        if embs.shape[0] >= 2:
            gram = embs @ embs.T
            off_diag = gram[~np.eye(embs.shape[0], dtype=bool)]
            mean_pair_cos = float(np.mean(off_diag))
            # Sweet spot: chapters share medium (cos ~0.55..0.80) while strongly evolving (<0.86)
            ch_div = float(np.clip((0.91 - mean_pair_cos) / 0.17, 0.0, 1.0))
        else:
            mean_pair_cos = 1.0
            ch_div = 0.5

        macro_aesthetic = float(
            np.clip(
                0.28 * abs_bank
                + 0.20 * rel_bank
                + 0.12 * r_text
                + 0.18 * r_chiaroscuro
                + 0.12 * ch_div
                + 0.10 * r_palette_arc,
                0.0,
                1.0,
            )
        )
        out = {
            "mean_pos_cos": round(mean_pos, 4),
            "mean_neg_cos": round(mean_neg, 4),
            "margin": round(margin, 4),
            "r_text_macro": round(r_text, 4),
            "r_chiaroscuro": round(r_chiaroscuro, 4),
            "r_palette_arc": round(r_palette_arc, 4),
            "mean_chapter_pair_cos": round(mean_pair_cos, 4),
            "chapter_diversity": round(ch_div, 4),
            "macro_aesthetic_score": round(macro_aesthetic, 4),
        }
        if not all(np.isfinite(v) for v in out.values()):
            raise RuntimeError(f"Non-finite v2 macro-fluid scorer output: {out}")
        return out

    @modal.method()
    def score_v3_visual_craft(
        self,
        chapter_images_b64: list[str],
        style_pos_vecs: list[list[float]],
        neg_bank_vecs: list[list[float]],
        other_style_centroids: list[list[float]],
        pos_text_prompts: list[str],
        neg_text_prompts: list[str],
    ) -> dict[str, float]:
        """Non-circular v3 multi-style DINOv3+SigLIP2 visual craft + style specificity scorer."""
        import numpy as np
        import torch

        if not chapter_images_b64:
            raise ValueError("chapter_images_b64 must be non-empty")
        imgs = _decode_rgb_images(chapter_images_b64)

        text_key = tuple(pos_text_prompts) + ("||",) + tuple(neg_text_prompts)
        all_prompts = list(pos_text_prompts) + list(neg_text_prompts)

        with self._inference_lock, torch.inference_mode():
            # DINOv3 FP32
            dino_batch = torch.stack([self.dinov3_transform(im) for im in imgs]).to(
                device=self.device, dtype=torch.float32
            )
            d_feat = torch.nn.functional.normalize(self.dinov3_model(dino_batch).float(), dim=-1)

            # SigLIP 2 BF16/FP32
            sig_in = self.siglip_proc(images=imgs, return_tensors="pt").to(self.device)
            if "pixel_values" in sig_in:
                sig_in["pixel_values"] = sig_in["pixel_values"].to(dtype=self.siglip_dtype)
            s_out = self.siglip_model.get_image_features(**sig_in)
            s_feat = torch.nn.functional.normalize(
                (s_out.pooler_output if hasattr(s_out, "pooler_output") else s_out).float(), dim=-1
            )

            fused = torch.nn.functional.normalize(torch.cat([d_feat, s_feat], dim=-1), dim=-1)

            if text_key not in self._siglip_text_cache:
                t_in = self.siglip_proc(
                    text=all_prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
                ).to(self.device)
                t_out = self.siglip_model.get_text_features(**t_in)
                t_feat = t_out.pooler_output if hasattr(t_out, "pooler_output") else t_out
                t_norm = torch.nn.functional.normalize(t_feat.float(), dim=-1)
                if len(self._siglip_text_cache) > 64:
                    self._siglip_text_cache.clear()
                self._siglip_text_cache[text_key] = t_norm

            t_bank = self._siglip_text_cache[text_key]
            txt_sims = (s_feat @ t_bank.T).mean(dim=0)
            if not (torch.isfinite(fused).all() and torch.isfinite(txt_sims).all()):
                raise RuntimeError("Non-finite GPU outputs in score_v3_visual_craft")

            embs = fused.cpu().numpy().astype(np.float32)
            txt_np = txt_sims.cpu().numpy().astype(np.float32)

        embed_dim = int(embs.shape[1])
        pos_mat = np.stack([_validate_unit_vec(v, embed_dim, f"pos[{i}]") for i, v in enumerate(style_pos_vecs)], axis=0)
        neg_mat = np.stack([_validate_unit_vec(v, embed_dim, f"neg[{i}]") for i, v in enumerate(neg_bank_vecs)], axis=0)

        pos_cos = embs @ pos_mat.T
        neg_cos = embs @ neg_mat.T
        k = min(3, pos_cos.shape[1])
        mean_pos = float(np.mean(np.sort(pos_cos, axis=1)[:, -k:].mean(axis=1)))
        mean_neg = float(np.mean(neg_cos.max(axis=1)))
        anti_margin = mean_pos - mean_neg

        # Cross-style contrastive specificity: reward matching target CC0 style over other styles
        mean_emb = embs.mean(axis=0)
        mean_emb = mean_emb / max(1e-8, float(np.linalg.norm(mean_emb)))
        pos_cent = pos_mat.mean(axis=0)
        pos_cent = pos_cent / max(1e-8, float(np.linalg.norm(pos_cent)))
        tgt_cent_cos = float(np.dot(mean_emb, pos_cent))
        if other_style_centroids:
            other_mat = np.stack(
                [_validate_unit_vec(v, embed_dim, f"other[{i}]") for i, v in enumerate(other_style_centroids)], axis=0
            )
            max_other_cos = float(np.max(other_mat @ mean_emb))
            style_margin = tgt_cent_cos - max_other_cos
            r_style_spec = float(np.clip((style_margin + 0.03) / 0.18, 0.0, 1.0))
        else:
            max_other_cos = 0.0
            style_margin = tgt_cent_cos
            r_style_spec = float(np.clip((tgt_cent_cos - 0.35) / 0.40, 0.0, 1.0))

        # Calibrated for real CC0 photographic/scientific anchors (slightly lower raw cos than self-renders!)
        abs_bank = float(np.clip((mean_pos - 0.38) / 0.36, 0.0, 1.0))
        rel_bank = float(np.clip((anti_margin + 0.01) / 0.24, 0.0, 1.0))

        n_pos = len(pos_text_prompts)
        txt_pos = float(np.max(txt_np[:n_pos])) if n_pos > 0 else 0.0
        txt_neg = float(np.max(txt_np[n_pos:])) if len(txt_np) > n_pos else 0.0
        r_text = float(np.clip(((txt_pos - txt_neg) + 0.015) / 0.13, 0.0, 1.0))

        # Chiaroscuro dynamic range + dark ground + anti-washout + inter-chapter palette arc
        chiaro_scores: list[float] = []
        ch_mean_rgbs: list[np.ndarray] = []
        for im in imgs:
            arr = np.asarray(im, dtype=np.float32) / 255.0
            ch_mean_rgbs.append(arr.mean(axis=(0, 1)))
            luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
            p10 = float(np.percentile(luma, 10))
            p95 = float(np.percentile(luma, 95))
            mean_l = float(np.mean(luma))
            dyn = float(np.clip((p95 - p10) / 0.45, 0.0, 1.0))
            dark_ground = float(np.clip(1.0 - max(0.0, p10 - 0.14) / 0.28, 0.0, 1.0))
            not_washed = float(np.clip(1.0 - max(0.0, mean_l - 0.48) / 0.24, 0.0, 1.0))
            chiaro_scores.append(0.42 * dyn + 0.36 * dark_ground + 0.22 * not_washed)
        r_chiaroscuro = float(np.mean(chiaro_scores))

        if len(ch_mean_rgbs) >= 2:
            rgb_mat = np.stack(ch_mean_rgbs, axis=0)
            rgb_norm = rgb_mat / (np.linalg.norm(rgb_mat, axis=1, keepdims=True) + 1e-5)
            r_palette_arc = float(np.clip(float(np.mean(np.std(rgb_norm, axis=0))) / 0.085, 0.0, 1.0))
        else:
            r_palette_arc = 0.5

        if embs.shape[0] >= 2:
            gram = embs @ embs.T
            off_diag = gram[~np.eye(embs.shape[0], dtype=bool)]
            mean_pair_cos = float(np.mean(off_diag))
            ch_div = float(np.clip((0.92 - mean_pair_cos) / 0.18, 0.0, 1.0))
        else:
            mean_pair_cos = 1.0
            ch_div = 0.5

        visual_craft = float(
            np.clip(
                0.20 * abs_bank
                + 0.16 * rel_bank
                + 0.18 * r_style_spec
                + 0.16 * r_text
                + 0.14 * r_chiaroscuro
                + 0.08 * ch_div
                + 0.08 * r_palette_arc,
                0.0,
                1.0,
            )
        )
        out = {
            "mean_pos_cos": round(mean_pos, 4),
            "mean_neg_cos": round(mean_neg, 4),
            "anti_margin": round(anti_margin, 4),
            "style_margin": round(style_margin, 4),
            "r_style_spec": round(r_style_spec, 4),
            "r_text_style": round(r_text, 4),
            "r_chiaroscuro": round(r_chiaroscuro, 4),
            "r_palette_arc": round(r_palette_arc, 4),
            "chapter_diversity": round(ch_div, 4),
            "visual_craft_score": round(visual_craft, 4),
        }
        if not all(np.isfinite(v) for v in out.values()):
            raise RuntimeError(f"Non-finite v3 visual craft output: {out}")
        return out

    @modal.method()
    def extract_clap_timbres(
        self,
        wavs_b64: dict[str, str],
        timbre_prompts: list[tuple[str, str]],
        top_k: int = 6,
    ) -> dict[str, list[tuple[str, float]]]:
        """Score WAV slices against musical timbre descriptors using LAION-CLAP Unfused on GPU."""
        import librosa
        import numpy as np
        import torch

        if not wavs_b64 or not timbre_prompts:
            return {}
        names = [p[0] for p in timbre_prompts]
        texts = [p[1] for p in timbre_prompts]
        t_key = tuple(texts)

        decoded: list[tuple[str, np.ndarray]] = []
        for k, b64 in wavs_b64.items():
            if not b64:
                continue
            with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                tmp.write(base64.b64decode(b64))
                tmp.flush()
                y, _ = librosa.load(tmp.name, sr=48000, mono=True)
            if y.size > 0 and np.isfinite(y).all():
                decoded.append((k, y))
        if not decoded:
            return {}

        with self._inference_lock, torch.inference_mode():
            if t_key not in self._clap_text_cache:
                tin = self.clap_proc(text=texts, return_tensors="pt", padding=True).to(self.device)
                t_out = self.clap_model.get_text_features(**tin)
                t_emb = torch.nn.functional.normalize(
                    (t_out.pooler_output if hasattr(t_out, "pooler_output") else t_out).float(), dim=-1
                )
                self._clap_text_cache[t_key] = t_emb
            t_emb = self._clap_text_cache[t_key]

            ain = self.clap_proc(
                audio=[y for _, y in decoded], sampling_rate=48000, return_tensors="pt", padding=True
            ).to(self.device)
            a_out = self.clap_model.get_audio_features(**ain)
            a_emb = torch.nn.functional.normalize(
                (a_out.pooler_output if hasattr(a_out, "pooler_output") else a_out).float(), dim=-1
            )
            sims = (a_emb @ t_emb.T).cpu().numpy()

        result: dict[str, list[tuple[str, float]]] = {}
        for idx, (sec_key, _) in enumerate(decoded):
            row = sims[idx]
            order = np.argsort(row)[::-1][:top_k]
            result[sec_key] = [(names[j], round(float(row[j]), 4)) for j in order]
        return result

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
