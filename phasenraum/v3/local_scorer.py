"""Self-contained local PyTorch drop-in neural scorer (DINOv3 + SigLIP2 + LAION-CLAP) for zero-Modal reproduction."""

from __future__ import annotations

import base64
import io
import tempfile
import threading
from typing import Any

import numpy as np
from PIL import Image


class LocalV3NeuralScorer:
    """Drop-in local replacement for Modal `phasenraum-scorer` (runs on CUDA, MPS, or CPU)."""

    def __init__(self, device: str | None = None, load_clap: bool = True) -> None:
        import timm
        import torch
        from transformers import AutoModel, AutoProcessor, ClapModel, ClapProcessor

        self._lock = threading.Lock()
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = device
        self.siglip_dtype = (
            torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        )

        self.dinov3 = (
            timm.create_model("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0)
            .to(device=self.device, dtype=torch.float32)
            .eval()
        )
        cfg = timm.data.resolve_model_data_config(self.dinov3)
        self.dinov3_tf = timm.data.create_transform(**cfg, is_training=False)

        self.siglip_proc = AutoProcessor.from_pretrained("google/siglip2-so400m-patch14-384")
        self.siglip = AutoModel.from_pretrained(
            "google/siglip2-so400m-patch14-384", dtype=self.siglip_dtype
        ).to(self.device).eval()

        self.clap_proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused") if load_clap else None
        self.clap = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(self.device).eval() if load_clap else None
        self._text_cache: dict[tuple[str, ...], Any] = {}
        self._clap_cache: dict[tuple[str, ...], Any] = {}

    @staticmethod
    def _decode(images_b64: list[str]) -> list[Image.Image]:
        out = []
        for b in images_b64:
            with Image.open(io.BytesIO(base64.b64decode(b))) as im:
                out.append(im.convert("RGB"))
        return out

    def embed_images_style(self, images_b64: list[str]) -> list[list[float]]:
        import torch

        imgs = self._decode(images_b64)
        with self._lock, torch.inference_mode():
            db = torch.stack([self.dinov3_tf(im) for im in imgs]).to(device=self.device, dtype=torch.float32)
            df = torch.nn.functional.normalize(self.dinov3(db).float(), dim=-1)
            si = self.siglip_proc(images=imgs, return_tensors="pt").to(self.device)
            if "pixel_values" in si:
                si["pixel_values"] = si["pixel_values"].to(dtype=self.siglip_dtype)
            so = self.siglip.get_image_features(**si)
            sf = torch.nn.functional.normalize(
                (so.pooler_output if hasattr(so, "pooler_output") else so).float(), dim=-1
            )
            fused = torch.nn.functional.normalize(torch.cat([df, sf], dim=-1), dim=-1)
            return fused.cpu().numpy().astype(np.float32).tolist()

    def score_v3_visual_craft(
        self,
        chapter_images_b64: list[str],
        style_pos_vecs: list[list[float]],
        neg_bank_vecs: list[list[float]],
        other_style_centroids: list[list[float]],
        pos_text_prompts: list[str],
        neg_text_prompts: list[str],
    ) -> dict[str, float]:
        import torch

        imgs = self._decode(chapter_images_b64)
        text_key = tuple(pos_text_prompts) + ("||",) + tuple(neg_text_prompts)
        all_prompts = list(pos_text_prompts) + list(neg_text_prompts)

        with self._lock, torch.inference_mode():
            db = torch.stack([self.dinov3_tf(im) for im in imgs]).to(device=self.device, dtype=torch.float32)
            df = torch.nn.functional.normalize(self.dinov3(db).float(), dim=-1)
            si = self.siglip_proc(images=imgs, return_tensors="pt").to(self.device)
            if "pixel_values" in si:
                si["pixel_values"] = si["pixel_values"].to(dtype=self.siglip_dtype)
            so = self.siglip.get_image_features(**si)
            sf = torch.nn.functional.normalize(
                (so.pooler_output if hasattr(so, "pooler_output") else so).float(), dim=-1
            )
            fused = torch.nn.functional.normalize(torch.cat([df, sf], dim=-1), dim=-1)
            if text_key not in self._text_cache:
                ti = self.siglip_proc(
                    text=all_prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
                ).to(self.device)
                to = self.siglip.get_text_features(**ti)
                tf = torch.nn.functional.normalize(
                    (to.pooler_output if hasattr(to, "pooler_output") else to).float(), dim=-1
                )
                self._text_cache[text_key] = tf
            txt_np = (sf @ self._text_cache[text_key].T).mean(dim=0).cpu().numpy().astype(np.float32)
            embs = fused.cpu().numpy().astype(np.float32)

        pos_mat = np.asarray(style_pos_vecs, dtype=np.float32)
        pos_mat = pos_mat / np.maximum(1e-8, np.linalg.norm(pos_mat, axis=1, keepdims=True))
        neg_mat = np.asarray(neg_bank_vecs, dtype=np.float32)
        neg_mat = neg_mat / np.maximum(1e-8, np.linalg.norm(neg_mat, axis=1, keepdims=True))

        k = min(3, pos_mat.shape[0])
        mean_pos = float(np.mean(np.sort(embs @ pos_mat.T, axis=1)[:, -k:].mean(axis=1)))
        mean_neg = float(np.mean((embs @ neg_mat.T).max(axis=1)))
        anti_margin = mean_pos - mean_neg

        mean_emb = embs.mean(axis=0)
        mean_emb = mean_emb / max(1e-8, float(np.linalg.norm(mean_emb)))
        pos_cent = pos_mat.mean(axis=0)
        pos_cent = pos_cent / max(1e-8, float(np.linalg.norm(pos_cent)))
        tgt_cent_cos = float(np.dot(mean_emb, pos_cent))
        if other_style_centroids:
            omat = np.asarray(other_style_centroids, dtype=np.float32)
            omat = omat / np.maximum(1e-8, np.linalg.norm(omat, axis=1, keepdims=True))
            style_margin = tgt_cent_cos - float(np.max(omat @ mean_emb))
            r_style_spec = float(np.clip((style_margin + 0.03) / 0.18, 0.0, 1.0))
        else:
            style_margin = tgt_cent_cos
            r_style_spec = float(np.clip((tgt_cent_cos - 0.35) / 0.40, 0.0, 1.0))

        abs_bank = float(np.clip((mean_pos - 0.38) / 0.36, 0.0, 1.0))
        rel_bank = float(np.clip((anti_margin + 0.01) / 0.24, 0.0, 1.0))
        n_pos = len(pos_text_prompts)
        txt_pos = float(np.max(txt_np[:n_pos])) if n_pos > 0 else 0.0
        txt_neg = float(np.max(txt_np[n_pos:])) if len(txt_np) > n_pos else 0.0
        r_text = float(np.clip(((txt_pos - txt_neg) + 0.015) / 0.13, 0.0, 1.0))

        chiaro, rgbs = [], []
        for im in imgs:
            arr = np.asarray(im, dtype=np.float32) / 255.0
            rgbs.append(arr.mean(axis=(0, 1)))
            luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
            p10, p95, ml = float(np.percentile(luma, 10)), float(np.percentile(luma, 95)), float(np.mean(luma))
            chiaro.append(
                0.42 * float(np.clip((p95 - p10) / 0.45, 0.0, 1.0))
                + 0.36 * float(np.clip(1.0 - max(0.0, p10 - 0.14) / 0.28, 0.0, 1.0))
                + 0.22 * float(np.clip(1.0 - max(0.0, ml - 0.48) / 0.24, 0.0, 1.0))
            )
        r_chiaro = float(np.mean(chiaro))
        rgb_mat = np.stack(rgbs, axis=0)
        rgb_norm = rgb_mat / (np.linalg.norm(rgb_mat, axis=1, keepdims=True) + 1e-5)
        r_pal = float(np.clip(float(np.mean(np.std(rgb_norm, axis=0))) / 0.085, 0.0, 1.0)) if len(rgbs) >= 2 else 0.5
        if embs.shape[0] >= 2:
            gram = embs @ embs.T
            ch_div = float(np.clip((0.92 - float(np.mean(gram[~np.eye(embs.shape[0], dtype=bool)]))) / 0.18, 0.0, 1.0))
        else:
            ch_div = 0.5

        vc = float(
            np.clip(
                0.20 * abs_bank + 0.16 * rel_bank + 0.18 * r_style_spec + 0.16 * r_text
                + 0.14 * r_chiaro + 0.08 * ch_div + 0.08 * r_pal,
                0.0, 1.0,
            )
        )
        return {
            "mean_pos_cos": round(mean_pos, 4),
            "mean_neg_cos": round(mean_neg, 4),
            "anti_margin": round(anti_margin, 4),
            "style_margin": round(style_margin, 4),
            "r_style_spec": round(r_style_spec, 4),
            "r_text_style": round(r_text, 4),
            "r_chiaroscuro": round(r_chiaro, 4),
            "r_palette_arc": round(r_pal, 4),
            "chapter_diversity": round(ch_div, 4),
            "visual_craft_score": round(vc, 4),
        }

    def extract_clap_timbres(
        self, wavs_b64: dict[str, str], timbre_prompts: list[tuple[str, str]], top_k: int = 6
    ) -> dict[str, list[tuple[str, float]]]:
        import librosa
        import torch

        if self.clap is None or self.clap_proc is None:
            return {}
        names = [p[0] for p in timbre_prompts]
        texts = [p[1] for p in timbre_prompts]
        t_key = tuple(texts)
        decoded = []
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
        with self._lock, torch.inference_mode():
            if t_key not in self._clap_cache:
                ti = self.clap_proc(text=texts, return_tensors="pt", padding=True).to(self.device)
                to = self.clap.get_text_features(**ti)
                self._clap_cache[t_key] = torch.nn.functional.normalize(
                    (to.pooler_output if hasattr(to, "pooler_output") else to).float(), dim=-1
                )
            te = self._clap_cache[t_key]
            ai = self.clap_proc(audio=[y for _, y in decoded], sampling_rate=48000, return_tensors="pt", padding=True).to(self.device)
            ao = self.clap.get_audio_features(**ai)
            ae = torch.nn.functional.normalize(
                (ao.pooler_output if hasattr(ao, "pooler_output") else ao).float(), dim=-1
            )
            sims = (ae @ te.T).cpu().numpy()
        return {
            sec: [(names[j], round(float(sims[idx][j]), 4)) for j in np.argsort(sims[idx])[::-1][:top_k]]
            for idx, (sec, _) in enumerate(decoded)
        }
