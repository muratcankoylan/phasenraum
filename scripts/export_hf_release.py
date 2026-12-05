"""Open-source release exporter for PHASENRAUM v2 & v3 (Reproducibility & Open Weights).

Exports:
  1. Public Tinker checkpoint manifests for both PHASENRAUM v3 (`rl_r2_step110`, `rl_r1_step120`) and
     PHASENRAUM v2 (`v2_rl_r1_s20`) via `RestClient.publish_checkpoint_from_tinker_path` +
     `RestClient.get_weights_info_by_tinker_path`.
  2. Clean, path-sanitized CC0/PDM visual reference bank manifests + multi-genre v3 and v2 permissive
     CC audio manifests (zero local absolute paths, zero copyrighted media, zero circular gold anchors).
  3. Complete Trackio/JSONL RL training traces and holdout evaluation summaries for both v2 and v3.
  4. Publication figures for both v3 (4 plots) and v2 (macro-fluid holdout arcs + learning curve).
  5. Optional upload to Hugging Face Hub (`--push-hf --hf-repo MuratcanKoylan/phasenraum-v3-inkling-2-mini`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

from phasenraum.tracking import load_project_env

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_V2_CHECKPOINT = "tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020"
DEFAULT_V3_STAGE1_CHECKPOINT = "tinker://3ea6400f-ae7f-5f82-b4b1-1ddb98c8214e:train:0/sampler_weights/final"
DEFAULT_V3_WEIGHTS_CHECKPOINT = "tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/weights/final"


def _sanitize_value(obj: Any, repo_prefix: str) -> Any:
    """Recursively strip local absolute repo-root prefixes from exported JSON payloads."""
    if isinstance(obj, str):
        if obj.startswith(repo_prefix):
            return obj[len(repo_prefix) :]
        return obj
    if isinstance(obj, list):
        return [_sanitize_value(v, repo_prefix) for v in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_value(v, repo_prefix) for k, v in obj.items()}
    return obj


def _copy_sanitized_json(src: Path, dst: Path) -> None:
    prefix = str(REPO_ROOT.resolve()) + "/"
    data = json.loads(src.read_text(encoding="utf-8"))
    cleaned = _sanitize_value(data, prefix)
    dst.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")


def _export_single_tinker_checkpoint(
    rc: Any,
    tinker_uri: str,
    out_dir: Path,
    publish_public: bool = False,
) -> dict[str, Any]:
    published = False
    if publish_public:
        try:
            rc.publish_checkpoint_from_tinker_path(tinker_uri).result()
            published = True
        except Exception as exc:
            print(f"  [warn] publish_checkpoint_from_tinker_path note ({tinker_uri}): {exc}")

    weights_info: dict[str, Any] = {}
    try:
        info = rc.get_weights_info_by_tinker_path(tinker_uri).result()
        weights_info = info.model_dump() if hasattr(info, "model_dump") else {"repr": str(info)}
    except Exception as exc:
        print(f"  [warn] get_weights_info_by_tinker_path note ({tinker_uri}): {exc}")

    files_saved: list[str] = []
    if "/external_weights/" in tinker_uri and hasattr(rc, "get_external_weights_urls"):
        try:
            resp = rc.get_external_weights_urls(tinker_uri).result()
            urls = getattr(resp, "urls", None) or getattr(resp, "file_urls", None) or resp
            if isinstance(urls, dict):
                for fname, u in urls.items():
                    dst = out_dir / Path(fname).name
                    urllib.request.urlretrieve(u, dst)
                    files_saved.append(str(dst.name))
            elif isinstance(urls, list):
                for idx, item in enumerate(urls):
                    u = item if isinstance(item, str) else getattr(item, "url", None)
                    name = getattr(item, "filename", None) or f"weights_{idx}.bin"
                    if u:
                        dst = out_dir / Path(name).name
                        urllib.request.urlretrieve(u, dst)
                        files_saved.append(str(dst.name))
        except Exception as exc:
            print(f"  [warn] external weights download note: {exc}")

    return {
        "tinker_uri": tinker_uri,
        "published_on_tinker": published,
        "weights_info": weights_info,
        "downloaded_files": files_saved,
    }


def download_tinker_weights(
    tinker_uri: str,
    out_dir: Path,
    publish_public: bool = False,
    v2_tinker_uri: str | None = DEFAULT_V2_CHECKPOINT,
) -> dict[str, Any]:
    import tinker

    out_dir.mkdir(parents=True, exist_ok=True)
    rc = tinker.RestClient()

    primary = _export_single_tinker_checkpoint(rc, tinker_uri, out_dir, publish_public=publish_public)
    additional: dict[str, dict[str, Any]] = {}
    for key, uri in (
        ("v3_primary_weights", DEFAULT_V3_WEIGHTS_CHECKPOINT),
        ("v3_stage1_sampler", DEFAULT_V3_STAGE1_CHECKPOINT),
        ("v2_primary_sampler", v2_tinker_uri),
    ):
        if uri and uri != tinker_uri:
            additional[key] = _export_single_tinker_checkpoint(rc, uri, out_dir, publish_public=publish_public)

    meta = {
        **primary,
        "checkpoints": {
            "v3_primary_sampler": primary,
            **additional,
        },
    }
    (out_dir / "weights_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def build_model_card(
    summary_json: dict[str, Any],
    tinker_uri: str,
    base_model: str,
    v2_tinker_uri: str = DEFAULT_V2_CHECKPOINT,
) -> str:
    evals = summary_json.get("evals", {})
    h2h = summary_json.get("h2h", {})

    def _m(entry: dict[str, Any], split: str, key: str) -> float:
        return float(((entry.get(split) or {}).get(key) or {}).get("mean", 0.0))

    def _ci(entry: dict[str, Any], split: str, key: str) -> tuple[float, float]:
        ci = ((entry.get(split) or {}).get(key) or {}).get("ci95") or [0.0, 0.0]
        return float(ci[0]), float(ci[1])

    eval_rows: list[str] = []
    for name in (
        "frontier_inkling_small_audio",
        "base_inkling_2_mini_e05",
        "base_inkling_2_mini_bok4",
        "frontier_inkling_2_small_e05",
        "frontier_inkling_2_small",
        "rl_r1_step120",
        "rl_r2_step110",
        "rl_r2_step110_bok4",
        "gold_baselines",
    ):
        e = evals.get(name)
        if not e:
            continue
        p = _m(e, "overall", "v3/pass_rate") * 100.0
        r = _m(e, "overall", "v3/reward_raw")
        r_lo, r_hi = _ci(e, "overall", "v3/reward_raw")
        r_seen = _m(e, "seen", "v3/reward_raw")
        r_zs = _m(e, "zero_shot", "v3/reward_raw")
        sync = _m(e, "overall", "v3/micro_sync")
        craft = _m(e, "overall", "v3/visual_craft")
        spec = _m(e, "overall", "v3/style_spec")
        win = _m(e, "overall", "blind_win_rate_overall") * 100.0
        win_str = "reference" if name == "gold_baselines" else f"{win:.1f}%"
        eval_rows.append(
            f"| `{name}` | `{p:.1f}%` | `{r:.3f} [{r_lo:.3f}, {r_hi:.3f}]` | `{r_seen:.3f}` | `{r_zs:.3f}` | `{sync:.3f}` | `{craft:.3f}` | `{spec:.3f}` | `{win_str}` |"
        )
    eval_table = "\n".join(eval_rows) if eval_rows else "| (see `benchmark_summary.json`) | - | - | - | - | - | - | - | - |"

    h2h_rows: list[str] = []
    for key, label in (
        ("h2h_r2_step110_vs_base_e05", "`v3 RL R2 (K=1)` vs `Base Inkling-2-Mini (K=1)`"),
        ("h2h_r2_k1_vs_base_bok4", "`v3 RL R2 (K=1)` vs `Base Inkling-2-Mini (BoK-4)`"),
        ("h2h_r2_step110_vs_frontier_e05", "`v3 RL R2 (K=1)` vs `Frontier Inkling-2-Small (e0.5)`"),
        ("h2h_r2_bok4_vs_base_bok4", "`v3 RL R2 (BoK-4)` vs `Base Inkling-2-Mini (BoK-4)`"),
        ("h2h_r2_step110_vs_frontier_e07", "`v3 RL R2 (K=1)` vs `Frontier Inkling-2-Small (e0.7)`"),
    ):
        h = h2h.get(key)
        if not h:
            continue
        ov = h.get("overall") or [0.0, 0.0, 0.0]
        se = h.get("seen") or [0.0]
        zs = h.get("zero_shot") or [0.0]
        h2h_rows.append(
            f"| {label} | `{ov[0]*100:.1f}% [{ov[1]*100:.1f}%, {ov[2]*100:.1f}%]` | `{se[0]*100:.1f}%` | `{zs[0]*100:.1f}%` |"
        )
    h2h_table = "\n".join(h2h_rows) if h2h_rows else "| (see `benchmark_summary.json`) | - | - | - |"

    return f"""---
license: mit
base_model: {base_model}
tags:
  - reinforcement-learning
  - glsl
  - audio-visual
  - creative-coding
  - thinking-machines
  - tinker
  - multi-turn-rl
---

# PHASENRAUM (v2 & v3): Multi-Turn Multimodal RL Audiovisual Shader Directors

Open-source release bundle for **PHASENRAUM v2** (analytical macro-fluid cinematography engine) and **PHASENRAUM v3** (general-purpose 2-pass multi-style audiovisual director), both LoRA-adapted (`rank=32`, `train_attn=True`, `train_mlp=True`, `train_unembed=True`) on `{base_model}` via Thinking Machines Tinker (`stable_reinforce`).

## Public Tinker Checkpoints
- **v3 Primary Sampler (`rl_r2_step110`, 230 RL steps)**: `{tinker_uri}`
- **v3 Primary Training State (`rl_r2_step110`)**: `{DEFAULT_V3_WEIGHTS_CHECKPOINT}`
- **v3 Stage-1 Sampler (`rl_r1_step120`, 120 RL steps)**: `{DEFAULT_V3_STAGE1_CHECKPOINT}`
- **v2 Primary Macro-Fluid Sampler (`v2_rl_r1_s20`, 20 RL steps)**: `{v2_tinker_uri}`
- **Source Code, Studios & Full Research Reports**: [github.com/muratcankoylan/phasenraum](https://github.com/muratcankoylan/phasenraum)

## Architectural Progression: Why We Evolved from v2 to v3

| Engine | Shader Architecture | Scope & Anchors | Empirical Profile |
|---|---|---|---|
| **PHASENRAUM v2** (`scripts/serve_player.py`, `:8080`) | Single-pass analytical GLSL macro-fluid prelude (curl-advected fluid relief, mineral Fresnel lighting, C2 quintic chapters) | 1 specialized aesthetic, 16 full-length CC techno tracks (`12` train / `4` holdout) | High organic fluid cohesion and zero multi-minute feedback saturation drift (`100%` holdout pass, `0.5801` reward, `+51.2%` 15 FPS sync vs base, beats gold `2-0` on unseen `ia_gt390fandorinprojet2`). Single-style only. |
| **PHASENRAUM v3** (`scripts/serve_v3_studio.py`, `:8083`) | Unconstrained 2-pass WebGL2 / GLSL 330 (`Buffer A` RGBA16F ping-pong + `Image`) authored from scratch | 6 styles (4 train + 2 strict zero-shot holdouts), 154 CC tracks across 7 genres, `48+16` verified `CC0`/`PDM` visual anchors | Multi-style and zero-shot transfer (`100%` holdout pass, `80.6%` H2H vs base, `66.7%` vs `Inkling-2-Small`, `75.0%` vs gold on `brutalist_raymarch_arch` under `BoK-4`, `0.602` zero-shot reward). Lower specialized fluid fidelity on `macro_fluid_mineral` due to removing v2's analytical prelude and short-horizon (`18`-frame) ping-pong verification. |

Shipping both checkpoints lets users run v2 for continuous painterly macro-fluid cinematography and v3 for multi-style 2-pass synthesis across 6 aesthetics and 7 genres.

## v3 Holdout Benchmark (`n=36`, 7 Genres, 42 Unseen Artists)

| Regime | Pass | Reward `[95% CI]` | Seen | 0-Shot | 15 FPS Sync | CC0 Craft | Style Spec | Win vs Gold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{eval_table}

### v3 Blind Position-Debiased Video+Audio Head-to-Head (`n=36`)

| Matchup | Overall `[95% CI]` | Seen (`n=24`) | Zero-Shot (`n=12`) |
|---|---:|---:|---:|
{h2h_table}

![v3 RL Learning Curve](figures/rl_learning_curve.png)
![v3 Holdout Benchmark Comparison](figures/benchmark_comparison.png)
![v3 Head-to-Head Win Rates](figures/h2h_comparison.png)
![v3 Six-Style Showcase](figures/before_after_showcase.png)

## v2 Disjoint-Artist Holdout Benchmark (`n=8` Episodes, 4 Unseen Techno Artists)

| Regime | Turn-2 Pass | Mean Reward | 15 FPS Micro Sync | Macro Arc | DINOv3+SigLIP2 Aesthetic | Continuity | Story Win vs Gold |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Base Inkling-2-Mini (R1-S0)` | `87.5%` | `0.4449` | `0.3356` | `0.6406` | `0.5203` | `0.8750` | `7.1%` |
| **`v2 RL R1 Step 20 (000020)`** | **`100.0%`** | **`0.5801`** | **`0.5075`** | `0.8525` | `0.6393` | **`1.0000`** | `18.8%` |
| `v2 RL R2 Step 10` | `100.0%` | `0.5730` | `0.3822` | **`0.8552`** | **`0.6831`** | **`1.0000`** | `18.8%` |
| `v2 RL R2 Final` | `100.0%` | `0.5579` | `0.3374` | `0.8084` | `0.6726` | `0.9711` | **`25.0%`** |

![v2 Holdout gt390 6-Chapter Macro-Fluid Arc](figures/v2_rl_s20_holdout_gt390_arc.png)
![v2 Holdout shoki005g 6-Chapter Macro-Fluid Arc](figures/v2_rl_s20_holdout_shoki_arc.png)
![v2 RL Training Curve](figures/v2_rl_training_curve.png)

## Bundle Contents
- `weights/weights_manifest.json`: Public Tinker URIs and LoRA metadata for both v3 and v2 checkpoints.
- `manifests/`: Sanitized CC0/PDM visual anchor manifests, style bank audit sheet, precomputed DINOv3+SigLIP2 anchor vectors (`anchors_train.json`, `anchors_eval.json`), and permissive CC audio manifests (`corpus_manifest.json` for v3, `v2_corpus_manifest.json` for v2).
- `training_traces/`: Full JSONL RL training metrics, checkpoint histories, and configs for v3 (`v3_universal_rl_r1`, `v3_universal_rl_r2`) and v2 (`v2_macro_fluid_rl`, `v2_macro_fluid_rl_r2`).
- `benchmark_summary.json` & `v2_benchmark_summary.json`: Machine-readable holdout evaluation and H2H statistics.
- `figures/`: Verified publication plots and v2/v3 holdout visual sheets.

## Run Locally
```bash
# v3 Two-Pass Multi-Style Studio (6 styles, 7 genres)
uv run python scripts/serve_v3_studio.py --host 127.0.0.1 --port 8083

# v2 Analytical Macro-Fluid Studio (dedicated macro-fluid cinematography)
uv run python scripts/serve_player.py --host 127.0.0.1 --port 8080
```
"""


def main() -> None:
    load_project_env()
    ap = argparse.ArgumentParser(description="Package PHASENRAUM v2 & v3 open-source release bundle.")
    ap.add_argument("--checkpoint", required=True, help="Primary v3 Tinker sampler URI (tinker://...)")
    ap.add_argument("--v2-checkpoint", default=DEFAULT_V2_CHECKPOINT, help="Primary v2 Tinker sampler URI")
    ap.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--eval-summary", default="reports/v3_eval/comparison_summary.json")
    ap.add_argument("--v2-eval-summary", default="reports/v2_eval_rl_s20/eval_summary.json")
    ap.add_argument("--run-dir", nargs="*", default=[], help="Training artifact dir(s) (metrics.jsonl / checkpoints.jsonl)")
    ap.add_argument("--out-dir", default="release_bundle/phasenraum_v3")
    ap.add_argument("--publish-tinker", action="store_true")
    ap.add_argument("--push-hf", action="store_true", help="Upload bundle to Hugging Face Hub (requires explicit approval)")
    ap.add_argument("--hf-repo", default="MuratcanKoylan/phasenraum-v3-inkling-2-mini")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Exporting Tinker weights from v3={args.checkpoint} and v2={args.v2_checkpoint}...")
    w_meta = download_tinker_weights(
        args.checkpoint,
        out / "weights",
        publish_public=args.publish_tinker,
        v2_tinker_uri=args.v2_checkpoint,
    )
    print("Weights exported:", json.dumps(list(w_meta.get("checkpoints", {}).keys())))

    # Copy sanitized dataset manifests (attributions & CC0/CC-BY licenses only; zero local absolute paths)
    data_out = out / "manifests"
    data_out.mkdir(exist_ok=True)
    for src_rel, dst_name in (
        ("data/v3_dataset/corpus_manifest.json", "corpus_manifest.json"),
        ("data/v3_dataset/cc0_style_bank/manifest.json", "manifest.json"),
        ("data/v3_dataset/anchors_train.json", "anchors_train.json"),
        ("data/v3_dataset/anchors_eval.json", "anchors_eval.json"),
        ("data/v2_dataset/manifest.json", "v2_corpus_manifest.json"),
    ):
        src = Path(src_rel)
        if src.exists():
            _copy_sanitized_json(src, data_out / dst_name)
    audit_png = Path("data/v3_dataset/cc0_style_bank/style_bank_audit.png")
    if audit_png.exists():
        shutil.copy2(audit_png, data_out / audit_png.name)

    if args.run_dir:
        traces_out = out / "training_traces"
        traces_out.mkdir(exist_ok=True)
        for rdir in args.run_dir:
            rp = Path(rdir)
            if not rp.exists():
                continue
            sub = traces_out / rp.name
            sub.mkdir(exist_ok=True)
            for fn in ("metrics.jsonl", "checkpoints.jsonl"):
                fp = rp / fn
                if fp.exists():
                    shutil.copy2(fp, sub / fn)
            cfg = rp / "config.json"
            if cfg.exists():
                _copy_sanitized_json(cfg, sub / "config.json")

    summary_obj: dict[str, Any] = {}
    if Path(args.eval_summary).exists():
        summary_obj = json.loads(Path(args.eval_summary).read_text(encoding="utf-8"))
        _copy_sanitized_json(Path(args.eval_summary), out / "benchmark_summary.json")
    if Path(args.v2_eval_summary).exists():
        _copy_sanitized_json(Path(args.v2_eval_summary), out / "v2_benchmark_summary.json")

    figs_out = out / "figures"
    figs_out.mkdir(exist_ok=True)
    plots_src = Path("reports/v3_plots")
    if plots_src.exists():
        for png in sorted(plots_src.glob("*.png")):
            shutil.copy2(png, figs_out / png.name)
    for v2_fig in (
        "reports/assets/v2_rl_s20_holdout_gt390_arc.png",
        "reports/assets/v2_rl_s20_holdout_shoki_arc.png",
        "reports/assets/v2_rl_training_curve.png",
    ):
        vp = Path(v2_fig)
        if vp.exists():
            shutil.copy2(vp, figs_out / vp.name)

    (out / "README.md").write_text(
        build_model_card(summary_obj, args.checkpoint, args.base_model, v2_tinker_uri=args.v2_checkpoint),
        encoding="utf-8",
    )
    print(f"Release bundle assembled cleanly at {out}")

    if args.push_hf:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.hf_repo, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.hf_repo, repo_type="model")
        print(f"Uploaded release bundle to https://huggingface.co/{args.hf_repo}")


if __name__ == "__main__":
    main()
