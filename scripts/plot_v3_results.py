"""Generate publication-grade PHASENRAUM v3 learning curves, benchmark comparisons, and visual grids."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = "#08090d"
PANEL = "#0e1118"
GRID = "#1f2533"
TEXT = "#e6eaf2"
MUTED = "#8c96ab"
CYAN = "#22d3ee"
AMBER = "#f59e0b"
EMERALD = "#10b981"
ROSE = "#f43f5e"
VIOLET = "#a78bfa"
SLATE = "#64748b"


def _style_ax(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.8)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def _ema(arr: list[float], alpha: float = 0.22) -> np.ndarray:
    if not arr:
        return np.array([])
    out = np.zeros(len(arr), dtype=float)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def plot_learning_curve(metrics_paths: list[Path], out_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    stage_boundaries: list[int] = []
    step_offset = 0
    for idx_mp, mp in enumerate(metrics_paths):
        if not mp.exists():
            continue
        run_train: list[dict[str, Any]] = []
        run_eval: list[dict[str, Any]] = []
        for ln in mp.read_text().splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            if "env/all/reward/total" in d:
                d = dict(d)
                d["_global_step"] = int(d.get("step", len(run_train))) + step_offset
                run_train.append(d)
            if "test/env/all/reward/total" in d:
                d = dict(d)
                d["_global_step"] = int(d.get("step", 0)) + step_offset
                run_eval.append(d)
        if idx_mp > 0 and run_train and rows:
            stage_boundaries.append(step_offset)
        rows.extend(run_train)
        eval_rows.extend(run_eval)
        if run_train:
            step_offset = run_train[-1]["_global_step"] + 1

    if not rows:
        print("No RL training rows found yet; skipping learning curve.")
        return

    steps = [r["_global_step"] for r in rows]
    rew = [float(r.get("env/all/reward/total", 0.0)) for r in rows]
    pass_r = [float(r.get("env/all/v3/pass_rate", 0.0)) * 100.0 for r in rows]
    t1_r = [float(r.get("env/all/v3/t1_pass_rate", 0.0)) * 100.0 for r in rows]
    sync = [float(r.get("env/all/v3/micro_sync", 0.0)) for r in rows]
    craft = [float(r.get("env/all/v3/visual_craft", 0.0)) for r in rows]
    spec = [float(r.get("env/all/v3/style_spec", 0.0)) for r in rows]
    j_win = [float(r.get("env/all/v3/judge_win", 0.0)) * 100.0 for r in rows]
    j_sc = [float(r.get("env/all/v3/judge_score", 0.0)) for r in rows]
    jac = [float(r.get("env/all/v3/group_max_jaccard", 0.0)) for r in rows]
    sg = [float(r.get("env/all/v3/sync_gate", 1.0)) for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), facecolor=BG)
    fig.suptitle(
        "PHASENRAUM v3: Multi-Style 2-Pass Audiovisual RL (Inkling-2-Mini + Video/Audio Inkling-Small Judge)",
        color=TEXT,
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    def _draw_stage_lines(target_ax: plt.Axes) -> None:
        for sb in stage_boundaries:
            target_ax.axvline(sb, color=VIOLET, linestyle="-.", linewidth=1.3, alpha=0.75)

    # Panel 1: Reward + Mid-training Holdout Eval
    ax = axes[0, 0]
    _style_ax(ax, "Composite Multiplicative Reward (Stage 1 -> Stage 2)", "Optimizer Step", "Reward [0..1]")
    _draw_stage_lines(ax)
    ax.plot(steps, rew, color=CYAN, alpha=0.28, linewidth=1.0)
    ax.plot(steps, _ema(rew), color=CYAN, linewidth=2.3, label="Train Reward (EMA)")
    if eval_rows:
        ev_s = [r["_global_step"] for r in eval_rows]
        ev_r = [float(r.get("test/env/all/reward/total", 0.0)) for r in eval_rows]
        ax.scatter(ev_s, ev_r, color=AMBER, s=46, zorder=5, label="Holdout Eval (6 Styles incl. 0-Shot)")
        ax.plot(ev_s, ev_r, color=AMBER, linestyle="--", linewidth=1.4, alpha=0.85)
    if stage_boundaries:
        ax.text(
            stage_boundaries[0] + 3,
            0.06,
            "Stage 2\n(Stricter Train Scale)",
            color=VIOLET,
            fontsize=8,
            fontweight="bold",
            transform=ax.get_xaxis_transform(),
            va="bottom",
        )
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="upper left")

    # Panel 2: Multi-Objective Pareto Health (Sync vs Craft vs Style Spec)
    ax = axes[0, 1]
    _style_ax(ax, "Pareto Coupling: Beat-Sync, Clean CC0 Craft & Style Specificity", "Optimizer Step", "Score [0..1]")
    _draw_stage_lines(ax)
    ax.plot(steps, _ema(sync), color=EMERALD, linewidth=2.2, label="15 FPS Micro Beat-Sync")
    ax.plot(steps, _ema(craft), color=VIOLET, linewidth=2.2, label="Clean CC0 Visual Craft")
    ax.plot(steps, _ema(spec), color=AMBER, linewidth=2.0, label="Style Specificity Margin")
    ax.plot(steps, _ema(sg), color=SLATE, linestyle=":", linewidth=1.5, label="Multiplicative Sync Gate")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5)

    # Panel 3: Blind Video+Audio Judge Win Rate vs Gold Baselines
    ax = axes[1, 0]
    _style_ax(ax, "Blind Video+Audio Judge vs Deterministic Gold Baselines", "Optimizer Step", "Win Rate (%)")
    _draw_stage_lines(ax)
    ax.plot(steps, j_win, color=ROSE, alpha=0.25, linewidth=1.0)
    ax.plot(steps, _ema(j_win), color=ROSE, linewidth=2.3, label="Blind Judge Win Rate vs Gold (%)")
    ax.axhline(50.0, color=MUTED, linestyle="--", linewidth=1.0, alpha=0.7, label="50% Parity vs Gold")
    if eval_rows:
        ev_s = [r["_global_step"] for r in eval_rows]
        ev_w = [float(r.get("test/env/all/v3/judge_win", 0.0)) * 100.0 for r in eval_rows]
        ax.scatter(ev_s, ev_w, color=AMBER, s=46, zorder=5, label="Holdout Eval Judge Win (%)")
    ax.set_ylim(-2, 102)
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5)

    # Panel 4: Compilation & Turn-1 Pass Rate + AST Diversity
    ax = axes[1, 1]
    _style_ax(ax, "2-Pass Reliability & Program Diversity (Anti-Collapse)", "Optimizer Step", "Pass Rate (%)")
    _draw_stage_lines(ax)
    ax.plot(steps, _ema(pass_r), color=CYAN, linewidth=2.2, label="Final 2-Turn GPU Pass Rate (%)")
    ax.plot(steps, _ema(t1_r), color=EMERALD, linewidth=2.0, label="Turn-1 First-Shot GPU Pass Rate (%)")
    ax.set_ylim(-2, 105)
    ax2 = ax.twinx()
    ax2.plot(steps, _ema(jac), color=AMBER, linestyle="--", linewidth=1.6, label="Group Max AST Jaccard (lower=diverse)")
    ax2.set_ylabel("Max AST Jaccard", color=AMBER, fontsize=8.5)
    ax2.tick_params(colors=AMBER, labelsize=8)
    ax2.set_ylim(0, 0.85)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.0, loc="center right")

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"Saved learning curve -> {out_path}")


def plot_benchmark_comparison(eval_specs: list[tuple[str, Path]], out_path: Path) -> None:
    loaded: list[tuple[str, dict[str, Any]]] = []
    for label, path in eval_specs:
        rp = path / "eval_report.json" if path.is_dir() else path
        if rp.exists():
            loaded.append((label, json.loads(rp.read_text())))

    if not loaded:
        print("No eval reports found; skipping benchmark plot.")
        return

    labels = [x[0] for x in loaded]
    n = len(labels)
    x = np.arange(n)

    def _get(rep: dict[str, Any], split_key: str, metric: str) -> tuple[float, float, float]:
        blk = (rep.get("summary") or {}).get(split_key, {})
        entry = blk.get(metric)
        if isinstance(entry, dict):
            val = float(entry.get("mean", 0.0))
            ci = entry.get("ci95")
            if isinstance(ci, list) and len(ci) == 2:
                return val, max(0.0, val - float(ci[0])), max(0.0, float(ci[1]) - val)
            return val, 0.0, 0.0
        return float(entry or 0.0), 0.0, 0.0

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.9), facecolor=BG)
    fig.suptitle(
        "PHASENRAUM v3 Holdout Benchmark (n=36 Disjoint-Artist Episodes Across 7 Genres: 24 Seen + 12 Zero-Shot Styles)",
        color=TEXT,
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    colors = [SLATE, ROSE, AMBER, VIOLET, CYAN, EMERALD][:n]

    # Subplot 1: Overall Composite Reward (Seen vs Zero-Shot)
    ax = axes[0]
    _style_ax(ax, "Composite Reward (Seen vs Zero-Shot Styles)", "", "Reward [0..1]")
    w = 0.36
    seen_vals = [_get(r, "seen_styles_unseen_songs", "v3/reward_raw")[0] for _, r in loaded]
    zs_vals = [_get(r, "zero_shot_holdout_styles_unseen_songs", "v3/reward_raw")[0] for _, r in loaded]
    ax.bar(x - w / 2, seen_vals, w, color=CYAN, alpha=0.88, label="4 Seen Styles (n=24)")
    ax.bar(x + w / 2, zs_vals, w, color=EMERALD, alpha=0.88, label="2 Zero-Shot Styles (n=12)")
    for i, (sv, zv) in enumerate(zip(seen_vals, zs_vals)):
        ax.text(i - w / 2, sv + 0.015, f"{sv:.2f}", ha="center", color=TEXT, fontsize=7.8)
        ax.text(i + w / 2, zv + 0.015, f"{zv:.2f}", ha="center", color=TEXT, fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=26, ha="right", color=TEXT, fontsize=8.2)
    ax.set_ylim(0, 0.95)
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5)

    # Subplot 2: Multi-Objective Balance (Sync vs Clean CC0 Craft vs Style Spec)
    ax = axes[1]
    _style_ax(ax, "Sync-Craft-Style Balance (Overall Holdout)", "", "Mean Score [0..1]")
    w3 = 0.25
    sync_v = [_get(r, "overall", "v3/micro_sync")[0] for _, r in loaded]
    craft_v = [_get(r, "overall", "v3/visual_craft")[0] for _, r in loaded]
    spec_v = [_get(r, "overall", "v3/style_spec")[0] for _, r in loaded]
    ax.bar(x - w3, sync_v, w3, color=EMERALD, label="15 FPS Micro Beat-Sync")
    ax.bar(x, craft_v, w3, color=VIOLET, label="Clean CC0 Craft")
    ax.bar(x + w3, spec_v, w3, color=AMBER, label="Style Specificity")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=26, ha="right", color=TEXT, fontsize=8.2)
    ax.set_ylim(0, 0.92)
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.2)

    # Subplot 3: Blind Video+Audio Judge Win Rate vs Deterministic Gold Baselines
    ax = axes[2]
    _style_ax(ax, "Blind Video+Audio Judge Win Rate vs Gold (95% CI)", "", "Win Rate (%)")
    judged = [(lbl, r) for lbl, r in loaded if r.get("mode") != "gold"]
    xj = np.arange(len(judged))
    win_vals, lo_err, hi_err = [], [], []
    for _, r in judged:
        v, lo, hi = _get(r, "overall", "blind_win_rate_overall")
        win_vals.append(v * 100.0)
        lo_err.append(lo * 100.0)
        hi_err.append(hi * 100.0)
    jcolors = [ROSE, AMBER, VIOLET, CYAN, EMERALD, "#38bdf8", "#f97316"][: len(judged)]
    bars = ax.bar(xj, win_vals, color=jcolors, alpha=0.9, yerr=[lo_err, hi_err], capsize=4, ecolor=TEXT)
    ax.axhline(50.0, color=MUTED, linestyle="--", linewidth=1.1, label="50% Parity vs Gold")
    for b, v, hi in zip(bars, win_vals, hi_err):
        ax.text(b.get_x() + b.get_width() / 2, v + hi + 2.5, f"{v:.1f}%", ha="center", color=TEXT, fontsize=8.5, fontweight="bold")
    ax.set_xticks(xj)
    ax.set_xticklabels([lbl for lbl, _ in judged], rotation=26, ha="right", color=TEXT, fontsize=8.2)
    ax.set_ylim(0, 100)
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.2)

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"Saved benchmark comparison -> {out_path}")


def plot_h2h_comparison(h2h_specs: list[tuple[str, Path]], out_path: Path) -> None:
    loaded: list[tuple[str, dict[str, Any]]] = []
    for label, path in h2h_specs:
        rp = path / "h2h_report.json" if path.is_dir() else path
        if rp.exists():
            loaded.append((label, json.loads(rp.read_text())))
    if not loaded:
        return

    n = len(loaded)
    y = np.arange(n)
    h = 0.25

    fig, ax = plt.subplots(figsize=(11.5, max(4.2, 1.35 * n + 1.8)), facecolor=BG)
    _style_ax(
        ax,
        "Blind Video+Audio Head-to-Head Win Rates (Position-Debiased Inkling-Small Judge, n=36, 95% CI)",
        "Win Rate (%)",
        "",
    )
    ax.axvline(50.0, color=MUTED, linestyle="--", linewidth=1.2, label="50% Parity")

    for offset, key, color, lbl in (
        (-h, "a_win_rate_overall", CYAN, "Overall (n=36)"),
        (0.0, "a_win_rate_seen", VIOLET, "4 Seen Styles (n=24)"),
        (h, "a_win_rate_zero_shot", EMERALD, "2 Zero-Shot Styles (n=12)"),
    ):
        means = [float(r[key][0]) * 100.0 for _, r in loaded]
        lo = [max(0.0, (float(r[key][0]) - float(r[key][1])) * 100.0) for _, r in loaded]
        hi = [max(0.0, (float(r[key][2]) - float(r[key][0])) * 100.0) for _, r in loaded]
        ax.barh(y + offset, means, h, color=color, alpha=0.88, xerr=[lo, hi], capsize=3, ecolor=TEXT, label=lbl)
        for yi, m, h_err in zip(y + offset, means, hi):
            ax.text(min(97.0, m + h_err + 1.4), yi, f"{m:.1f}%", va="center", color=TEXT, fontsize=8.2, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for lbl, _ in loaded], color=TEXT, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="lower right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"Saved H2H comparison -> {out_path}")


def build_before_after_grid(
    base_dir: Path,
    gold_dir: Path,
    rl_dir: Path,
    out_path: Path,
    max_rows: int = 6,
) -> None:
    rl_rep = json.loads((rl_dir / "eval_report.json").read_text())
    base_rep = json.loads((base_dir / "eval_report.json").read_text())
    gold_rep = json.loads((gold_dir / "eval_report.json").read_text())

    base_map = {e["key"]: e for e in base_rep["episodes"]}
    gold_map = {e["key"]: e for e in gold_rep["episodes"]}

    # Pick one highest-reward RL episode per distinct style (all 6 styles: 4 seen + 2 zero-shot)
    by_style: dict[str, list[dict[str, Any]]] = {}
    for e in rl_rep["episodes"]:
        if e.get("ok") and e.get("arc_sheet_path") and Path(e["arc_sheet_path"]).exists():
            by_style.setdefault(e["style_id"], []).append(e)

    picked: list[dict[str, Any]] = []
    for sid, items in sorted(by_style.items(), key=lambda kv: (kv[1][0].get("style_split", ""), kv[0])):
        items.sort(key=lambda x: float(x.get("reward", 0.0)), reverse=True)
        picked.append(items[0])
    picked = picked[:max_rows]
    if not picked:
        print("No valid RL episodes found for before/after grid.")
        return

    cell_w, cell_h = 480, 220
    hdr_h = 46
    row_lbl_h = 28
    pad = 12
    W = pad * 4 + cell_w * 3
    H = hdr_h + len(picked) * (cell_h + row_lbl_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (8, 9, 13))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    col_titles = [
        "Base Inkling-2-Mini (Untrained)",
        "Deterministic Gold Baseline",
        "PHASENRAUM v3 RL (Trained Inkling-2-Mini)",
    ]
    for ci, title in enumerate(col_titles):
        cx = pad + ci * (cell_w + pad)
        draw.text((cx + 8, 16), title, fill=(230, 234, 242), font=font)

    def _paste_arc(ep: dict[str, Any] | None, x0: int, y0: int) -> None:
        if ep and ep.get("arc_sheet_path") and Path(ep["arc_sheet_path"]).exists():
            im = Image.open(ep["arc_sheet_path"]).convert("RGB").resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
            m = ep.get("metrics") or {}
            j = ep.get("judge") or {}
            tag = (
                f"rew={float(ep.get('reward', 0)):.2f} | sync={float(m.get('v3/micro_sync', m.get('micro_sync', 0))):.2f} | "
                f"craft={float((ep.get('craft') or {}).get('visual_craft_score', 0)):.2f}"
            )
            if "win_score" in j:
                tag += f" | win={float(j['win_score'])*100:.0f}%"
            draw.rectangle([x0, y0 + cell_h - 20, x0 + cell_w, y0 + cell_h], fill=(8, 9, 13))
            draw.text((x0 + 6, y0 + cell_h - 16), tag, fill=(34, 211, 238), font=font)
        else:
            draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(24, 16, 20), outline=(120, 40, 50))
            err = (ep or {}).get("error") or "Failed compile / AST gate"
            draw.text((x0 + 12, y0 + cell_h // 2 - 8), f"FAILED: {str(err)[:58]}", fill=(244, 63, 94), font=font)

    for ri, ep in enumerate(picked):
        y_top = hdr_h + ri * (cell_h + row_lbl_h + pad)
        split_tag = "ZERO-SHOT HOLDOUT STYLE" if "holdout" in str(ep.get("style_split", "")) else "SEEN STYLE"
        raw_title = str(ep.get("song_title") or ep["song_id"])
        clean_title = "".join(ch for ch in raw_title if 32 <= ord(ch) < 127).strip() or ep["song_id"]
        row_title = f"[{split_tag}] {ep['style_id']}  |  {ep['genre'].upper()}  |  {clean_title[:60]}"
        draw.text((pad + 4, y_top + 6), row_title, fill=(245, 158, 11) if "ZERO" in split_tag else (167, 139, 250), font=font)
        y_img = y_top + row_lbl_h
        _paste_arc(base_map.get(ep["key"]), pad, y_img)
        _paste_arc(gold_map.get(ep["key"]), pad * 2 + cell_w, y_img)
        _paste_arc(ep, pad * 3 + cell_w * 2, y_img)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved before/after visual grid ({len(picked)} styles) -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", nargs="*", default=["artifacts/v3_universal_rl_r1/metrics.jsonl"])
    ap.add_argument("--out-dir", default="reports/v3_plots")
    ap.add_argument("--rl-eval-dir", default=None)
    ap.add_argument("--base-eval-dir", default="reports/v3_eval/base_inkling_2_mini_e05")
    ap.add_argument("--gold-eval-dir", default="reports/v3_eval/gold_baselines")
    ap.add_argument("--frontier-eval-dir", default="reports/v3_eval/frontier_inkling_2_small")
    ap.add_argument("--small-audio-eval-dir", default="reports/v3_eval/frontier_inkling_small_audio")
    ap.add_argument("--eval-spec", action="append", default=[], help="Custom eval bar entry as 'Label|Path'")
    ap.add_argument("--h2h-spec", action="append", default=[], help="Head-to-head entry as 'Label|Path'")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    plot_learning_curve([Path(p) for p in args.metrics], out_dir / "rl_learning_curve.png")

    if args.eval_spec:
        eval_specs = []
        for raw in args.eval_spec:
            lbl, _, pth = raw.partition("|")
            eval_specs.append((lbl.replace("\\n", "\n"), Path(pth)))
    else:
        eval_specs = [
            ("Inkling-Small+Audio\n(Untrained)", Path(args.small_audio_eval_dir)),
            ("Base Inkling-2-Mini\n(Untrained)", Path(args.base_eval_dir)),
            ("Frontier Inkling-2-Small\n(Untrained)", Path(args.frontier_eval_dir)),
        ]
        if args.rl_eval_dir:
            eval_specs.append(("PHASENRAUM v3 RL\n(Inkling-2-Mini)", Path(args.rl_eval_dir)))
        eval_specs.append(("Gold Baselines\n(Hand-Coded)", Path(args.gold_eval_dir)))
    plot_benchmark_comparison(eval_specs, out_dir / "benchmark_comparison.png")

    if args.h2h_spec:
        h2h_specs = []
        for raw in args.h2h_spec:
            lbl, _, pth = raw.partition("|")
            h2h_specs.append((lbl.replace("\\n", "\n"), Path(pth)))
        plot_h2h_comparison(h2h_specs, out_dir / "h2h_comparison.png")

    if args.rl_eval_dir and Path(args.rl_eval_dir, "eval_report.json").exists():
        build_before_after_grid(
            Path(args.base_eval_dir),
            Path(args.gold_eval_dir),
            Path(args.rl_eval_dir),
            out_dir / "before_after_showcase.png",
        )


if __name__ == "__main__":
    main()
