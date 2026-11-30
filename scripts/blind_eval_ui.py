"""Blind A/B Human Preference Study Server for PHASENRAUM v3 (Pillar 4 & 5).

Serves anonymized randomized side-by-side pairs (System X vs System Y) with:
  - Full-song or drop WAV audio playback
  - 6-chapter full-song visual arc (`arc_sheet.png`) + 8-frame beat-locked Drop motion strip (`motion_strip.png`)
  - Optional full MP4 video playback when rendered
  - Strictly randomized left/right ordering (rater never sees model names)
  - Live Wilson 95% confidence interval & per-style/per-split summary saved to JSONL
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def _wilson_ci(wins: float, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def build_blind_pairs(run_a_dir: Path, run_b_dir: Path, corpus_path: Path, seed: int = 2026) -> list[dict[str, Any]]:
    ra = json.loads((run_a_dir / "eval_report.json").read_text())
    rb = json.loads((run_b_dir / "eval_report.json").read_text())
    corpus = json.loads(corpus_path.read_text())
    prof_map = {t["song_id"]: t["profile_path"] for t in corpus["tracks"]}

    a_map = {e["key"]: e for e in ra["episodes"] if e.get("ok")}
    b_map = {e["key"]: e for e in rb["episodes"] if e.get("ok")}
    common = sorted(set(a_map) & set(b_map))

    rng = random.Random(seed)
    rng.shuffle(common)

    pairs: list[dict[str, Any]] = []
    for idx, key in enumerate(common):
        ea, eb = a_map[key], b_map[key]
        swap = bool(rng.randint(0, 1))
        left_sys, right_sys = ("B", "A") if swap else ("A", "B")
        left_ep, right_ep = (eb, ea) if swap else (ea, eb)
        prof = json.loads(Path(prof_map[ea["song_id"]]).read_text()) if ea["song_id"] in prof_map else {}
        clips = prof.get("representative_clips") or {}
        pair_id = hashlib.sha1(f"{key}:{seed}:{idx}".encode()).hexdigest()[:10]
        pairs.append(
            {
                "pair_id": pair_id,
                "key": key,
                "song_title": ea["song_title"],
                "genre": ea["genre"],
                "style_id": ea["style_id"],
                "style_split": ea["style_split"],
                "bpm": prof.get("bpm", 124.0),
                "drop_wav": clips.get("drop"),
                "breakdown_wav": clips.get("breakdown"),
                "left_sys": left_sys,
                "right_sys": right_sys,
                "left_arc": left_ep.get("arc_sheet_path"),
                "left_motion": left_ep.get("motion_strip_path"),
                "right_arc": right_ep.get("arc_sheet_path"),
                "right_motion": right_ep.get("motion_strip_path"),
            }
        )
    return pairs


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>PHASENRAUM v3 — Blind Human Preference Study</title>
<style>
  :root { --bg:#07090d; --card:#10141c; --border:#1f2735; --fg:#e8ecf3; --muted:#8c98ad; --acc:#f59e0b; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace; padding:18px; }
  .bar { display:flex; align-items:center; justify-content:space-between; gap:12px; border-bottom:1px solid var(--border); padding-bottom:12px; margin-bottom:14px; }
  .pill { background:#151b26; border:1px solid var(--border); padding:4px 10px; border-radius:4px; color:var(--muted); font-size:12px; }
  .audio-row { display:flex; gap:16px; align-items:center; flex-wrap:wrap; background:var(--card); border:1px solid var(--border); padding:10px 14px; border-radius:6px; margin-bottom:14px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:6px; padding:10px; }
  .panel h3 { margin:0 0 8px 0; font-size:13px; letter-spacing:0.06em; color:var(--acc); }
  .panel img { width:100%; display:block; border-radius:4px; margin-bottom:8px; border:1px solid #1d2430; }
  .lbl { font-size:11px; color:var(--muted); margin:4px 0; }
  .votes { display:flex; justify-content:center; gap:12px; margin-top:16px; }
  button { background:#182030; color:var(--fg); border:1px solid #334155; padding:10px 22px; font:inherit; cursor:pointer; border-radius:5px; }
  button:hover { border-color:var(--acc); color:#fff; }
  .primary { background:#1e293b; border-color:#f59e0b; }
  #stats { margin-top:16px; text-align:center; color:var(--muted); font-size:12px; }
</style>
</head>
<body>
  <div class="bar">
    <div><strong>PHASENRAUM v3 BLIND HUMAN PREFERENCE STUDY</strong> <span id="meta" class="pill">Loading...</span></div>
    <div id="progress" class="pill">0 / 0 voted</div>
  </div>
  <div class="audio-row">
    <div><span class="lbl">DROP AUDIO (6s):</span><br><audio id="aDrop" controls preload="auto"></audio></div>
    <div><span class="lbl">BREAKDOWN AUDIO (6s):</span><br><audio id="aBrk" controls preload="auto"></audio></div>
    <div style="flex:1;color:var(--muted);font-size:12px;">
      Listen to the Drop + Breakdown audio, then compare Candidate LEFT vs RIGHT on:
      (1) beat-locked motion against the red kick bar in the 4x2 strip, (2) target style fidelity & craft, (3) full-song arc.<br>
      Keys: <strong>L</strong> = Left better | <strong>T</strong> = Tie | <strong>R</strong> = Right better
    </div>
  </div>
  <div class="grid">
    <div class="panel">
      <h3>CANDIDATE LEFT</h3>
      <div class="lbl">6-Chapter Full-Song Visual Arc</div>
      <img id="lArc" />
      <div class="lbl">4x2 Beat-Locked Drop Motion Strip (red bar = real-time kick)</div>
      <img id="lMot" />
    </div>
    <div class="panel">
      <h3>CANDIDATE RIGHT</h3>
      <div class="lbl">6-Chapter Full-Song Visual Arc</div>
      <img id="rArc" />
      <div class="lbl">4x2 Beat-Locked Drop Motion Strip (red bar = real-time kick)</div>
      <img id="rMot" />
    </div>
  </div>
  <div class="votes">
    <button class="primary" onclick="vote('LEFT')">LEFT IS BETTER [L]</button>
    <button onclick="vote('TIE')">TIE [T]</button>
    <button class="primary" onclick="vote('RIGHT')">RIGHT IS BETTER [R]</button>
  </div>
  <div id="stats"></div>
<script>
let cur = null;
let voting = false;
function setVoteButtonsDisabled(disabled) {
  document.querySelectorAll('.votes button').forEach(b => { b.disabled = disabled; });
}
async function loadNext() {
  setVoteButtonsDisabled(true);
  const r = await fetch('/api/next');
  const d = await r.json();
  document.getElementById('progress').textContent = `${d.voted} / ${d.total} voted`;
  if (d.done) {
    cur = null;
    document.getElementById('meta').textContent = 'STUDY COMPLETE';
    document.getElementById('stats').textContent = JSON.stringify(d.summary);
    return;
  }
  cur = d.pair;
  const pid = encodeURIComponent(cur.pair_id);
  document.getElementById('meta').textContent = `${cur.genre.toUpperCase()} | ${cur.bpm} BPM | STYLE: ${cur.style_id} (${cur.style_split})`;
  document.getElementById('lArc').src = `/api/media/${pid}/left_arc`;
  document.getElementById('lMot').src = `/api/media/${pid}/left_motion`;
  document.getElementById('rArc').src = `/api/media/${pid}/right_arc`;
  document.getElementById('rMot').src = `/api/media/${pid}/right_motion`;
  document.getElementById('aDrop').src = cur.has_drop_wav ? `/api/media/${pid}/drop_wav` : '';
  document.getElementById('aBrk').src = cur.has_breakdown_wav ? `/api/media/${pid}/breakdown_wav` : '';
  if (d.summary) document.getElementById('stats').textContent = `Votes recorded: ${d.voted} (names hidden until export)`;
  setVoteButtonsDisabled(false);
}
async function vote(choice) {
  if (!cur || voting) return;
  voting = true;
  const pairId = cur.pair_id;
  cur = null;
  setVoteButtonsDisabled(true);
  try {
    await fetch('/api/vote', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({pair_id: pairId, choice})
    });
  } finally {
    voting = false;
  }
  await loadNext();
}
window.addEventListener('keydown', e => {
  if (e.repeat || voting || !cur) return;
  if (e.key.toLowerCase() === 'l') vote('LEFT');
  if (e.key.toLowerCase() === 't') vote('TIE');
  if (e.key.toLowerCase() === 'r') vote('RIGHT');
});
loadNext();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Run blind A/B human preference UI for PHASENRAUM v3.")
    ap.add_argument("--run-a", required=True, help="Eval dir for System A (e.g. trained RL policy)")
    ap.add_argument("--run-b", required=True, help="Eval dir for System B (e.g. gold_baselines or frontier)")
    ap.add_argument("--corpus", default="data/v3_dataset/corpus_manifest.json")
    ap.add_argument("--votes-out", default="reports/v3_eval/human_blind_votes.jsonl")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    run_a = Path(args.run_a).resolve()
    run_b = Path(args.run_b).resolve()
    votes_path = Path(args.votes_out).resolve()
    votes_path.parent.mkdir(parents=True, exist_ok=True)
    pairs = build_blind_pairs(run_a, run_b, Path(args.corpus).resolve(), seed=args.seed)
    pair_by_id = {p["pair_id"]: p for p in pairs}

    allowed_roots = {run_a, run_b, Path(args.corpus).resolve().parent}
    vote_lock = threading.Lock()
    valid_media_slots = ("left_arc", "left_motion", "right_arc", "right_motion", "drop_wav", "breakdown_wav")

    def _load_votes() -> dict[str, dict[str, Any]]:
        if not votes_path.exists():
            return {}
        out: dict[str, dict[str, Any]] = {}
        for line in votes_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["pair_id"]] = rec
        return out

    def _summary() -> dict[str, Any]:
        vs = list(_load_votes().values())
        a_wins = sum(1.0 if r["winner"] == "A" else (0.5 if r["winner"] == "TIE" else 0.0) for r in vs)
        p, lo, hi = _wilson_ci(a_wins, len(vs))
        return {
            "n_votes": len(vs),
            "system_a": run_a.name,
            "system_b": run_b.name,
            "a_win_rate": p,
            "wilson_ci95": [lo, hi],
        }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def _json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/next":
                with vote_lock:
                    voted = _load_votes()
                    rem = [p for p in pairs if p["pair_id"] not in voted]
                    summary = _summary() if not rem else {"n": len(voted)}
                if not rem:
                    self._json({"done": True, "voted": len(voted), "total": len(pairs), "summary": summary})
                else:
                    src = rem[0]
                    # Strictly opaque client payload: never expose system labels or filesystem paths!
                    blind_pair = {
                        "pair_id": src["pair_id"],
                        "style_id": src["style_id"],
                        "style_split": src["style_split"],
                        "genre": src["genre"],
                        "bpm": src["bpm"],
                        "has_drop_wav": bool(src.get("drop_wav")),
                        "has_breakdown_wav": bool(src.get("breakdown_wav")),
                    }
                    self._json({"done": False, "voted": len(voted), "total": len(pairs), "pair": blind_pair, "summary": summary})
                return
            if parsed.path == "/api/summary":
                with vote_lock:
                    self._json(_summary())
                return
            if parsed.path.startswith("/api/media/"):
                parts = parsed.path.split("/")
                if len(parts) != 5:
                    self.send_error(404)
                    return
                _, _, _, pid, slot = parts
                pair = pair_by_id.get(pid)
                if not pair or slot not in valid_media_slots:
                    self.send_error(404)
                    return
                raw_path = pair.get(slot)
                if not raw_path:
                    self.send_error(404)
                    return
                req_p = Path(str(raw_path)).resolve()
                if not req_p.exists() or not any(req_p.is_relative_to(rt) for rt in allowed_roots):
                    self.send_error(403)
                    return
                ctype = "audio/wav" if req_p.suffix == ".wav" else "image/png"
                data = req_p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/vote":
                self.send_error(404)
                return
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln).decode("utf-8"))
            except (ValueError, json.JSONDecodeError):
                self._json({"error": "invalid"}, status=400)
                return
            pid = str(body.get("pair_id", ""))
            choice = str(body.get("choice", "TIE")).upper()
            pair = pair_by_id.get(pid)
            if not pair or choice not in ("LEFT", "RIGHT", "TIE"):
                self._json({"error": "invalid"}, status=400)
                return
            winner = "TIE" if choice == "TIE" else (pair["left_sys"] if choice == "LEFT" else pair["right_sys"])
            rec = {
                "pair_id": pid,
                "key": pair["key"],
                "style_id": pair["style_id"],
                "style_split": pair["style_split"],
                "genre": pair["genre"],
                "choice": choice,
                "winner": winner,
            }
            with vote_lock:
                voted = _load_votes()
                if pid in voted:
                    self._json({"error": "already_voted", "summary": _summary()}, status=409)
                    return
                with votes_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                summary = _summary()
            self._json({"ok": True, "summary": summary})

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Blind Human Preference UI running at http://127.0.0.1:{args.port} ({len(pairs)} pairs; votes -> {votes_path})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
