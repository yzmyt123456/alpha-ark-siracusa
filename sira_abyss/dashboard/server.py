#!/usr/bin/env python3
"""Real-time web dashboard server for Alpha-Ark Siracusa RL training (zero third-party deps).

Serves interactive HTML dashboard + JSON telemetry API on http://127.0.0.1:8787
Reads:
  - runs/sira_*/log.txt & progress.json & bench/bench.json
  - sira_abyss/checkpoints/*/bench/bench.json
  - live nvidia-smi GPU telemetry (RTX 5070)
"""
import argparse
import json
import os
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]  # C:\weishu\alpha-ark
RUNS_DIR = ROOT / "runs"
CKPT_DIR = ROOT / "sira_abyss" / "checkpoints"
WEB_DIR = Path(__file__).resolve().parent

BOSS_KEYS = ("cocoon", "fin", "boss_8", "boss_9", "boss_10", "boss_14")
FLOAT_KEYS = (
    "R", "median", "dmg", "pl", "vl", "ev", "ent", "kl", "klBC", "clip",
    "brW", "dead", "fa", "hid", "hc", "tb",
) + BOSS_KEYS
INT_KEYS = ("iter", "games", "err", "steps", "n")

_KV_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)\s+(-?\d+(?:\.\d+)?)")
_SEC_RE = re.compile(r"\bclip\s+-?\d+(?:\.\d+)?\s+(\d+)s\s+roll\s+(\d+)s\s+upd\s+(\d+)s")
_EVAL_HDR_RE = re.compile(r"(greedy|sampled)\s+eval\s+(\d+):\s*(.*)")


def parse_kv(text: str) -> dict:
    out = {}
    for k, v in _KV_RE.findall(text):
        if k in INT_KEYS:
            out[k] = int(float(v))
        elif k in FLOAT_KEYS:
            out[k] = float(v)
    return out


def parse_log_file(path: Path) -> tuple[list[dict], list[str]]:
    if not path.exists():
        return [], []
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return [], []
    rows = []
    for line in raw_lines:
        s = line.strip()
        if not s.startswith("iter "):
            continue
        parts = s.split("|", 1)
        main = parse_kv(parts[0])
        if "iter" not in main:
            continue
        m_sec = _SEC_RE.search(parts[0])
        if m_sec:
            main["sec"] = int(m_sec.group(1))
            main["roll_s"] = int(m_sec.group(2))
            main["upd_s"] = int(m_sec.group(3))
        if len(parts) > 1:
            m_ev = _EVAL_HDR_RE.search(parts[1])
            if m_ev:
                ev = parse_kv(m_ev.group(3))
                ev["mode"] = m_ev.group(1)
                ev["games"] = int(m_ev.group(2))
                main["eval"] = ev
        rows.append(main)
    return rows, raw_lines[-30:]


def read_json_safe(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


_gpu_cache = {"t": 0.0, "data": None}


def get_gpu_info():
    now = time.time()
    if now - _gpu_cache["t"] < 1.8 and _gpu_cache["data"] is not None:
        return _gpu_cache["data"]
    info = None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.5,
            text=True,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 6:
                info = {
                    "name": parts[0],
                    "util": float(parts[1]),
                    "mem_used": float(parts[2]),
                    "mem_total": float(parts[3]),
                    "temp": float(parts[4]),
                    "power": float(parts[5]),
                    "power_limit": float(parts[6]) if len(parts) >= 7 and parts[6] != "[N/A]" else None,
                }
    except Exception:
        info = None
    _gpu_cache["t"] = now
    _gpu_cache["data"] = info
    return info


def discover_runs():
    runs = []
    now = time.time()
    if not RUNS_DIR.exists():
        return runs
    for d in RUNS_DIR.iterdir():
        if not d.is_dir() or not d.name.startswith("sira_"):
            continue
        log_p = d / "log.txt"
        prog_p = d / "progress.json"
        bench_p = d / "bench" / "bench.json"
        if not (log_p.exists() or prog_p.exists() or bench_p.exists()):
            continue
        mtimes = []
        for p in (log_p, prog_p, d / "state.pt", bench_p):
            if p.exists():
                try:
                    mtimes.append(p.stat().st_mtime)
                except OSError:
                    pass
        last_m = max(mtimes) if mtimes else 0.0
        prog = read_json_safe(prog_p)
        active = False
        if prog and isinstance(prog.get("t"), (int, float)):
            # WSL clock may be ahead/behind wall clock; compare against file mtime instead!
            active = (now - last_m) < 120.0
        elif last_m > 0:
            active = (now - last_m) < 90.0

        # Quick iter count from log tail or progress
        iters = 0
        last_row = None
        if log_p.exists():
            rows, _ = parse_log_file(log_p)
            iters = len(rows)
            if rows:
                last_row = rows[-1]
        runs.append({
            "name": d.name,
            "active": active,
            "last_mtime": last_m,
            "age_sec": round(max(0.0, now - last_m), 1),
            "iters": iters,
            "current_it": (prog.get("it") if isinstance(prog, dict) else None),
            "phase": (prog.get("phase") if isinstance(prog, dict) else None),
            "has_bench": bench_p.exists(),
            "last_fa": last_row.get("fa") if last_row else None,
            "last_hc": last_row.get("hc") if last_row else None,
            "last_dead": last_row.get("dead") if last_row else None,
            "last_R": last_row.get("R") if last_row else None,
        })
    runs.sort(key=lambda x: (not x["active"], -x["last_mtime"]))
    return runs


def discover_benchmarks():
    items = []
    seen = set()
    sources = []
    if CKPT_DIR.exists():
        for d in CKPT_DIR.iterdir():
            bp = d / "bench" / "bench.json"
            if bp.exists():
                sources.append(("ckpt", d.name, bp))
    if RUNS_DIR.exists():
        for d in RUNS_DIR.iterdir():
            if not d.is_dir():
                continue
            bp = d / "bench" / "bench.json"
            if bp.exists():
                sources.append(("run", d.name, bp))
    for kind, folder, bp in sources:
        data = read_json_safe(bp)
        if not isinstance(data, dict):
            continue
        label = data.get("label") or folder
        key = (label, data.get("timestamp"))
        if key in seen:
            continue
        seen.add(key)
        solo = data.get("solo1x") or {}
        abyss = data.get("abyss4p") or {}
        items.append({
            "kind": kind,
            "folder": folder,
            "label": label,
            "timestamp": data.get("timestamp") or "",
            "mtime": bp.stat().st_mtime,
            "solo1x": solo,
            "abyss4p": abyss,
        })
    items.sort(key=lambda x: x["timestamp"] or str(x["mtime"]), reverse=True)
    return items


def build_state(run_name: str | None):
    runs = discover_runs()
    if not run_name or not (RUNS_DIR / run_name).exists():
        run_name = runs[0]["name"] if runs else None

    selected = None
    if run_name:
        rd = RUNS_DIR / run_name
        rows, tail = parse_log_file(rd / "log.txt")
        prog = read_json_safe(rd / "progress.json")
        bench = read_json_safe(rd / "bench" / "bench.json")
        # Estimate target iters (default 100, or higher if already past 100)
        last_it = rows[-1]["iter"] if rows else (prog.get("it", 0) if isinstance(prog, dict) else 0)
        target_iters = 100 if last_it < 100 else (150 if last_it < 150 else ((last_it // 50) + 1) * 50)
        avg_sec = None
        secs = [r["sec"] for r in rows[-10:] if "sec" in r]
        if secs:
            avg_sec = round(sum(secs) / len(secs), 1)
        eta_sec = None
        if avg_sec is not None and last_it < target_iters:
            eta_sec = round(avg_sec * max(0, target_iters - (last_it + 1)))
        run_meta = next((r for r in runs if r["name"] == run_name), None)
        selected = {
            "name": run_name,
            "active": run_meta["active"] if run_meta else False,
            "age_sec": run_meta["age_sec"] if run_meta else None,
            "target_iters": target_iters,
            "avg_sec_per_iter": avg_sec,
            "eta_sec": eta_sec,
            "progress": prog,
            "rows": rows,
            "log_tail": tail,
            "bench": bench,
        }

    return {
        "server_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": get_gpu_info(),
        "runs": runs,
        "selected": selected,
        "benchmarks": discover_benchmarks(),
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        # Quiet request logging
        return

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = (WEB_DIR / "index.html").read_bytes()
            self._send(200, html, "text/html; charset=utf-8")
            return
        if parsed.path == "/api/state":
            qs = parse_qs(parsed.query)
            run = qs.get("run", [None])[0]
            payload = json.dumps(build_state(run), ensure_ascii=False).encode("utf-8")
            self._send(200, payload, "application/json; charset=utf-8")
            return
        self._send(404, b"Not Found", "text/plain; charset=utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[Siracusa Dashboard] Listening on http://{args.host}:{args.port} (root={ROOT})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
