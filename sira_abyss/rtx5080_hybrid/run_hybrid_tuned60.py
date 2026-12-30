"""60-iteration tuned hybrid PPO run (50% 10-ban focused / 30% s3 wide / 20% normal, alpha=1.2, klc=0.008, ent=0.006, lr=3e-5).

Starts from hybrid_trial10/ppo_run/net_009.pt (already adapted to PR#27 + Suzuran/Chiave/Bonus + S1 kits,
with s3_wide HCL=41.4% and normal_bonus FA=98.4%).
Automatically evaluates after 60 iters across 4 suites and extracts Top-5 emergence lineups.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LOCAL_REPO = Path(r"C:\Users\15634\Documents\deepseek-harness\default-workspace\deployments\alpha-ark")
BASE = LOCAL_REPO / "training" / "linglan" / "runs" / "gh_siracusa_compare"
GH_REPO = BASE / "repo"
WORK_DIR = BASE / "hybrid_tuned60"
SH_ENV = GH_REPO / "engine" / "target" / "release" / "sh_env.exe"
CFG = GH_REPO / "sira_abyss" / "cfg"
INIT_PT = BASE / "hybrid_trial10" / "ppo_run" / "net_009.pt"
CURRICULUM = BASE / "hybrid_tuned60_curriculum.json"

sys.path.insert(0, str(GH_REPO / "training" / "econ" / "full"))
import sira_shaping  # noqa: E402

BOND_CN = {
    "siracusaShip": "叙拉古", "kjeragShip": "谢拉格", "victoriaShip": "维多利亚",
    "swiftShip": "迅捷", "indomShip": "不屈", "investShip": "投资人",
    "miraShip": "奇迹", "visiShip": "远见", "maniShip": "调和",
    "raidShip": "突袭", "steadShip": "坚守", "bolivarShip": "玻利瓦尔",
    "kazimierzShip": "卡西米尔", "yanShip": "炎", "lateranoShip": "拉特兰",
    "aegirShip": "阿戈尔", "sargonShip": "萨尔贡", "ursusShip": "乌萨斯",
    "iberiaShip": "伊比利亚", "leithanienShip": "莱塔尼亚",
}


def load_names():
    sd = json.loads((CFG / "simdata_sira_v3_1_1_diy_p1.json").read_text(encoding="utf-8"))
    chars = {cid: (v.get("name") or cid) + ("★" if cid.endswith("_b") else "") for cid, v in (sd.get("chars") or {}).items()}
    items = {iid: v.get("name") or iid for iid, v in (sd.get("items") or {}).items()}
    return chars, items


def make_env(overrides: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "SP_REPO": str(LOCAL_REPO / "third_party" / "Stronghold-Protocol"),
        "ECON_VERSION": "act3autochess@V3_1_1",
        "PYTHONUNBUFFERED": "1",
        "ECON_REAL": "1",
        "ECON_REAL_PICK": "all",
        "ECON_PHI": "0",
        "ECON_SALT": "0",
        "ECON_NOHUNT": "1",
        "ECON_PICK_METRIC": "mean",
        "ECON_REAL_RW": "1",
        "ECON_COMP": "0",
        "ECON_DIY": "1",
        "ECON_DIY_POOL": str(GH_REPO / "data" / "pool" / "diy_pool.json"),
        "SH_DIY": str(GH_REPO / "engine" / "diy_v3_1_1.json"),
        "ECON_DIY_TIERS": "5",
        "ECON_MORPHFEAT": "1",
        "ECON_LINEUP14": "1",
        "ECON_POTENTIAL": "1",
        "ECON_CULTIVATE": "6=3,*=0",
        "ECON_GEN_RS": str(LOCAL_REPO / "models" / "placement-v0.2.0.genrs"),
        "ECON_GEN_MODE": "b",
        "ECON_MODE": "mode_single_20",
        # PR#27 + Siracusa S1 engine switches
        "SH_BIN": str(SH_ENV),
        "ECON_SH_ENV": str(SH_ENV),
        "SH_TABLES": str(CFG / "tables_sira_v3_1_1.json"),
        "SH_LOADOUT": str(CFG / "loadout_sira_v3_1_1.json"),
        "SH_SIMDATA": str(CFG / "simdata_sira_v3_1_1_diy_p1.json"),
        "SH_BOSSRULES": str(CFG / "bossrules_s15_1x_solo.json"),
        "SH_ENEMY_BUFFS": str(GH_REPO / "training" / "econ" / "full" / "enemy_buffs_single20.json"),
        "SH_MAP_FEAT": "1",
        "ECON_CMD_CAND": "1",
        "ECON_LAYER_FULL": "1",
        "ECON_PREP_SIM": "1",
        "ECON_FACE_GEAR": "1",
        "SH_STRICT_BANS": "0",
        "SH_EQUIP_BAN": "",
        "ECON_NO_ITEM_SELL": "1",
        "ECON_OFFER_WAIT": "1",
        "SH_ITEM_ROW": "1",
        "ECON_ITEM_DESTROY": "0",
        "ECON_OFFER_FEAT": "1",
        "ECON_MERGE_FEAT": "1",
        "SH_NO_AUTOSELL": "1",
        "SH_OFFER_LOCK": "1",
        "SH_HC_BRANCH": "random:2",
        # Inverse speed reward
        "ECON_REAL_SURV": "5",
        "ECON_REAL_FA": "10",
        "ECON_REAL_HC": "20",
        "ECON_REAL_TB_MODE": "inverse",
        "ECON_REAL_TB_T0": "10",
        "ECON_REAL_TB_FA_MAX": "25",
        "ECON_REAL_TB_HC_MAX": "70",
        # Windows RTX 5080 safe fast GPU training
        "ECON_GPU_ROLL": "0",
        "ECON_REF_CACHE": "0",
        "ECON_BF16": "1",
        "ECON_FUSED_ADAM": "1",
        "ECON_OVERLAP": "1",
        "ECON_INFER": "0",
        "ECON_INFER_EVAL": "0",
        "ECON_ROLL_RM": "0",
        "ECON_SAVE_EVERY": "5",
        "ECON_MB": "256",
        "ECON_EPOCHS": "3",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    for k in ("SH_ONLY_CORE", "SH_BOND_BANS", "ECON_BAND", "SH_CURRICULUM", "ECON_GEN", "ECON_CORE_CURRICULUM_FILE"):
        env.pop(k, None)
    if overrides:
        env.update(overrides)
    return env


def analyze_games(games: list[dict], chars: dict, items: dict) -> dict:
    n = len(games)
    if n == 0:
        return {"n": 0}
    dead = sum(1 for g in games if (g.get("real") or {}).get("dead"))
    fa_win = sum(1 for g in games if (g.get("real") or {}).get("win"))
    hid = sum(1 for g in games if (g.get("real") or {}).get("hid"))
    hcl = sum(1 for g in games if (g.get("real") or {}).get("hcl"))
    hc_dmg = [float((g.get("real") or {}).get("hc") or 0.0) for g in games]
    hc_sec = [float((g.get("real") or {})["hcSec"]) for g in games if (g.get("real") or {}).get("hcl") and (g.get("real") or {}).get("hcSec") is not None]
    sira3 = sira6 = kj3 = vic3 = carry = noact = sw229 = in205 = inv_act = 0
    sira_l, kj_l, vic_l, sw_l = [], [], [], []
    op_map = {"chess_char_5_13": "贝洛内", "chess_char_3_13": "忍冬", "chess_char_4_16": "斥罪",
              "chess_char_6_06": "异拉", "chess_char_6_14": "锏", "chess_char_6_12": "魔王"}
    ops = {v: 0 for v in op_map.values()}
    shaping_vals = []
    by_band: dict[str, dict] = {}
    scored_games = []

    for g in games:
        r = g.get("real") or {}
        b = g.get("band") or "?"
        bs = by_band.setdefault(b, {"n": 0, "fa": 0, "hc": 0, "hc_sec": [], "hc_dmg": []})
        bs["n"] += 1
        if r.get("win"): bs["fa"] += 1
        if r.get("hcl"):
            bs["hc"] += 1
            if r.get("hcSec") is not None:
                bs["hc_sec"].append(float(r["hcSec"]))
        bs["hc_dmg"].append(float(r.get("hc") or 0.0))

        bd = sira_shaping.breakdown(g)
        shaping_vals.append(bd["total"])
        if bd["carry"] > 0: carry += 1
        if bd["noact"] >= 0.35: noact += 1
        scored_games.append((bd["total"], 1 if r.get("hcl") else 0, -(float(r.get("hcSec") or 999.0)), g, bd))

        snap = r.get("lend") or r.get("l14")
        if snap:
            bonds = snap.get("bonds") or {}
            def gb(k):
                v = bonds.get(k)
                return (int(v[0]), int(v[1]), float(v[2])) if v and len(v) >= 3 else (0, 0, 0.0)
            sc, st, sl = gb("siracusaShip")
            kc, kt, kl = gb("kjeragShip")
            vc, vt, vl = gb("victoriaShip")
            _, _, swl = gb("swiftShip")
            _, _, inl = gb("indomShip")
            ic, it, _ = gb("investShip")
            if st >= 1 or sc >= 3: sira3 += 1
            if st >= 2 or sc >= 6: sira6 += 1
            if kt >= 1 or kc >= 3: kj3 += 1
            if vt >= 1 or vc >= 3: vic3 += 1
            if swl >= 229: sw229 += 1
            if inl >= 205: in205 += 1
            if it >= 1 or ic >= 3: inv_act += 1
            sira_l.append(sl); kj_l.append(kl); vic_l.append(vl); sw_l.append(swl)
            seen = {op_map[e[0][:-2]] for e in (snap.get("board") or []) if e and e[0][:-2] in op_map}
            for nm in seen:
                ops[nm] += 1

    band_out = {}
    for b, bs in sorted(by_band.items()):
        bn = bs["n"]
        band_out[b] = {
            "n": bn,
            "fa_pct": round(bs["fa"] / bn * 100, 1),
            "hcl_pct": round(bs["hc"] / bn * 100, 1),
            "hc_dmg_pct": round(float(np.mean(bs["hc_dmg"])) * 100, 1),
            "hc_sec_mean": round(float(np.mean(bs["hc_sec"])), 2) if bs["hc_sec"] else None,
        }

    # Top-5 highest-shaping cleared (or highest-shaping) games
    scored_games.sort(key=lambda x: (x[1], x[0], x[2]), reverse=True)
    top5 = []
    for _, _, _, g, bd in scored_games[:5]:
        r = g.get("real") or {}
        snap = r.get("lend") or r.get("l14") or {}
        bonds = snap.get("bonds") or {}
        bl = [f"{BOND_CN.get(k, k)}({v[0]}人/T{v[1]}/{int(v[2])}层)"
              for k, v in sorted(bonds.items(), key=lambda kv: (-int(kv[1][1]), -float(kv[1][2])))
              if int(v[1]) > 0 or float(v[2]) >= 40][:7]
        board = []
        for e in (snap.get("board") or []):
            if not e: continue
            nm = chars.get(e[0], e[0])
            eq = [items.get(x, x) for x in (e[1] or [])]
            board.append(f"{nm}[{'+'.join(eq)}]" if eq else nm)
        top5.append({
            "seed": g.get("seed"),
            "band": g.get("band"),
            "hcl": bool(r.get("hcl")),
            "hc_sec": round(float(r["hcSec"]), 2) if r.get("hcl") and r.get("hcSec") is not None else None,
            "shaping": bd,
            "bonds": ", ".join(bl),
            "board": " / ".join(board),
        })

    return {
        "n": n,
        "dead_pct": round(dead / n * 100, 2),
        "fa_pct": round(fa_win / n * 100, 2),
        "hid_pct": round(hid / n * 100, 2),
        "hcl_pct": round(hcl / n * 100, 2),
        "hc_dmg_pct": round(float(np.mean(hc_dmg)) * 100, 2),
        "hc_dmg_max_pct": round(float(np.max(hc_dmg)) * 100, 2),
        "hc_sec_mean": round(float(np.mean(hc_sec)), 2) if hc_sec else None,
        "hc_sec_median": round(float(np.median(hc_sec)), 2) if hc_sec else None,
        "hc_sec_min": round(float(np.min(hc_sec)), 2) if hc_sec else None,
        "shaping_mean": round(float(np.mean(shaping_vals)), 3),
        "sira3_pct": round(sira3 / n * 100, 2),
        "sira6_pct": round(sira6 / n * 100, 2),
        "kj3_pct": round(kj3 / n * 100, 2),
        "vic3_pct": round(vic3 / n * 100, 2),
        "carry_pct": round(carry / n * 100, 2),
        "noact_pct": round(noact / n * 100, 2),
        "swift229_pct": round(sw229 / n * 100, 2),
        "indom205_pct": round(in205 / n * 100, 2),
        "inv_pct": round(inv_act / n * 100, 2),
        "layers_mean": {
            "叙拉古": round(float(np.mean(sira_l)), 1) if sira_l else 0.0,
            "谢拉格": round(float(np.mean(kj_l)), 1) if kj_l else 0.0,
            "维多利亚": round(float(np.mean(vic_l)), 1) if vic_l else 0.0,
            "迅捷": round(float(np.mean(sw_l)), 1) if sw_l else 0.0,
        },
        "layers_max": {
            "叙拉古": int(max(sira_l)) if sira_l else 0,
            "谢拉格": int(max(kj_l)) if kj_l else 0,
            "维多利亚": int(max(vic_l)) if vic_l else 0,
            "迅捷": int(max(sw_l)) if sw_l else 0,
        },
        "ops_pct": {k: round(v / n * 100, 2) for k, v in ops.items()},
        "by_band": band_out,
        "top5": top5,
    }


def eval_net(tag: str, suite: str, net_bin: Path, overrides: dict[str, str], games: int, seed: int, chars: dict, items: dict, jobs: int = 16) -> dict:
    out_dir = WORK_DIR / "evals" / f"{suite}_{tag}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ov = dict(overrides, SH_TOK="0", SH_LITE="1", ECON_SIRA_ALPHA="0.0")
    env = make_env(ov)
    cmd = [str(SH_ENV), str(out_dir), "policy", str(games), str(seed), str(net_bin), "1", str(jobs)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(GH_REPO / "training" / "econ" / "full"), env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"eval {suite}_{tag} failed ({p.returncode}): {p.stderr[-1200:]}")
    data = json.loads((out_dir / "games.json").read_text(encoding="utf-8"))
    gs = [g for g in data.get("games", []) if not g.get("err")]
    st = analyze_games(gs, chars, items)
    st["elapsed_sec"] = round(dt, 1)
    st["errors"] = len(data.get("games", [])) - len(gs)
    print(
        f"[EVAL {suite:18s} | {tag:7s}] dead={st['dead_pct']:5.1f}% FA={st['fa_pct']:5.1f}% HCL={st['hcl_pct']:5.1f}% "
        f"hcDmg={st['hc_dmg_pct']:5.1f}% hcSec={str(st['hc_sec_mean']):>5s} shape={st['shaping_mean']:.2f} "
        f"3Sira={st['sira3_pct']:4.1f}% 6Sira={st['sira6_pct']:4.1f}% 3Kj={st['kj3_pct']:4.1f}% 3Vic={st['vic3_pct']:4.1f}% "
        f"carry={st['carry_pct']:4.1f}% noact={st['noact_pct']:4.1f}% sw229={st['swift229_pct']:4.1f}% ({dt:.1f}s)",
        flush=True,
    )
    return st


def main():
    assert SH_ENV.exists(), f"Missing built sh_env.exe: {SH_ENV}"
    assert INIT_PT.exists(), f"Missing init pt: {INIT_PT}"
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = WORK_DIR / "ppo_run"
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=== STARTING 60-ITERATION TUNED HYBRID PPO ===", flush=True)
    train_env = make_env({
        "SH_CURRICULUM": str(CURRICULUM),
        "ECON_SIRA_ALPHA": "1.2",
        "ECON_KLC": "0.008",
        "ECON_LR": "3e-5",
        "ECON_ENT": "0.006",
        "ECON_EVAL_GAMES": "40",
        "ECON_EVAL_EVERY": "10",
        "ECON_EVAL_GREEDY": "1",
    })
    cmd = [
        sys.executable, "-X", "utf8", "-u",
        str(GH_REPO / "training" / "econ" / "full" / "attn" / "ppo_attn.py"),
        str(INIT_PT), str(run_dir), "60", "400", "16",
    ]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(GH_REPO), env=train_env)
    train_sec = round(time.time() - t0, 1)
    if p.returncode != 0:
        raise RuntimeError(f"ppo_attn.py failed with code {p.returncode}")
    print(f"=== TRAINING FINISHED IN {train_sec}s ===", flush=True)

    cur_bin = run_dir / "cur"
    assert cur_bin.exists(), f"Missing exported net: {cur_bin}"

    chars, items = load_names()
    suites = {
        "s3_wide_solo_128": (
            {"SH_CURRICULUM": str(CFG / "curriculum_s3.json")},
            128, 9500000,
        ),
        "tuned_cur_128": (
            {"SH_CURRICULUM": str(CURRICULUM)},
            128, 9510000,
        ),
        "normal_bonus_128": (
            {"ECON_BAND": "band_bonus"},
            128, 9520000,
        ),
        "abyss4p_s3_64": (
            {
                "SH_CURRICULUM": str(CFG / "curriculum_s3.json"),
                "SH_BOSSRULES": str(CFG / "bossrules_s3_4p_abyss.json"),
                "SH_ENEMY_BUFFS": str(GH_REPO / "training" / "econ" / "full" / "enemy_buffs_multi_abyss.json"),
            },
            64, 9530000,
        ),
    }

    print("\n=== POST-60 EVALUATION ===", flush=True)
    after = {}
    for sname, (ov, g, sd) in suites.items():
        after[sname] = eval_net("after60", sname, cur_bin, ov, g, sd, chars, items)

    report = {
        "config": {
            "init_pt": str(INIT_PT),
            "iters": 60, "games_per_iter": 400, "jobs": 16,
            "alpha": 1.2, "klc": 0.008, "lr": "3e-5", "ent": 0.006,
            "curriculum": "50% 10-ban focused / 30% s3 wide / 20% normal (45% gain / 40% bond / 15% bonus)",
        },
        "train_elapsed_sec": train_sec,
        "after60": after,
    }
    out_json = WORK_DIR / "tuned60_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSAVED {out_json}", flush=True)


if __name__ == "__main__":
    main()
