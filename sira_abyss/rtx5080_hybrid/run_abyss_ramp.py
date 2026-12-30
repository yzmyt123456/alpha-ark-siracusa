"""Automated, resumable 3-stage 2p -> 3p -> 4p Abyss PPO ramp starting from bc_ppo40/ppo_run/net_039.pt.

Stage 2a: 2p Abyss (16M-28M HP + multi_abyss waves), 50 iters x 400 games, alpha=0.50, klc=0.008, lr=2.5e-5, ent=0.004
Stage 2b: 3p Abyss (24M-42M HP + multi_abyss waves), 50 iters x 400 games, alpha=0.25, klc=0.006, lr=2.0e-5, ent=0.003
Stage 3 : 4p Abyss (32M-56M HP + multi_abyss waves), 60 iters x 400 games, alpha=0.00, klc=0.005, lr=1.5e-5, ent=0.002

After each stage finishes, evaluates on 4p Abyss (s3, bonus, gain) + 1x Solo (s3, bonus) and writes stage JSON report.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

LOCAL_REPO = Path(r"C:\Users\15634\Documents\deepseek-harness\default-workspace\deployments\alpha-ark")
BASE = LOCAL_REPO / "training" / "linglan" / "runs" / "gh_siracusa_compare"
GH_REPO = BASE / "repo"
CFG = GH_REPO / "sira_abyss" / "cfg"
WORK = BASE / "abyss_ramp"
CUR = WORK / "abyss_cur.json"
INIT_PT = BASE / "bc_teacher_sira" / "bc_ppo40" / "ppo_run" / "net_039.pt"

sys.path.insert(0, str(BASE))
import run_hybrid_tuned60 as mod  # noqa: E402


def eval_stage(stage_name: str, net_bin: Path, chars: dict, items: dict, games_big: int = 128) -> dict:
    mod.WORK_DIR = WORK / stage_name
    abyss_buffs = str(GH_REPO / "training" / "econ" / "full" / "enemy_buffs_multi_abyss.json")
    solo_buffs = str(GH_REPO / "training" / "econ" / "full" / "enemy_buffs_single20.json")
    suites = {
        "abyss4p_s3": (
            {
                "SH_CURRICULUM": str(CFG / "curriculum_s3.json"),
                "SH_STRICT_BANS": "0", "ECON_SIRA_TEACHER": "0",
                "SH_BOSSRULES": str(CFG / "bossrules_s3_4p_abyss.json"),
                "SH_ENEMY_BUFFS": abyss_buffs,
            },
            games_big, 9530000,
        ),
        "abyss4p_bonus": (
            {
                "ECON_BAND": "band_bonus",
                "SH_STRICT_BANS": "0", "ECON_SIRA_TEACHER": "0",
                "SH_BOSSRULES": str(CFG / "bossrules_s3_4p_abyss.json"),
                "SH_ENEMY_BUFFS": abyss_buffs,
            },
            games_big, 9531000,
        ),
        "abyss4p_gain": (
            {
                "ECON_BAND": "band_gain",
                "SH_STRICT_BANS": "0", "ECON_SIRA_TEACHER": "0",
                "SH_BOSSRULES": str(CFG / "bossrules_s3_4p_abyss.json"),
                "SH_ENEMY_BUFFS": abyss_buffs,
            },
            games_big, 9532000,
        ),
        "abyss2p_s3": (
            {
                "SH_CURRICULUM": str(CFG / "curriculum_s3.json"),
                "SH_STRICT_BANS": "0", "ECON_SIRA_TEACHER": "0",
                "SH_BOSSRULES": str(CFG / "bossrules_s2_2p_abyss.json"),
                "SH_ENEMY_BUFFS": abyss_buffs,
            },
            64, 9533000,
        ),
        "solo1x_s3": (
            {
                "SH_CURRICULUM": str(CFG / "curriculum_s3.json"),
                "SH_STRICT_BANS": "0", "ECON_SIRA_TEACHER": "0",
                "SH_BOSSRULES": str(CFG / "bossrules_s15_1x_solo.json"),
                "SH_ENEMY_BUFFS": solo_buffs,
            },
            128, 9500000,
        ),
        "solo1x_bonus": (
            {
                "ECON_BAND": "band_bonus",
                "SH_STRICT_BANS": "0", "ECON_SIRA_TEACHER": "0",
                "SH_BOSSRULES": str(CFG / "bossrules_s15_1x_solo.json"),
                "SH_ENEMY_BUFFS": solo_buffs,
            },
            128, 9520000,
        ),
    }
    out = {}
    print(f"\n=== EVALUATION AFTER {stage_name} ===", flush=True)
    for sname, (ov, g, sd) in suites.items():
        st = mod.eval_net(stage_name, sname, net_bin, ov, g, sd, chars, items)
        print(f"   [{sname}] ops={st['ops_pct']} maxL={st['layers_max']} by_band={st['by_band']}", flush=True)
        out[sname] = st
    return out


def run_stage(name: str, init_pt: Path, boss_fn: str, iters: int, alpha: str, klc: str, lr: str, ent: str, chars: dict, items: dict) -> Path:
    sdir = WORK / name
    rdir = sdir / "ppo_run"
    done_flag = sdir / "done.json"
    final_pt = rdir / f"net_{iters - 1:03d}.pt"
    if done_flag.exists() and final_pt.exists():
        print(f"=== SKIPPING COMPLETED STAGE {name} ({final_pt}) ===", flush=True)
        return final_pt

    rdir.mkdir(parents=True, exist_ok=True)
    print(f"\n============================================================", flush=True)
    print(f"[{name}] init={init_pt.name} boss={boss_fn} iters={iters} alpha={alpha} klc={klc} lr={lr} ent={ent}", flush=True)
    print(f"============================================================", flush=True)
    train_env = mod.make_env({
        "SH_CURRICULUM": str(CUR),
        "SH_STRICT_BANS": "0",
        "ECON_SIRA_TEACHER": "0",
        "SH_BOSSRULES": str(CFG / boss_fn),
        "SH_ENEMY_BUFFS": str(GH_REPO / "training" / "econ" / "full" / "enemy_buffs_multi_abyss.json"),
        "ECON_SIRA_ALPHA": alpha,
        "ECON_KLC": klc,
        "ECON_LR": lr,
        "ECON_ENT": ent,
        "ECON_EVAL_GAMES": "40",
        "ECON_EVAL_EVERY": "10",
        "ECON_EVAL_GREEDY": "1",
    })
    cmd = [
        sys.executable, "-X", "utf8", "-u",
        str(GH_REPO / "training" / "econ" / "full" / "attn" / "ppo_attn.py"),
        str(init_pt), str(rdir), str(iters), "400", "16",
    ]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(GH_REPO), env=train_env)
    dt = round(time.time() - t0, 1)
    if p.returncode != 0:
        raise RuntimeError(f"Stage {name} failed with code {p.returncode}")
    print(f"=== STAGE {name} FINISHED IN {dt}s ===", flush=True)

    cur_bin = rdir / "cur"
    assert cur_bin.exists(), f"Missing {cur_bin}"
    ev = eval_stage(name, cur_bin, chars, items, games_big=(128 if name == "stage3_4p" else 64))
    rep = {
        "stage": name,
        "bossrules": boss_fn,
        "iters": iters,
        "alpha": alpha, "klc": klc, "lr": lr, "ent": ent,
        "train_elapsed_sec": dt,
        "evals": ev,
    }
    done_flag.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED {done_flag}", flush=True)
    return final_pt


def main():
    assert INIT_PT.exists(), f"Missing {INIT_PT}"
    WORK.mkdir(parents=True, exist_ok=True)
    chars, items = mod.load_names()

    pt2a = run_stage("stage2a_2p", INIT_PT, "bossrules_s2_2p_abyss.json",  50, "0.50", "0.008", "2.5e-5", "0.004", chars, items)
    pt2b = run_stage("stage2b_3p", pt2a,    "bossrules_s25_3p_abyss.json", 50, "0.25", "0.006", "2.0e-5", "0.003", chars, items)
    pt3  = run_stage("stage3_4p",  pt2b,    "bossrules_s3_4p_abyss.json",  60, "0.00", "0.005", "1.5e-5", "0.002", chars, items)
    print(f"\nALL 3 ABYSS STAGES COMPLETE! Final checkpoint: {pt3}", flush=True)


if __name__ == "__main__":
    main()
