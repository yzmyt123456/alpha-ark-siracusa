#!/usr/bin/env python3
"""Standardized GPU greedy benchmark for Siracusa Abyss checkpoints.

Evaluates an exported Rust weight prefix (e.g., sira_abyss/checkpoints/stage15/net_latest)
on TWO fixed suites under curriculum_s3.json (adaptive bans, 50/50 铃兰+贾维, SH_STRICT_BANS=0):
  1. solo1x  : 1x solo 规程20 Boss HP + single20 waves (40 games)
  2. abyss4p : 4-player co-op Abyss full Boss HP poolHpN[3] (32M-56M) + multi_abyss waves (60 games)

Outputs <out_dir>/bench.json and <out_dir>/bench.md (with top-3 4p Abyss lineups).
"""
import argparse, json, os, shutil, subprocess, sys, time

ROOT = "/mnt/c/weishu/alpha-ark"
CFG = os.path.join(ROOT, "runs/sira_abyss_cfg")
sys.path.insert(0, os.path.join(ROOT, "training/econ/full"))
import sira_shaping

BOND_CN = {
    "siracusaShip": "叙拉古", "kjeragShip": "谢拉格", "victoriaShip": "维多利亚",
    "swiftShip": "迅捷", "indomShip": "不屈", "investShip": "投资人",
    "miraShip": "奇迹", "visiShip": "远见", "maniShip": "调和",
    "raidShip": "突袭", "steadShip": "坚守", "bolivarShip": "玻利瓦尔",
    "kazimierzShip": "卡西米尔", "yanShip": "炎", "lateranoShip": "拉特兰",
    "aegirShip": "阿戈尔", "sargonShip": "萨尔贡", "ursusShip": "乌萨斯",
    "iberiaShip": "伊比利亚", "leithanienShip": "莱塔尼亚",
}

OP_KEYS = {
    "chess_char_5_13": "贝洛内", "chess_char_3_13": "忍冬",
    "chess_char_4_16": "斥罪", "chess_char_6_06": "异拉",
    "chess_char_6_14": "锏", "chess_char_6_12": "魔王",
}


def load_names():
    sd = json.load(open(os.path.join(CFG, "simdata_sira_v3_1_1_diy_p1.json"), encoding="utf-8"))
    chars = {}
    for k, v in (sd.get("chess") or {}).items():
        if not isinstance(v, dict):
            continue
        cid = v.get("id") or k.split("|")[0]
        nm = v.get("name") or cid
        chars[cid] = nm + ("★" if cid.endswith("_b") else "")
    items = {}
    for iid, v in ((sd.get("game") or {}).get("items") or {}).items():
        if isinstance(v, dict):
            items[iid] = v.get("name") or iid
    return chars, items


def run_suite(sock, net_path, out_dir, boss_json, buffs_json, cur_json, games, seed, jobs):
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    env = dict(os.environ)
    env.update({
        "SP_REPO": os.path.join(ROOT, "third_party/Stronghold-Protocol"),
        "ECON_VERSION": "act3autochess@V3_1_1",
        "ECON_REAL": "1",
        "ECON_REAL_PICK": "all",
        "ECON_PHI": "0",
        "ECON_SALT": "0",
        "ECON_NOHUNT": "1",
        "ECON_PICK_METRIC": "mean",
        "ECON_REAL_RW": "1",
        "ECON_COMP": "0",
        "ECON_DIY": "1",
        "ECON_DIY_POOL": os.path.join(ROOT, "data/pool/diy_pool.json"),
        "SH_DIY": os.path.join(ROOT, "engine/diy_v3_1_1.json"),
        "ECON_DIY_TIERS": "5",
        "ECON_MORPHFEAT": "1",
        "ECON_LINEUP14": "1",
        "ECON_POTENTIAL": "1",
        "ECON_CULTIVATE": "6=3,*=0",
        "ECON_GEN_RS": os.environ.get(
            "ECON_GEN_RS",
            os.path.join(ROOT, "models/placement-v0.3.0.genrs")
            if os.path.exists(os.path.join(ROOT, "models/placement-v0.3.0.genrs"))
            else os.path.join(ROOT, "models/placement-v0.2.0.genrs"),
        ),
        "ECON_GEN_MODE": os.environ.get("ECON_GEN_MODE", "b"),
        "ECON_MODE": "mode_single_20",
        "SH_BIN": os.path.join(CFG, "sh_env_sira"),
        "SH_TABLES": os.path.join(CFG, "tables_sira_v3_1_1.json"),
        "SH_LOADOUT": os.path.join(CFG, "loadout_sira_v3_1_1.json"),
        "SH_SIMDATA": os.path.join(CFG, "simdata_sira_v3_1_1_diy_p1.json"),
        "SH_BOSSRULES": boss_json,
        "SH_ENEMY_BUFFS": buffs_json,
        "SH_CURRICULUM": cur_json,
        "SH_STRICT_BANS": "0",
        "SH_EQUIP_BAN": "",
        "SH_MAP_FEAT": "1",
        "ECON_CMD_CAND": "1",
        "ECON_LAYER_FULL": "1",
        "ECON_PREP_SIM": "1",
        "ECON_FACE_GEAR": "1",
        "ECON_NO_ITEM_SELL": "1",
        "ECON_OFFER_WAIT": "1",
        "SH_ITEM_ROW": "1",
        "ECON_ITEM_DESTROY": "0",
        "ECON_OFFER_FEAT": "1",
        "ECON_MERGE_FEAT": "1",
        "SH_NO_AUTOSELL": "1",
        "SH_OFFER_LOCK": "1",
        "SH_HC_BRANCH": "random:2",
        "SH_TOK": "0",
        "SH_LITE": "1",
        "ECON_INFER_SOCK": sock,
        "ECON_REAL_SURV": "5",
        "ECON_REAL_FA": "10",
        "ECON_REAL_HC": "20",
        "ECON_REAL_TB_MODE": "inverse",
        "ECON_REAL_TB_T0": "10",
        "ECON_REAL_TB_FA_MAX": "25",
        "ECON_REAL_TB_HC_MAX": "70",
        "ECON_SIRA_ALPHA": "0.0",
    })
    for k in ("SH_ONLY_CORE", "SH_BOND_BANS", "ECON_BAND", "ECON_GEN"):
        env.pop(k, None)
    cmd = [os.path.join(CFG, "sh_env_sira"), out_dir, "policy", str(games), str(seed), net_path, "1", str(jobs)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=os.path.join(ROOT, "training/econ/full"), env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"sh_env_sira failed ({p.returncode}): {p.stderr[-1500:]}")
    dt = time.time() - t0
    data = json.load(open(os.path.join(out_dir, "games.json"), encoding="utf-8"))
    return [g for g in data.get("games", []) if not g.get("err")], dt


def analyze(games, chars, items):
    n = len(games)
    if n == 0:
        return {"n": 0}
    by_band = {}
    sira_l, kjerag_l, vic_l, swift_l, indom_l, inv_l, mira_l, visi_l = [], [], [], [], [], [], [], []
    sira3 = sira6 = vic3 = swift229 = indom205 = inv_act = inv100 = mira_act = visi_act = carry_hit = noact_hit = 0
    op_hits = {v: 0 for v in OP_KEYS.values()}
    fa_win = hc_clear = dead = 0
    fa_dmg, hc_dmg, hc_sec = [], [], []

    for g in games:
        r = g.get("real") or {}
        b = g.get("band") or "?"
        by_band.setdefault(b, {"n": 0, "fa": 0, "hc": 0, "faDmg": [], "hcDmg": [], "hcSec": []})
        by_band[b]["n"] += 1
        if r.get("dead"):
            dead += 1
        if r.get("win"):
            fa_win += 1
            by_band[b]["fa"] += 1
        if r.get("hcl"):
            hc_clear += 1
            by_band[b]["hc"] += 1
        fd = float(r.get("fa") or 0.0)
        fa_dmg.append(fd)
        by_band[b]["faDmg"].append(fd)
        d = float(r.get("hc") or 0.0)
        hc_dmg.append(d)
        by_band[b]["hcDmg"].append(d)
        if r.get("hcl") and r.get("hcSec") is not None:
            s = float(r["hcSec"])
            hc_sec.append(s)
            by_band[b]["hcSec"].append(s)

        bd = sira_shaping.breakdown(g)
        if bd["carry"] > 0:
            carry_hit += 1
        if bd["noact"] >= 0.35:
            noact_hit += 1

        snap = r.get("lend") or r.get("l14")
        if snap:
            bonds = snap.get("bonds") or {}
            getl = lambda k: float((bonds.get(k) or [0, 0, 0])[2])
            s_c, s_t, sl = bonds.get("siracusaShip") or [0, 0, 0]
            if s_t >= 1 or s_c >= 3: sira3 += 1
            if s_t >= 2 or s_c >= 6: sira6 += 1
            v_c, v_t, vl = bonds.get("victoriaShip") or [0, 0, 0]
            if v_t >= 1 or v_c >= 3: vic3 += 1
            sira_l.append(float(sl))
            kjerag_l.append(getl("kjeragShip"))
            vic_l.append(float(vl))
            swl = getl("swiftShip"); swift_l.append(swl)
            if swl >= 229: swift229 += 1
            inl = getl("indomShip"); indom_l.append(inl)
            if inl >= 205: indom205 += 1
            ivc, ivt, ivl = bonds.get("investShip") or [0, 0, 0]; inv_l.append(float(ivl))
            if ivt >= 1 or ivc >= 3: inv_act += 1
            if ivl >= 100: inv100 += 1
            mic, mit, mil = bonds.get("miraShip") or [0, 0, 0]; mira_l.append(float(mil))
            if mit >= 1 or mic >= 2: mira_act += 1
            vic_, vit, vil = bonds.get("visiShip") or [0, 0, 0]; visi_l.append(float(vil))
            if vit >= 1 or vic_ >= 2: visi_act += 1
            seen_ops = set()
            for e in (snap.get("board") or []):
                if e and e[0][:-2] in OP_KEYS:
                    seen_ops.add(OP_KEYS[e[0][:-2]])
            for nm in seen_ops:
                op_hits[nm] += 1

    avg = lambda xs: (sum(xs) / len(xs)) if xs else 0.0
    mx = lambda xs: max(xs) if xs else 0.0

    # Top-3 highest-output games (by HC clear -> fastest killSec -> highest HC dmg -> FA win -> highest FA dmg)
    def score_g(g):
        r = g.get("real") or {}
        return (
            1 if r.get("hcl") else 0,
            -(float(r.get("hcSec") or 999.0)) if r.get("hcl") else 0.0,
            float(r.get("hc") or 0.0),
            1 if r.get("win") else 0,
            float(r.get("fa") or 0.0),
            0 if r.get("dead") else 1,
        )

    top3 = []
    for g in sorted(games, key=score_g, reverse=True)[:3]:
        r = g.get("real") or {}
        snap = r.get("lend") or r.get("l14") or {}
        bonds = snap.get("bonds") or {}
        b_list = []
        for bk, bv in sorted(bonds.items(), key=lambda kv: (-int(kv[1][1]), -float(kv[1][2]))):
            if int(bv[1]) > 0 or float(bv[2]) >= 30:
                b_list.append(f"{BOND_CN.get(bk, bk)}({bv[0]}人/T{bv[1]}/{int(bv[2])}层)")
        ops = []
        for e in (snap.get("board") or []):
            if not e: continue
            nm = chars.get(e[0], e[0])
            eq = [items.get(x, x) for x in (e[1] or [])]
            ops.append(f"{nm}[{'+'.join(eq)}]" if eq else nm)
        top3.append({
            "band": "铃兰" if g.get("band") == "band_gain" else "贾维",
            "boss": r.get("boss") or "?",
            "win": bool(r.get("win")),
            "fa_pct": round(float(r.get("fa") or 0.0) * 100.0, 1),
            "hcl": bool(r.get("hcl")),
            "hc_pct": round(float(r.get("hc") or 0.0) * 100.0, 1),
            "hc_sec": round(float(r["hcSec"]), 1) if r.get("hcl") and r.get("hcSec") is not None else None,
            "bonds": ", ".join(b_list[:7]),
            "board": " / ".join(ops),
        })

    band_stats = {}
    for b, st in sorted(by_band.items()):
        bn = st["n"]
        band_stats[b] = {
            "n": bn,
            "fa_pct": round(st["fa"] / bn * 100, 1),
            "fa_dmg_pct": round(avg(st["faDmg"]) * 100, 1),
            "hc_pct": round(st["hc"] / bn * 100, 1),
            "hc_dmg_pct": round(avg(st["hcDmg"]) * 100, 1),
            "kill_sec": round(avg(st["hcSec"]), 1) if st["hcSec"] else None,
        }

    return {
        "n": n,
        "dead_pct": round(dead / n * 100, 1),
        "fa_pct": round(fa_win / n * 100, 1),
        "fa_dmg_pct": round(avg(fa_dmg) * 100, 1),
        "fa_max_dmg_pct": round(mx(fa_dmg) * 100, 1),
        "hc_pct": round(hc_clear / n * 100, 1),
        "hc_dmg_pct": round(avg(hc_dmg) * 100, 1),
        "hc_max_dmg_pct": round(mx(hc_dmg) * 100, 1),
        "kill_sec_avg": round(avg(hc_sec), 1) if hc_sec else None,
        "kill_sec_min": round(min(hc_sec), 1) if hc_sec else None,
        "sira3_pct": round(sira3 / n * 100, 1),
        "sira6_pct": round(sira6 / n * 100, 1),
        "vic3_pct": round(vic3 / n * 100, 1),
        "carry_pct": round(carry_hit / n * 100, 1),
        "noact_pct": round(noact_hit / n * 100, 1),
        "swift229_pct": round(swift229 / n * 100, 1),
        "indom205_pct": round(indom205 / n * 100, 1),
        "inv_pct": round(inv_act / n * 100, 1),
        "inv100_pct": round(inv100 / n * 100, 1),
        "mira_pct": round(mira_act / n * 100, 1),
        "visi_pct": round(visi_act / n * 100, 1),
        "ops_pct": {k: round(v / n * 100, 1) for k, v in op_hits.items()},
        "layers": {
            "叙拉古": [round(avg(sira_l), 1), int(mx(sira_l))],
            "谢拉格": [round(avg(kjerag_l), 1), int(mx(kjerag_l))],
            "维多利亚": [round(avg(vic_l), 1), int(mx(vic_l))],
            "迅捷": [round(avg(swift_l), 1), int(mx(swift_l))],
            "不屈": [round(avg(indom_l), 1), int(mx(indom_l))],
            "投资": [round(avg(inv_l), 1), int(mx(inv_l))],
            "奇迹": [round(avg(mira_l), 1), int(mx(mira_l))],
            "远见": [round(avg(visi_l), 1), int(mx(visi_l))],
        },
        "by_band": band_stats,
        "top3": top3,
    }


def fmt_sec(v):
    return f"{v:.1f}s" if v is not None else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net_path", help="Exported Rust net prefix (without .json)")
    ap.add_argument("out_dir", help="Output directory for bench.json and bench.md")
    ap.add_argument("--solo-games", type=int, default=40)
    ap.add_argument("--abyss-games", type=int, default=60)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sock = f"/tmp/sira_bench_{os.getpid()}.sock"
    if os.path.exists(sock):
        os.remove(sock)
    log_p = os.path.join(args.out_dir, "infer_bench.log")
    lf = open(log_p, "w")
    srv = subprocess.Popen(
        [sys.executable, os.path.join(ROOT, "training/econ/full/attn/infer_server.py"), sock],
        stdout=lf, stderr=subprocess.STDOUT,
    )
    lf.close()
    try:
        for _ in range(300):
            if os.path.exists(sock):
                break
            if srv.poll() is not None:
                raise RuntimeError(f"infer_server exited {srv.returncode}: {open(log_p).read()[-1000:]}")
            time.sleep(0.1)
        if not os.path.exists(sock):
            raise RuntimeError("infer_server socket timeout")

        chars, items = load_names()
        tmp_solo = f"/tmp/sira_bench_solo_{os.getpid()}"
        tmp_abyss = f"/tmp/sira_bench_abyss_{os.getpid()}"
        try:
            g_solo, t_solo = run_suite(
                sock, args.net_path, tmp_solo,
                os.path.join(CFG, "bossrules_s15_1x_solo.json"),
                os.path.join(ROOT, "training/econ/full/enemy_buffs_single20.json"),
                os.path.join(CFG, "curriculum_s3.json"),
                args.solo_games, args.seed, args.jobs,
            )
            g_abyss, t_abyss = run_suite(
                sock, args.net_path, tmp_abyss,
                os.path.join(CFG, "bossrules_s3_4p_abyss.json"),
                os.path.join(ROOT, "training/econ/full/enemy_buffs_multi_abyss.json"),
                os.path.join(CFG, "curriculum_s3.json"),
                args.abyss_games, args.seed + 1000, args.jobs,
            )
        finally:
            shutil.rmtree(tmp_solo, ignore_errors=True)
            shutil.rmtree(tmp_abyss, ignore_errors=True)

        st_solo = analyze(g_solo, chars, items)
        st_abyss = analyze(g_abyss, chars, items)
        res = {
            "label": args.label,
            "net_path": args.net_path,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "solo1x": st_solo,
            "abyss4p": st_abyss,
            "elapsed_sec": round(t_solo + t_abyss, 1),
        }
        with open(os.path.join(args.out_dir, "bench.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)

        def suite_md(title, st):
            lines = [
                f"### {title}（{st['n']} 局贪心，自适应 Ban 位，铃兰+贾维 50/50，`SH_STRICT_BANS=0`）",
                f"- 生存/击杀：`dead={st['dead_pct']}%` | **`FA_win={st['fa_pct']}%`** (`FA均伤={st['fa_dmg_pct']}%`, 最高 `{st['fa_max_dmg_pct']}%`) | **`HC_clear={st['hc_pct']}%`** | `HC_dmg={st['hc_dmg_pct']}%` (最高 `{st['hc_max_dmg_pct']}%`) | `HC_killSec={fmt_sec(st['kill_sec_avg'])}` (最快 `{fmt_sec(st['kill_sec_min'])}`)",
                f"- 体系涌现：`3叙拉古={st['sira3_pct']}%` | `6叙拉古={st['sira6_pct']}%` | `3维多利亚={st['vic3_pct']}%` | `转职大C={st['carry_pct']}%` | `不点亮叠层={st['noact_pct']}%` | `迅捷≥229={st['swift229_pct']}%` | `不屈≥205={st['indom205_pct']}%`",
                f"- 场下激活：`投资人={st['inv_pct']}%` (≥100: `{st['inv100_pct']}%`) | `奇迹={st['mira_pct']}%` | `远见={st['visi_pct']}%`",
                "- 核心干员：" + " / ".join(f"{k} `{v}%`" for k, v in st["ops_pct"].items()),
                "- 层数均值(最大)：" + " / ".join(f"{k} `{v[0]}({v[1]})`" for k, v in st["layers"].items()),
            ]
            for bk, bs in st["by_band"].items():
                bnm = "铃兰(band_gain)" if bk == "band_gain" else ("贾维(band_bond)" if bk == "band_bond" else bk)
                lines.append(f"- `{bnm}` (n={bs['n']}): `FA={bs['fa_pct']}%` (均伤 `{bs['fa_dmg_pct']}%`), `HC={bs['hc_pct']}%`, `HC_dmg={bs['hc_dmg_pct']}%`, `killSec={fmt_sec(bs['kill_sec'])}`")
            return "\n".join(lines)

        md_parts = [
            f"# 标准化评估报告 {args.label}",
            f"- 评估时间：`{res['timestamp']}`（耗时 `{res['elapsed_sec']}s`）",
            "",
            suite_md("四人联机终极模拟满员血池（4p Abyss, 32M–56M HP）", st_abyss),
            "",
            suite_md("单人 1× 规程 20 基准（1x Solo）", st_solo),
            "",
            "### 四人终极模拟 Top-3 最高输出阵容",
        ]
        for idx, t in enumerate(st_abyss["top3"], 1):
            st_str = f"隐藏击杀 {t['hc_sec']}s" if t["hcl"] else (f"隐藏伤害 {t['hc_pct']}%" if t["win"] else f"R14终极Boss伤害 {t['fa_pct']}%")
            md_parts.append(f"{idx}. **[{t['band']} · {t['boss']}] {st_str}** (`FA={'胜' if t['win'] else '负'}`)")
            md_parts.append(f"   - 盟约：{t['bonds']}")
            md_parts.append(f"   - 阵容：{t['board']}")
        md_text = "\n".join(md_parts) + "\n"
        with open(os.path.join(args.out_dir, "bench.md"), "w", encoding="utf-8") as f:
            f.write(md_text)
        print(md_text)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()
        if os.path.exists(sock):
            os.remove(sock)
        if os.path.exists(log_p):
            os.remove(log_p)


if __name__ == "__main__":
    main()
