"""Full Resumable Pipeline v3: Grandmaster v2.2 Teacher + ECON_AUTO_FACE=1 -> BC v3 -> 2p Abyss -> 4p Abyss PPO.

Upgrades over v2:
  1. ECON_AUTO_FACE=1 enabled across demo collection, BC eval, all PPO rollouts, and 6-suite eval:
     auto-aligns 铃兰/金铃兰 (front 1/2) & 塞雷娅 (front 1) on R1-R13 with V3_1_1 breakpoint cutoffs.
  2. Grandmaster Teacher v2.2: adds 缪尔赛思 (morph printer), 奥斯塔 (free-refresh loop), 耶拉 (ice printer),
     精打细算玩偶 / 复奏 / 安洁莉娜 / 金异拉, and 二本叙 pacing (hold L2 R2-R5, jump L4 R7-8, L5/L6 R9-11).
  3. 3-stage Abyss PPO ramp (50 + 50 + 50 = 150 iters x 400 games = 60,000 games) on RTX 5080.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

LOCAL_REPO = Path(r"C:\Users\15634\Documents\deepseek-harness\default-workspace\deployments\alpha-ark")
BASE = LOCAL_REPO / "training" / "linglan" / "runs" / "gh_siracusa_compare"
GH_REPO = BASE / "repo"
CFG = GH_REPO / "sira_abyss" / "cfg"
SH_ENV = GH_REPO / "engine" / "target" / "release" / "sh_env.exe"
WORK = BASE / "abyss_v3_autof"
INIT_PT = GH_REPO / "sira_abyss" / "checkpoints" / "rtx5080_v2_s3" / "net_latest.pt"
INIT_BIN = GH_REPO / "sira_abyss" / "checkpoints" / "rtx5080_v2_s3" / "net_latest"
ABYSS_CUR = BASE / "abyss_ramp" / "abyss_cur.json"
LF_LOADOUT = BASE / "loadout_sira_v3_1_1_lf.json"

sys.path.insert(0, str(BASE))
sys.path.insert(0, str(GH_REPO / "training" / "econ" / "full"))
sys.path.insert(0, str(GH_REPO / "training" / "econ" / "full" / "attn"))

import run_hybrid_tuned60 as mod  # noqa: E402
import sira_shaping  # noqa: E402
from tokens import Run  # noqa: E402
from model import AttnNet  # noqa: E402


def ensure_lf_loadout() -> str:
    LF_LOADOUT.write_bytes((CFG / "loadout_sira_v3_1_1.json").read_bytes().replace(b"\r\n", b"\n"))
    return str(LF_LOADOUT)


def make_v3_env(overrides: dict[str, str] | None = None) -> dict[str, str]:
    ov = {
        "SH_BIN": str(SH_ENV),
        "ECON_SH_ENV": str(SH_ENV),
        "SH_LOADOUT": ensure_lf_loadout(),
        "ECON_AUTO_FACE": "1",
    }
    if overrides:
        ov.update(overrides)
    return mod.make_env(ov)


def pro_metrics_v3(gs: list[dict]) -> dict:
    inv_act = inv100 = sira6 = sira200 = sira300 = g_suz = g_lap = kj_r = sira_d = 0
    closure = saria = tin = muel = aosta = yera = morph_n = 0
    inv_max = sira_max = 0
    for g in gs:
        r = g.get("real") or {}
        snap = r.get("lend") or r.get("l14")
        if not snap:
            continue
        bs = snap.get("bonds") or {}
        ivc, ivt, ivl = bs.get("investShip") or [0, 0, 0]
        sc, st, sl = bs.get("siracusaShip") or [0, 0, 0]
        if ivt >= 1 or ivc >= 3: inv_act += 1
        if float(ivl) >= 100: inv100 += 1
        if int(ivl) > inv_max: inv_max = int(ivl)
        if st >= 2 or sc >= 6: sira6 += 1
        if float(sl) >= 200: sira200 += 1
        if float(sl) >= 300: sira300 += 1
        if int(sl) > sira_max: sira_max = int(sl)
        board = snap.get("board") or []
        cids = [e[0] for e in board if e]
        if "chess_char_5_12_b" in cids: g_suz += 1
        if "chess_char_6_06_b" in cids: g_lap += 1
        if any(c.startswith("chess_char_5_21_") for c in cids): closure += 1
        if any(c.startswith("chess_char_5_17_") for c in cids): saria += 1
        if any(c.startswith("chess_char_2_15_") for c in cids): tin += 1
        if any(c.startswith("chess_char_6_19_") for c in cids): muel += 1
        if any(c.startswith("chess_char_2_08_") for c in cids): aosta += 1
        if any(c.startswith("chess_char_3_08_") for c in cids): yera += 1
        if any("chess_item_6_03_e_a" in (e[1] or []) for e in board if e): morph_n += 1
        for e in board:
            if not e: continue
            cid, eq = e[0], e[1] or []
            if "chess_item_6_03_e_a" in eq:
                if cid.startswith("chess_char_3_13_") and any(x.startswith("chess_item_4_10_e_") for x in eq): kj_r += 1
                if cid.startswith("chess_char_6_14_") and any(x.startswith("chess_item_3_01_e_") for x in eq): sira_d += 1
    n = max(1, len(gs))
    return {
        "sira6_n": sira6, "sira200_n": sira200, "sira300_n": sira300, "sira_max": sira_max,
        "inv_act_pct": round(inv_act / n * 100, 1), "inv100_n": inv100, "inv_max": inv_max,
        "gold_suz_n": g_suz, "gold_lap_n": g_lap, "kj_rendong_n": kj_r, "sira_degen_n": sira_d,
        "muel_n": muel, "aosta_n": aosta, "yera_n": yera, "closure_n": closure, "saria_n": saria, "tin_n": tin, "morph_n": morph_n,
    }


def collect_batch(name: str, overrides: dict[str, str], games: int, seed: int, greedy: str) -> Path:
    out_dir = WORK / "demos" / name
    if out_dir.exists() and (out_dir / "games.json").exists() and (out_dir / "ti.i16").exists() and (out_dir / "ti.i16").stat().st_size > 0:
        print(f"[COLLECT] reusing cached {name}", flush=True)
        return out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_v3_env(dict(overrides, SH_TOK="1", SH_LITE="0"))
    env.pop("SH_HC_BRANCH", None)
    cmd = [str(SH_ENV), str(out_dir), "policy", str(games), str(seed), str(INIT_BIN), greedy, "16"]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(GH_REPO / "training" / "econ" / "full"), env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"collect {name} failed: {p.stderr[-1000:]}")
    obs_f = out_dir / "obs.f16"
    if obs_f.exists():
        obs_f.unlink()
    print(f"[COLLECT] {name:18s} {games}g (greedy={greedy}) done in {dt:.1f}s", flush=True)
    return out_dir


def score_demo_v3(g: dict, is_anchor: bool) -> float:
    r = g.get("real") or {}
    if g.get("err") or r.get("dead"):
        return 0.0
    win = bool(r.get("win"))
    hcl = bool(r.get("hcl"))
    if is_anchor:
        return 0.75 if (hcl or win) else 0.0

    bd = sira_shaping.breakdown(g)
    sh = bd["total"]
    snap = r.get("lend") or r.get("l14") or {}
    bs = snap.get("bonds") or {}
    board = snap.get("board") or []
    sc, st, sl = bs.get("siracusaShip") or [0, 0, 0]
    ivc, ivt, ivl = bs.get("investShip") or [0, 0, 0]
    kc, kt, kl = bs.get("kjeragShip") or [0, 0, 0]
    sl_f = float(sl)
    ivl_f = float(ivl)
    sira6 = (st >= 2 or sc >= 6)
    sira3 = (st >= 1 or sc >= 3)
    inv_act = (ivt >= 1 or ivc >= 3)
    inv100 = ivl_f >= 100.0
    cids = [e[0] for e in board if e]
    gold_suz = "chess_char_5_12_b" in cids
    gold_lap = "chess_char_6_06_b" in cids
    has_muel = any(c.startswith("chess_char_6_19_") for c in cids)
    has_aosta = any(c.startswith("chess_char_2_08_") for c in cids)
    has_closure_saria = any(c.startswith("chess_char_5_21_") for c in cids) and any(c.startswith("chess_char_5_17_") for c in cids)
    has_kj_r = any(e and e[0].startswith("chess_char_3_13_") and "chess_item_6_03_e_a" in (e[1] or []) and any(x.startswith("chess_item_4_10_e_") for x in (e[1] or [])) for e in board)
    has_sira_d = any(e and e[0].startswith("chess_char_6_14_") and "chess_item_6_03_e_a" in (e[1] or []) and any(x.startswith("chess_item_3_01_e_") for x in (e[1] or [])) for e in board)
    has_core_op = any(c.startswith(("chess_char_5_13_", "chess_char_3_13_", "chess_char_4_16_", "chess_char_6_14_", "chess_char_5_21_", "chess_char_6_19_")) for c in cids)

    is_mega = sira6 or inv100 or has_kj_r or has_sira_d or has_closure_saria or has_muel or (gold_suz and sira3) or gold_lap or (sl_f >= 180.0)
    if not win and not is_mega:
        return 0.0
    if win and not (sira3 or inv_act or is_mega or sh >= 1.5 or has_core_op or kt >= 1):
        return 0.0

    w = (1.3 if win else 0.7) + (1.0 if hcl else 0.0) + 0.35 * sh
    if sira6: w += 2.8
    elif sira3: w += 0.8
    if sl_f >= 300.0: w += 2.5
    elif sl_f >= 200.0: w += 1.5
    elif sl_f >= 140.0: w += 0.7
    if inv100: w += 2.6
    elif inv_act: w += 1.2
    if gold_suz: w += 1.3
    if gold_lap: w += 1.3
    if has_muel: w += 1.5
    if has_aosta and sl_f >= 100.0: w += 0.6
    if has_kj_r: w += 2.5
    if has_sira_d: w += 2.5
    if has_closure_saria: w += 1.5
    return min(w, 8.5)


class DemoShard:
    def __init__(self, d: Path, is_anchor: bool):
        self.name = d.name
        meta = json.loads((d / "games.json").read_text(encoding="utf-8"))
        dyn = meta["DYN"]
        r = Run(str(d), obs=False)
        self.ti = torch.from_numpy(np.ascontiguousarray(np.asarray(r.ti)))
        self.tf = torch.from_numpy(np.ascontiguousarray(np.asarray(r.tf)))
        self.cp = torch.from_numpy(np.ascontiguousarray(np.asarray(r.cp)))
        self.cd = torch.from_numpy(np.fromfile(d / "cd.f16", np.float16).reshape(r.K, dyn))
        self.ct = torch.from_numpy(np.ascontiguousarray(r.ct))
        self.cA = torch.from_numpy(np.ascontiguousarray(r.cA.astype(np.int16)))
        self.cB = torch.from_numpy(np.ascontiguousarray(r.cB.astype(np.int16)))
        self.cI = torch.from_numpy(np.ascontiguousarray(r.cI.astype(np.int16)))
        self.cY = torch.from_numpy(np.fromfile(d / "cY.u8", np.uint8))
        self.toff = torch.from_numpy(np.ascontiguousarray(r.toff))
        self.koff = torch.from_numpy(np.ascontiguousarray(r.koff))
        self.tn = torch.from_numpy(np.ascontiguousarray(r.tn))
        self.kc = torch.from_numpy(np.ascontiguousarray(r.kc))
        self.a = torch.from_numpy(np.ascontiguousarray(r.a.astype(np.int64)))
        self.kc_np = r.kc
        self.tn_np = r.tn

        step_ixs, step_ws, kept = [], [], []
        for g in meta.get("games", []):
            w = score_demo_v3(g, is_anchor)
            if w <= 0.0:
                continue
            kept.append(g)
            s, n = g["start"], g["n"]
            ix = np.arange(s, s + n, dtype=np.int64)
            ix = ix[r.kc[ix] > 1]
            if len(ix):
                step_ixs.append(ix)
                step_ws.append(np.full(len(ix), w, dtype=np.float32))
        self.kept_games = kept
        self.step_ix = np.concatenate(step_ixs) if step_ixs else np.zeros(0, dtype=np.int64)
        self.step_w = np.concatenate(step_ws) if step_ws else np.zeros(0, dtype=np.float32)

    def batch(self, ix_np: np.ndarray, dev: torch.device):
        i = torch.as_tensor(ix_np, dtype=torch.long)
        tn, kc = self.tn[i], self.kc[i]
        Tm = -(-int(self.tn_np[ix_np].max()) // 16) * 16
        Km = -(-int(self.kc_np[ix_np].max()) // 32) * 32
        ar_t, ar_k = torch.arange(Tm), torch.arange(Km)
        tm = ar_t[None] < tn[:, None]
        km = ar_k[None] < kc[:, None]
        tix = torch.where(tm, self.toff[i][:, None] + ar_t[None], torch.zeros_like(tm, dtype=torch.long))
        kix = torch.where(km, self.koff[i][:, None] + ar_k[None], torch.zeros_like(km, dtype=torch.long))
        b = dict(
            ti=self.ti[tix] * tm[..., None], tf=self.tf[tix].float(), tmask=tm,
            ct=self.ct[kix].long(), cA=self.cA[kix].long(), cB=self.cB[kix].long(),
            cI=self.cI[kix].long(), cY=self.cY[kix].long(), cd=self.cd[kix].float(),
            cp=torch.where(km[..., None], self.cp[kix].long(), torch.full((len(ix_np), Km, 2), -1, dtype=torch.long)),
            cmask=km,
        )
        return {k: v.to(dev, non_blocking=True) for k, v in b.items()}, self.a[i].to(dev, non_blocking=True)


def eval_suites(tag: str, net_bin: Path, out_root: Path, chars: dict, items: dict, games_4p: int = 128, auto_face: str = "1") -> dict:
    mod.WORK_DIR = out_root
    mod.SH_ENV = SH_ENV
    lf = ensure_lf_loadout()
    abyss_buffs = str(GH_REPO / "training" / "econ" / "full" / "enemy_buffs_multi_abyss.json")
    solo_buffs = str(GH_REPO / "training" / "econ" / "full" / "enemy_buffs_single20.json")
    common = {"SH_STRICT_BANS": "0", "ECON_SIRA_TEACHER": "0", "ECON_AUTO_FACE": auto_face, "SH_LOADOUT": lf, "SH_BIN": str(SH_ENV), "ECON_SH_ENV": str(SH_ENV)}
    suites = {
        "abyss4p_s3": (dict(common, SH_CURRICULUM=str(CFG / "curriculum_s3.json"),
                            SH_BOSSRULES=str(CFG / "bossrules_s3_4p_abyss.json"), SH_ENEMY_BUFFS=abyss_buffs), games_4p, 9530000),
        "abyss4p_gain": (dict(common, ECON_BAND="band_gain",
                              SH_BOSSRULES=str(CFG / "bossrules_s3_4p_abyss.json"), SH_ENEMY_BUFFS=abyss_buffs), games_4p, 9532000),
        "abyss4p_bonus": (dict(common, ECON_BAND="band_bonus",
                               SH_BOSSRULES=str(CFG / "bossrules_s3_4p_abyss.json"), SH_ENEMY_BUFFS=abyss_buffs), 64, 9531000),
        "abyss2p_s3": (dict(common, SH_CURRICULUM=str(CFG / "curriculum_s3.json"),
                            SH_BOSSRULES=str(CFG / "bossrules_s2_2p_abyss.json"), SH_ENEMY_BUFFS=abyss_buffs), 64, 9533000),
        "solo1x_s3": (dict(common, SH_CURRICULUM=str(CFG / "curriculum_s3.json"),
                           SH_BOSSRULES=str(CFG / "bossrules_s15_1x_solo.json"), SH_ENEMY_BUFFS=solo_buffs), 128, 9500000),
        "solo1x_bonus": (dict(common, ECON_BAND="band_bonus",
                              SH_BOSSRULES=str(CFG / "bossrules_s15_1x_solo.json"), SH_ENEMY_BUFFS=solo_buffs), 128, 9520000),
    }
    res = {}
    print(f"\n=== EVALUATION: {tag} (ECON_AUTO_FACE={auto_face}) ===", flush=True)
    for sname, (ov, g, sd) in suites.items():
        st = mod.eval_net(tag, sname, net_bin, ov, g, sd, chars, items)
        gs = [x for x in json.loads((out_root / "evals" / f"{sname}_{tag}" / "games.json").read_text(encoding="utf-8")).get("games", []) if not x.get("err")]
        pm = pro_metrics_v3(gs)
        st["pro"] = pm
        print(f"   [{sname}] pro={pm} ops={st['ops_pct']} maxL={st['layers_max']}", flush=True)
        res[sname] = st
    return res


def run_bc_v3(chars: dict, items: dict) -> Path:
    bc_pt = WORK / "bc_v3_warmstart.pt"
    bc_bin = WORK / "bc_v3_warmstart"
    bc_done = WORK / "bc_v3_done.json"
    if bc_done.exists() and bc_pt.exists():
        print(f"=== SKIPPING COMPLETED BC v3 ({bc_pt}) ===", flush=True)
        return bc_pt

    print("=== STEP 1: COLLECT GRANDMASTER v2.2 + AUTO_FACE DEMOS (4,096 TEACHER + 512 CLEAN ANCHOR) ===", flush=True)
    s3_ov = {"SH_CURRICULUM": str(CFG / "curriculum_s3.json"), "SH_STRICT_BANS": "0"}
    specs = [
        ("s3_s22_g1",    dict(s3_ov, ECON_SIRA_TEACHER="2.2"), 768, 9920000, "1", False),
        ("s3_s28_g1",    dict(s3_ov, ECON_SIRA_TEACHER="2.8"), 768, 9921000, "1", False),
        ("s3_s34_g1",    dict(s3_ov, ECON_SIRA_TEACHER="3.4"), 768, 9922000, "1", False),
        ("s3_s35_g0",    dict(s3_ov, ECON_SIRA_TEACHER="3.5"), 512, 9923000, "0", False),
        ("gain_s28_g1",  {"ECON_BAND": "band_gain", "SH_STRICT_BANS": "0", "ECON_SIRA_TEACHER": "2.8"}, 512, 9924000, "1", False),
        ("gain_s35_g0",  {"ECON_BAND": "band_gain", "SH_STRICT_BANS": "0", "ECON_SIRA_TEACHER": "3.5"}, 256, 9925000, "0", False),
        ("bonus_s30_g1", {"ECON_BAND": "band_bonus", "SH_STRICT_BANS": "0", "ECON_SIRA_TEACHER": "3.0"}, 512, 9926000, "1", False),
        ("anc_solo_g1",  {"SH_CURRICULUM": str(ABYSS_CUR), "SH_STRICT_BANS": "0", "ECON_SIRA_TEACHER": "0.0"}, 256, 9927000, "1", True),
        ("anc_2p_g1",    {"SH_CURRICULUM": str(ABYSS_CUR), "SH_STRICT_BANS": "0", "ECON_SIRA_TEACHER": "0.0",
                          "SH_BOSSRULES": str(CFG / "bossrules_s2_2p_abyss.json"),
                          "SH_ENEMY_BUFFS": str(GH_REPO / "training" / "econ" / "full" / "enemy_buffs_multi_abyss.json")}, 256, 9928000, "1", True),
    ]
    shards: list[DemoShard] = []
    kept_teacher = []
    for name, ov, games, seed, greedy, is_anc in specs:
        d = collect_batch(name, ov, games, seed, greedy)
        sh = DemoShard(d, is_anc)
        shards.append(sh)
        if not is_anc:
            kept_teacher.extend(sh.kept_games)
        print(f"  -> {name:14s}: kept {len(sh.kept_games):3d}/{games} games, {len(sh.step_ix):6d} steps (anchor={is_anc})", flush=True)

    st_t = mod.analyze_games(kept_teacher, chars, items)
    pm_t = pro_metrics_v3(kept_teacher)
    print(f"\n[FILTERED V2.2 TEACHER POOL] n={st_t['n']} FA={st_t['fa_pct']}% HCL={st_t['hcl_pct']}% 3S={st_t['sira3_pct']}% 6S={st_t['sira6_pct']}% pro={pm_t}", flush=True)
    print(f"  ops={st_t['ops_pct']} maxL={st_t['layers_max']}", flush=True)

    print("\n=== STEP 2: SUPERVISED BC v3 ON RTX 5080 ===", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(INIT_PT, map_location="cpu", weights_only=False)
    sd = ck.get("net", ck)
    L = len({k.split(".")[2] for k in sd if k.startswith("enc.layers.")})
    d_dim = sd["emb.weight"].shape[1]
    ffn = sd["enc.layers.0.linear1.weight"].shape[0]
    dyn = sd["ldyn.weight"].shape[1]

    net = AttnNet(d=d_dim, layers=L, heads=4, ffn=ffn, dyn=dyn).to(dev)
    net.load_state_dict(sd)
    ref = AttnNet(d=d_dim, layers=L, heads=4, ffn=ffn, dyn=dyn).to(dev)
    ref.load_state_dict(sd)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    pairs_sh, pairs_ix, pairs_w = [], [], []
    for si, sh in enumerate(shards):
        if len(sh.step_ix) == 0: continue
        pairs_sh.append(np.full(len(sh.step_ix), si, dtype=np.int32))
        pairs_ix.append(sh.step_ix)
        pairs_w.append(sh.step_w)
    all_sh = np.concatenate(pairs_sh)
    all_ix = np.concatenate(pairs_ix)
    all_w = np.concatenate(pairs_w)
    all_w = all_w / float(all_w.mean())
    total_steps = len(all_ix)
    print(f"Total BC v3 steps: {total_steps} across {len(shards)} shards (dev={dev})", flush=True)

    epochs = 4
    mb = 256
    kl_w = 0.04
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4, fused=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * max(1, total_steps // mb), eta_min=2e-5)
    rng = np.random.default_rng(321)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        ce_s = kl_s = acc_s = n_s = 0.0
        batches = []
        for si in range(len(shards)):
            m = np.where(all_sh == si)[0]
            if len(m) == 0: continue
            rng.shuffle(m)
            for s0 in range(0, len(m), mb):
                sub = m[s0:s0 + mb]
                if len(sub) >= 16: batches.append((si, sub))
        rng.shuffle(batches)
        for si, sub in batches:
            b, a_tgt = shards[si].batch(all_ix[sub], dev)
            w = torch.as_tensor(all_w[sub], dtype=torch.float32, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                lg, _ = net(b)
            lg = lg.float()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                rlg, _ = ref(b)
            rlg = rlg.float()
            logp = F.log_softmax(lg, dim=-1)
            rlogp = F.log_softmax(rlg, dim=-1)
            kl = (logp.exp() * (logp - rlogp)).masked_fill(~b["cmask"], 0.0).sum(dim=-1)
            ce = F.nll_loss(logp, a_tgt, reduction="none")
            loss = (w * (ce + kl_w * kl)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            bsz = len(sub)
            ce_s += float(ce.mean().item()) * bsz
            kl_s += float(kl.mean().item()) * bsz
            acc_s += float((lg.argmax(dim=-1) == a_tgt).float().mean().item()) * bsz
            n_s += bsz
        print(f"[BC v3 ep {ep+1}/{epochs}] ce={ce_s/n_s:.4f} kl={kl_s/n_s:.4f} acc={acc_s/n_s*100:.2f}% ({time.time()-t0:.1f}s)", flush=True)

    torch.save({"net": {k: v.detach().cpu() for k, v in net.state_dict().items()}}, bc_pt)
    p = subprocess.run([sys.executable, str(GH_REPO / "training" / "econ" / "full" / "attn" / "export.py"), str(bc_pt), str(bc_bin)], capture_output=True, text=True)
    if p.returncode != 0: raise RuntimeError(p.stderr)
    print(p.stdout.strip(), flush=True)

    # Free shard memmaps and clean heavy demo binary files now that BC v3 is saved
    del shards
    ev = eval_suites("bc_v3", bc_bin, WORK / "bc_v3_eval", chars, items, games_4p=64, auto_face="1")
    bc_done.write_text(json.dumps({"teacher_pool": pm_t, "bc_steps": total_steps, "evals": ev}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    demos_dir = WORK / "demos"
    if demos_dir.exists():
        shutil.rmtree(demos_dir, ignore_errors=True)
    return bc_pt


def run_ppo_stage(name: str, init_pt: Path, boss_fn: str, iters: int, alpha: str, klc: str, lr: str, ent: str, chars: dict, items: dict, games_4p: int = 128) -> Path:
    sdir = WORK / name
    rdir = sdir / "ppo_run"
    done_f = sdir / "done.json"
    final_pt = rdir / f"net_{iters - 1:03d}.pt"
    if done_f.exists() and final_pt.exists():
        print(f"=== SKIPPING COMPLETED STAGE {name} ({final_pt}) ===", flush=True)
        return final_pt
    rdir.mkdir(parents=True, exist_ok=True)
    print(f"\n============================================================", flush=True)
    print(f"[{name}] init={init_pt.name} boss={boss_fn} iters={iters} alpha={alpha} klc={klc} lr={lr} ent={ent} AUTO_FACE=1", flush=True)
    print(f"============================================================", flush=True)
    train_env = make_v3_env({
        "SH_CURRICULUM": str(ABYSS_CUR),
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
    cmd = [sys.executable, "-X", "utf8", "-u", str(GH_REPO / "training" / "econ" / "full" / "attn" / "ppo_attn.py"),
           str(init_pt), str(rdir), str(iters), "400", "16"]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(GH_REPO), env=train_env)
    dt = round(time.time() - t0, 1)
    if p.returncode != 0: raise RuntimeError(f"{name} failed: {p.returncode}")
    print(f"=== STAGE {name} FINISHED IN {dt}s ===", flush=True)
    ev = eval_suites(name, rdir / "cur", sdir, chars, items, games_4p=games_4p, auto_face="1")
    done_f.write_text(json.dumps({"stage": name, "boss": boss_fn, "iters": iters, "alpha": alpha, "auto_face": 1, "train_sec": dt, "evals": ev}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return final_pt


def main():
    assert INIT_PT.exists(), f"Missing {INIT_PT}"
    assert SH_ENV.exists(), f"Missing {SH_ENV}"
    WORK.mkdir(parents=True, exist_ok=True)
    chars, items = mod.load_names()

    bc_pt = run_bc_v3(chars, items)
    pt_a = run_ppo_stage("v3_stageA_2p_autof", bc_pt, "bossrules_s2_2p_abyss.json", 50, "0.85", "0.008", "2.5e-5", "0.004", chars, items, games_4p=64)
    pt_b = run_ppo_stage("v3_stageB_4p_guide", pt_a, "bossrules_s3_4p_abyss.json", 50, "0.40", "0.006", "2.0e-5", "0.003", chars, items, games_4p=128)
    pt_c = run_ppo_stage("v3_stageC_4p_pure", pt_b, "bossrules_s3_4p_abyss.json", 50, "0.00", "0.005", "1.2e-5", "0.002", chars, items, games_4p=128)
    print(f"\nALL V3 PIPELINE STAGES COMPLETE! Final: {pt_c}", flush=True)


if __name__ == "__main__":
    main()
