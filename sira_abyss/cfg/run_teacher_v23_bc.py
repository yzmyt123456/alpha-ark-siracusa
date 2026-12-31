#!/usr/bin/env python3
"""Grandmaster v2.3 Siracusa Teacher -> Demo Collection + Filtered Behavioral Cloning (BC) Warmstart (WSL2 / RTX 5070).

Collects expert demonstrations using `ECON_SIRA_TEACHER` (v2.3) + `ECON_AUTO_FACE=1` on top of v0.85,
filters for high-value Siracusa / Kjerag / Victoria / Investor-100L / Morph-Carry / Swift-229 trajectories
mixed with clean anchor wins (to prevent catastrophic forgetting), trains a BC warmstart checkpoint,
exports Rust weights, and runs standardized benchmark.
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/mnt/c/weishu/alpha-ark")
CFG = ROOT / "runs" / "sira_abyss_cfg"
sys.path.insert(0, str(ROOT / "training" / "econ" / "full"))
sys.path.insert(0, str(ROOT / "training" / "econ" / "full" / "attn"))

import sira_shaping  # noqa: E402
from tokens import Run  # noqa: E402
from model import AttnNet  # noqa: E402


def make_env(sock: str, overrides: dict) -> dict:
    env = dict(os.environ)
    env.update({
        "SP_REPO": str(ROOT / "third_party/Stronghold-Protocol"),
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
        "ECON_DIY_POOL": str(ROOT / "data/pool/diy_pool.json"),
        "SH_DIY": str(ROOT / "engine/diy_v3_1_1.json"),
        "ECON_DIY_TIERS": "5",
        "ECON_MORPHFEAT": "1",
        "ECON_LINEUP14": "1",
        "ECON_POTENTIAL": "1",
        "ECON_CULTIVATE": "6=3,*=0",
        "ECON_GEN_RS": str(ROOT / "models/placement-v0.3.0.genrs"),
        "ECON_GEN_MODE": "b",
        "ECON_MODE": "mode_single_20",
        "SH_BIN": str(CFG / "sh_env_sira"),
        "SH_TABLES": str(CFG / "tables_sira_v3_1_1.json"),
        "SH_LOADOUT": str(CFG / "loadout_sira_v3_1_1.json"),
        "SH_SIMDATA": str(CFG / "simdata_sira_v3_1_1_diy_p1.json"),
        "SH_STRICT_BANS": "0",
        "SH_EQUIP_BAN": "",
        "SH_MAP_FEAT": "1",
        "ECON_CMD_CAND": "1",
        "ECON_LAYER_FULL": "1",
        "ECON_PREP_SIM": "1",
        "ECON_FACE_GEAR": "1",
        "ECON_AUTO_FACE": "1",
        "ECON_NO_ITEM_SELL": "1",
        "ECON_OFFER_WAIT": "1",
        "SH_ITEM_ROW": "1",
        "ECON_ITEM_DESTROY": "0",
        "ECON_OFFER_FEAT": "1",
        "ECON_MERGE_FEAT": "1",
        "SH_NO_AUTOSELL": "1",
        "SH_OFFER_LOCK": "1",
        "SH_TOK": "1",
        "SH_LITE": "0",
        "ECON_INFER_SOCK": sock,
        "ECON_REAL_SURV": "5",
        "ECON_REAL_FA": "10",
        "ECON_REAL_HC": "20",
        "ECON_REAL_TB_MODE": "inverse",
        "ECON_REAL_TB_T0": "10",
        "ECON_REAL_TB_FA_MAX": "25",
        "ECON_REAL_TB_HC_MAX": "70",
    })
    for k in ("SH_ONLY_CORE", "SH_BOND_BANS", "ECON_BAND", "ECON_GEN", "SH_HC_BRANCH"):
        env.pop(k, None)
    env.update(overrides)
    return env


def score_demo_v23(g: dict, is_anchor: bool) -> float:
    r = g.get("real") or {}
    if g.get("err") or r.get("dead"):
        return 0.0
    win = bool(r.get("win"))
    hcl = bool(r.get("hcl"))
    if is_anchor:
        snap0 = r.get("lend") or r.get("l14") or {}
        bs0 = snap0.get("bonds") or {}
        _, st0, _ = bs0.get("siracusaShip") or [0, 0, 0]
        return (0.65 if st0 >= 1 else 0.25) if (hcl or win) else 0.0

    bd = sira_shaping.breakdown(g)
    sh = bd["total"]
    snap = r.get("lend") or r.get("l14") or {}
    bs = snap.get("bonds") or {}
    board = snap.get("board") or []
    sc, st, sl = bs.get("siracusaShip") or [0, 0, 0]
    ivc, ivt, ivl = bs.get("investShip") or [0, 0, 0]
    kc, kt, kl = bs.get("kjeragShip") or [0, 0, 0]
    vc, vt, vl = bs.get("victoriaShip") or [0, 0, 0]
    _, pt, _ = bs.get("preciShip") or [0, 0, 0]
    _, at, _ = bs.get("arcaneShip") or [0, 0, 0]
    _, _, swl = bs.get("swiftShip") or [0, 0, 0]
    _, _, inl = bs.get("indomShip") or [0, 0, 0]

    sira6 = (st >= 2 or sc >= 6)
    sira3 = (st >= 1 or sc >= 3)
    inv_act = (ivt >= 1 or ivc >= 3)
    inv100 = float(ivl) >= 100.0
    vic3 = (vt >= 1 or vc >= 3)
    kj3 = (kt >= 1 or kc >= 3)
    sw229 = float(swl) >= 229.0
    in205 = float(inl) >= 205.0

    # Purity filter: reject Tier-2 (3+) Precision/Arcane relapse games unless 6-Siracusa or (3-Siracusa + Investor) or winning Siracusa!
    if (pt >= 2 or at >= 2) and not (sira6 or (sira3 and inv_act) or (win and sira3 and float(sl) >= 100.0)):
        return 0.0

    cids = [e[0] for e in board if e]
    gold_suz = "chess_char_5_12_b" in cids
    gold_lap = "chess_char_6_06_b" in cids
    core_ops = sum(1 for p in ("chess_char_5_13_", "chess_char_3_13_", "chess_char_4_16_", "chess_char_6_14_", "chess_char_6_12_") if any(c.startswith(p) for c in cids))
    has_morph_carry = False
    for e in board:
        if not e:
            continue
        cid, eq = e[0], e[1] or []
        if "chess_item_6_03_e_a" in eq:
            if cid.startswith(("chess_char_3_13_", "chess_char_6_14_", "chess_char_5_13_", "chess_char_6_06_", "chess_char_4_16_")):
                has_morph_carry = True

    is_mega = sira6 or inv100 or (sira3 and inv_act) or (sira3 and has_morph_carry) or sw229 or in205 or (sira3 and (kj3 or vic3)) or (sira3 and float(sl) >= 180.0)
    if not win and not is_mega:
        return 0.0
    if win and not (sira3 or inv_act or is_mega or sh >= 1.8):
        return 0.0

    w = (1.8 if win else 0.55) + (1.5 if hcl else 0.0) + 0.30 * sh + 0.55 * core_ops
    if sira6:
        w += 4.0
    elif sira3:
        w += 1.0
    if inv_act:
        w += 2.2
    if inv100:
        w += 1.5
    if kj3 or vic3:
        w += 1.8
    if sw229:
        w += 1.5
    if in205:
        w += 1.2
    if has_morph_carry:
        w += 2.8
    if gold_suz:
        w += 1.0
    if gold_lap:
        w += 1.2
    return min(w, 10.0)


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
            w = score_demo_v23(g, is_anchor)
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
        self.total_games = len(meta.get("games", []))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pt", default=str(ROOT / "sira_abyss/checkpoints/rtx5080_v2_s3/net_latest.pt"))
    ap.add_argument("--init-bin", default=str(ROOT / "sira_abyss/checkpoints/rtx5080_v2_s3/net_latest"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs/sira_bc_v23"))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--mb", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--kl-anchor", type=float, default=0.05)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--reuse-demos", action="store_true")
    ap.add_argument("--no-anchor", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    demos_dir = Path("/dev/shm/sira_bc_v23_demos")
    out_dir.mkdir(parents=True, exist_ok=True)
    demos_dir.mkdir(parents=True, exist_ok=True)

    sock = f"/tmp/sira_bc_v23_{os.getpid()}.sock"
    if os.path.exists(sock):
        os.remove(sock)
    log_p = out_dir / "infer_bc.log"
    lf = open(log_p, "w")
    srv = subprocess.Popen(
        [sys.executable, str(ROOT / "training/econ/full/attn/infer_server.py"), sock],
        stdout=lf, stderr=subprocess.STDOUT,
    )
    lf.close()

    try:
        for _ in range(300):
            if os.path.exists(sock):
                break
            if srv.poll() is not None:
                raise RuntimeError(f"infer_server exited {srv.returncode}")
            time.sleep(0.1)

        solo_boss = str(CFG / "bossrules_s15_1x_solo.json")
        solo_buffs = str(ROOT / "training/econ/full/enemy_buffs_single20.json")
        abyss2p_boss = str(CFG / "bossrules_s2_2p_abyss.json")
        abyss_buffs = str(ROOT / "training/econ/full/enemy_buffs_multi_abyss.json")
        cur_s3 = str(CFG / "curriculum_s3.json")

        specs = [
            ("solo_t18_g1", {"SH_CURRICULUM": cur_s3, "SH_BOSSRULES": solo_boss, "SH_ENEMY_BUFFS": solo_buffs, "ECON_SIRA_TEACHER": "1.8"}, 640, 9960000, "1", False),
            ("solo_t18_g0", {"SH_CURRICULUM": cur_s3, "SH_BOSSRULES": solo_boss, "SH_ENEMY_BUFFS": solo_buffs, "ECON_SIRA_TEACHER": "1.8"}, 480, 9961000, "0", False),
            ("solo_t22_g0", {"SH_CURRICULUM": cur_s3, "SH_BOSSRULES": solo_boss, "SH_ENEMY_BUFFS": solo_buffs, "ECON_SIRA_TEACHER": "2.2"}, 560, 9962000, "0", False),
            ("abyss2p_t18", {"SH_CURRICULUM": cur_s3, "SH_BOSSRULES": abyss2p_boss, "SH_ENEMY_BUFFS": abyss_buffs, "ECON_SIRA_TEACHER": "1.8"}, 480, 9963000, "1", False),
        ]
        if not args.no_anchor:
            specs.append(("anchor_solo", {"SH_CURRICULUM": cur_s3, "SH_BOSSRULES": solo_boss, "SH_ENEMY_BUFFS": solo_buffs, "ECON_SIRA_TEACHER": "0"}, 60, 9964000, "1", True))

        shards = []
        for name, ov, games, seed, greedy, is_anchor in specs:
            d = demos_dir / name
            t0 = time.time()
            if not (args.reuse_demos and (d / "games.json").exists()):
                if d.exists():
                    shutil.rmtree(d)
                d.mkdir(parents=True, exist_ok=True)
                env = make_env(sock, ov)
                cmd = [str(CFG / "sh_env_sira"), str(d), "policy", str(games), str(seed), args.init_bin, greedy, str(args.jobs)]
                p = subprocess.run(cmd, cwd=str(ROOT / "training/econ/full"), env=env, capture_output=True, text=True)
                if p.returncode != 0:
                    raise RuntimeError(f"collect {name} failed: {p.stderr[-1200:]}")
                obs_f = d / "obs.f16"
                if obs_f.exists():
                    obs_f.unlink()
            sh = DemoShard(d, is_anchor)
            n_k = len(sh.kept_games)
            n_s6 = sum(1 for g in sh.kept_games if ((g.get("real", {}).get("lend") or g.get("real", {}).get("l14") or {}).get("bonds", {}).get("siracusaShip") or [0, 0, 0])[1] >= 2)
            n_iv = sum(1 for g in sh.kept_games if ((g.get("real", {}).get("lend") or g.get("real", {}).get("l14") or {}).get("bonds", {}).get("investShip") or [0, 0, 0])[1] >= 1)
            n_win = sum(1 for g in sh.kept_games if g.get("real", {}).get("win"))
            n_hc = sum(1 for g in sh.kept_games if g.get("real", {}).get("hcl"))
            print(f"[COLLECT] {name:12s}: {n_k:3d}/{sh.total_games} kept (win={n_win}, hc={n_hc}, 6sira={n_s6}, inv={n_iv}, {len(sh.step_ix):6d} steps) in {time.time()-t0:.1f}s", flush=True)
            if len(sh.step_ix) > 0:
                shards.append(sh)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()
        if os.path.exists(sock):
            os.remove(sock)

    if not shards:
        raise RuntimeError("No demos kept!")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s_init = torch.load(args.init_pt, map_location="cpu", weights_only=False)
    sd_init = s_init["net"] if "net" in s_init else s_init
    net = AttnNet(dyn=sd_init["ldyn.weight"].shape[1], team=False).to(dev)
    net.load_state_dict(sd_init)
    ref = AttnNet(dyn=sd_init["ldyn.weight"].shape[1], team=False).to(dev)
    ref.load_state_dict(sd_init)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(42)

    all_refs = [(si, ix, w) for si, sh in enumerate(shards) for ix, w in zip(sh.step_ix, sh.step_w)]
    print(f"[BC v2.3] Total training steps: {len(all_refs)} across {len(shards)} shards, epochs={args.epochs}, lr={args.lr}, kl={args.kl_anchor}", flush=True)

    for ep in range(args.epochs):
        t0 = time.time()
        loss_sum = ce_sum = kl_sum = acc_sum = n_steps = 0.0
        for si, sh in enumerate(shards):
            perm = rng.permutation(len(sh.step_ix))
            for st in range(0, len(perm), args.mb):
                sub = perm[st:st + args.mb]
                if len(sub) < 8:
                    continue
                b, a = sh.batch(sh.step_ix[sub], dev)
                w = torch.as_tensor(sh.step_w[sub], device=dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = net(b)
                    with torch.no_grad():
                        ref_logits, _ = ref(b)
                logits = logits.float().masked_fill(~b["cmask"], -1e9)
                ref_logits = ref_logits.float().masked_fill(~b["cmask"], -1e9)
                logp = F.log_softmax(logits, dim=-1)
                ref_logp = F.log_softmax(ref_logits, dim=-1)
                ce = -(logp.gather(1, a[:, None]).squeeze(1) * w).mean()
                kl = (torch.exp(logp) * (logp - ref_logp)).masked_fill(~b["cmask"], 0.0).sum(-1).mean()
                loss = ce + args.kl_anchor * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

                bs = len(sub)
                loss_sum += float(loss.item()) * bs
                ce_sum += float(ce.item()) * bs
                kl_sum += float(kl.item()) * bs
                acc_sum += float((logits.argmax(-1) == a).float().sum().item())
                n_steps += bs
        print(f"  epoch {ep+1}/{args.epochs}: loss={loss_sum/n_steps:.4f} ce={ce_sum/n_steps:.4f} kl={kl_sum/n_steps:.4f} acc={acc_sum/n_steps:.3f} ({time.time()-t0:.1f}s)", flush=True)

    out_pt = out_dir / "net_bc_v23.pt"
    out_bin = out_dir / "net_bc_v23"
    torch.save({"net": {k: v.cpu() for k, v in net.state_dict().items()}}, out_pt)
    subprocess.run([sys.executable, str(ROOT / "training/econ/full/attn/export.py"), str(out_pt), str(out_bin)], check=True)
    shutil.rmtree(demos_dir, ignore_errors=True)
    print(f"[BC v2.3] Saved {out_pt} and exported {out_bin}", flush=True)


if __name__ == "__main__":
    main()
