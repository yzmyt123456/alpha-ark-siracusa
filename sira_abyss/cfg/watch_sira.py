#!/usr/bin/env python3
"""Diagnostic monitor for Siracusa multi-multiplier fast-kill training runs.

Usage:
  python watch_sira.py <run_dir> [--eval | --roll]
"""
import json, os, sys
sys.path.insert(0, '/mnt/c/weishu/alpha-ark/training/econ/full')
import sira_shaping

def summarize_games(path):
    if not os.path.exists(path):
        print(f"no games file at {path}")
        return
    data = json.load(open(path, encoding='utf-8'))
    games = [g for g in data.get('games', []) if not g.get('err')]
    if not games:
        print("0 valid games")
        return

    n = len(games)
    by_band = {}
    sira_l, kjerag_l, vic_l, swift_l, indom_l, inv_l, mira_l, visi_l = [], [], [], [], [], [], [], []
    sira3 = sira6 = vic_act = swift229 = indom205 = inv100 = mira100 = visi80 = carry_hit = noact_hit = 0
    inv_act = mira_act = visi_act = 0
    op_hits = {'贝洛内': 0, '忍冬': 0, '斥罪': 0, '异拉': 0, '锏': 0, '魔王': 0}
    op_map = {'chess_char_5_13': '贝洛内', 'chess_char_3_13': '忍冬', 'chess_char_4_16': '斥罪', 'chess_char_6_06': '异拉', 'chess_char_6_14': '锏', 'chess_char_6_12': '魔王'}
    fa_win = hc_clear = dead = 0
    hc_dmg, hc_sec = [], []
    sh_tot = []

    for g in games:
        r = g.get('real') or {}
        b = g.get('band') or '?'
        by_band.setdefault(b, {'n': 0, 'fa': 0, 'hc': 0, 'hcDmg': [], 'hcSec': []})
        by_band[b]['n'] += 1
        if r.get('dead'): dead += 1
        if r.get('win'): fa_win += 1; by_band[b]['fa'] += 1
        if r.get('hcl'): hc_clear += 1; by_band[b]['hc'] += 1
        hc_dmg.append(float(r.get('hc') or 0.0))
        by_band[b]['hcDmg'].append(float(r.get('hc') or 0.0))
        if r.get('hcl') and r.get('hcSec') is not None:
            hc_sec.append(float(r['hcSec']))
            by_band[b]['hcSec'].append(float(r['hcSec']))

        bd = sira_shaping.breakdown(g)
        sh_tot.append(bd['total'])
        if bd['carry'] > 0: carry_hit += 1
        if bd['noact'] >= 0.35: noact_hit += 1

        snap = r.get('lend') or r.get('l14')
        if snap:
            bonds = snap.get('bonds') or {}
            getl = lambda k: float((bonds.get(k) or [0, 0, 0])[2])
            s_c, s_t, sl = (bonds.get('siracusaShip') or [0, 0, 0])
            if s_t >= 1 or s_c >= 3: sira3 += 1
            if s_t >= 2 or s_c >= 6: sira6 += 1
            v_c, v_t, vl = (bonds.get('victoriaShip') or [0, 0, 0])
            if v_t >= 1 or v_c >= 3: vic_act += 1
            sira_l.append(float(sl))
            kjerag_l.append(getl('kjeragShip'))
            vic_l.append(float(vl))
            seen_ops = set()
            for e in (snap.get('board') or []):
                if e and e[0][:-2] in op_map: seen_ops.add(op_map[e[0][:-2]])
            for nm in seen_ops: op_hits[nm] += 1
            swl = getl('swiftShip'); swift_l.append(swl)
            if swl >= 229: swift229 += 1
            inl = getl('indomShip'); indom_l.append(inl)
            if inl >= 205: indom205 += 1
            ivc, ivt, ivl = (bonds.get('investShip') or [0, 0, 0]); inv_l.append(float(ivl))
            if ivt >= 1 or ivc >= 3: inv_act += 1
            if ivl >= 100: inv100 += 1
            mic, mit, mil = (bonds.get('miraShip') or [0, 0, 0]); mira_l.append(float(mil))
            if mit >= 1 or mic >= 2: mira_act += 1
            if mil >= 100: mira100 += 1
            vic_, vit, vil = (bonds.get('visiShip') or [0, 0, 0]); visi_l.append(float(vil))
            if vit >= 1 or vic_ >= 2: visi_act += 1
            if vil >= 80: visi80 += 1

    avg = lambda xs: (sum(xs) / len(xs)) if xs else 0.0
    mx = lambda xs: max(xs) if xs else 0.0
    print(f"=== {path} ({n} games) ===")
    print(f"  dead={dead/n:.1%}  FA_win={fa_win/n:.1%}  HC_clear={hc_clear/n:.1%}  HC_dmg={avg(hc_dmg):.1%}  HC_killSec={avg(hc_sec):.1f}s (n={len(hc_sec)})  shaping={avg(sh_tot):.2f}")
    print(f"  3叙拉古={sira3/n:.1%}  6叙拉古={sira6/n:.1%}  3维多利亚={vic_act/n:.1%}  转职大C={carry_hit/n:.1%}  不点亮叠层={noact_hit/n:.1%}  迅捷>=229={swift229/n:.1%}  不屈>=205={indom205/n:.1%}")
    print("  关键干员局占比: " + "  ".join(f"{k}={v/n:.1%}" for k, v in op_hits.items()))
    print(f"  场下激活率: 投资人={inv_act/n:.1%}(>=100:{inv100/n:.1%})  奇迹={mira_act/n:.1%}(>=100:{mira100/n:.1%})  远见={visi_act/n:.1%}(>=80:{visi80/n:.1%})")
    print(f"  层数均值(最大): 叙拉古={avg(sira_l):.0f}({mx(sira_l):.0f}) 谢拉格={avg(kjerag_l):.0f}({mx(kjerag_l):.0f}) 维多利亚={avg(vic_l):.0f}({mx(vic_l):.0f}) 迅捷={avg(swift_l):.0f}({mx(swift_l):.0f}) 不屈={avg(indom_l):.0f}({mx(indom_l):.0f}) 投资={avg(inv_l):.0f}({mx(inv_l):.0f}) 奇迹={avg(mira_l):.0f}({mx(mira_l):.0f}) 远见={avg(visi_l):.0f}({mx(visi_l):.0f})")
    for b, st in sorted(by_band.items()):
        bn = st['n']
        ks = f"{avg(st['hcSec']):.1f}s" if st['hcSec'] else "-"
        print(f"  [{b}] n={bn} FA={st['fa']/bn:.1%} HC={st['hc']/bn:.1%} HC_dmg={avg(st['hcDmg']):.1%} killSec={ks}")

if __name__ == '__main__':
    run_dir = sys.argv[1].rstrip('/')
    log_p = os.path.join(run_dir, 'log.txt')
    if os.path.exists(log_p):
        lines = [l.strip() for l in open(log_p, encoding='utf-8') if l.strip()]
        print(f"=== {log_p} (last {min(8, len(lines))} of {len(lines)} iters) ===")
        for l in lines[-8:]:
            print(" ", l)
    shm_dir = os.path.join('/dev/shm', 'ppo_' + os.path.basename(run_dir))
    seen = set()
    for base in (run_dir, shm_dir):
        for sub in ['eval/games.json', 'roll/games.json', 'roll0/games.json', 'roll1/games.json']:
            p = os.path.join(base, sub)
            if p not in seen and os.path.exists(p):
                seen.add(p)
                summarize_games(p)
