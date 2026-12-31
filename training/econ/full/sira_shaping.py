"""Decayable emergence reward shaping for Siracusa multi-multiplier fast-kill training (opt-in via ECON_SIRA_ALPHA > 0).

Reads only fields already written by sh_env into games.json (`real.lend` / `real.l14`, `real.dead`, `real.round`).
When ECON_SIRA_ALPHA is unset or 0, this module is never called and training uses pure real_reward.reward().

Design goals (V3_1_1 official numbers):
  1. Siracusa core formation (6 Siracusa stealth/fear/true-dmg + high stacks).
  2. Multi-multiplier damage scaling: adaptive across Kjerag (谢拉格, 1.35 + 0.01*L vs chill/freeze) AND
     Victoria (维多利亚, 1.25 + 0.008*L with equipment), plus bonus for transfer-equipped carry
     (变形同构体 + 谢拉格不融冰 / 维式重锤 / 叙拉古正装 / 迅捷作战粮 on Bellone / Lappland-Alt / Degenbrecher / Penance / Vigil).
  3. High-threshold breakpoint bonds:
     - Swift (迅捷): 40L (+15 SP all), 229L (100% trigger breakpoint: 0.20 + 0.0035*229 >= 1.0)
     - Indomitable (不屈): 205L (100% trigger breakpoint: 0.18 + 0.004*205 >= 1.0)
     - Investor (投资人): active (2x on-gain), 100L (3x on-gain)
  4. Inactive-bond stacking (不点亮盟约叠层): e.g. 忍冬 / 锏 / 哈洛德 + 铃兰 stacking Swift / Kjerag / Victoria / Indomitable
     even when active_tier == 0 (or with Suzuran/Investor synergy).
  5. Progress-gated by survival to R14+ so early-death games cannot farm shaping points.
"""
import os

# Core carries eligible for multi-multiplier transfer bonus (prefix matches both _a normal and _b elite)
CARRY_PREFIXES = (
    'chess_char_5_13_',  # 贝洛内 (Siracusa + Raid, +1% ATK per 2 stacks)
    'chess_char_6_06_',  # 荒芜拉普兰德 (Siracusa + Arcane)
    'chess_char_6_14_',  # 锏 (Kazimierz + Kjerag + Lethania, +8 on-gain no-active)
    'chess_char_4_16_',  # 斥罪 (Siracusa + Indomitable, +1% ATK per 3 stacks)
    'chess_char_3_14_',  # 伺夜 (Siracusa + Precision, weakness dmg)
)

MORPH_ITEM = 'chess_item_6_03_e_a'  # 变形同构体

# Items paired with 变形同构体 -> granted bond
TRANSFER_ITEM_BOND = {
    'chess_item_4_10_e_a': 'kjeragShip',    # 谢拉格不融冰
    'chess_item_4_10_e_b': 'kjeragShip',
    'chess_item_1_01_e_a': 'victoriaShip',  # 维式重锤
    'chess_item_1_01_e_b': 'victoriaShip',
    'chess_item_2_03_e_a': 'victoriaShip',  # 战栗维式重锤
    'chess_item_2_03_e_b': 'victoriaShip',
    'chess_item_3_08_e_a': 'victoriaShip',  # 坚固维式重锤
    'chess_item_3_08_e_b': 'victoriaShip',
    'chess_item_3_09_e_a': 'victoriaShip',  # 加速维式重锤
    'chess_item_3_09_e_b': 'victoriaShip',
    'chess_item_4_05_e_a': 'victoriaShip',  # 灼燃维式重锤
    'chess_item_4_05_e_b': 'victoriaShip',
    'chess_item_5_07_e_a': 'victoriaShip',  # 电流维式重锤
    'chess_item_5_07_e_b': 'victoriaShip',
    'chess_item_6_11_e_a': 'victoriaShip',  # 终极维式重锤
    'chess_item_3_01_e_a': 'siracusaShip',  # 叙拉古正装
    'chess_item_3_01_e_b': 'siracusaShip',
    'chess_item_3_04_e_a': 'swiftShip',     # 迅捷作战粮
    'chess_item_3_04_e_b': 'swiftShip',
    'chess_item_2_01_e_a': 'indomShip',     # 不屈弹射器
    'chess_item_2_01_e_b': 'indomShip',
}

# Key no-active stackers & multipliers on board
STACKER_PREFIXES = (
    'chess_char_3_13_',  # 忍冬 (+6 Siracusa & Swift, no active needed)
    'chess_char_6_14_',  # 锏 (+8 own bonds, no active needed)
    'chess_char_2_10_',  # 哈洛德 (+4 Victoria & Kjerag, no active needed)
    'chess_char_5_12_',  # 铃兰 (triggers front tile on-gain every prep)
)


def _bond_info(bonds, bid):
    v = bonds.get(bid)
    if not v or len(v) < 3:
        return 0, 0, 0.0
    return int(v[0]), int(v[1]), float(v[2])


def _crutch_mult(bonds, s_tier, s_lay):
    """When ECON_SIRA_PURITY=1, zero out reward for Precision/Arcane/Skillful crutch relapses under SH_STRICT_BANS=0."""
    if float(os.environ.get('ECON_SIRA_PURITY') or 0.0) <= 0.0:
        return 1.0
    _, p_tier, p_lay = _bond_info(bonds, 'preciShip')
    _, a_tier, a_lay = _bond_info(bonds, 'arcaneShip')
    _, sk_tier, sk_lay = _bond_info(bonds, 'skillfulShip')
    if p_tier >= 2 or a_tier >= 2 or sk_tier >= 2:
        return 0.50 if s_tier >= 2 else 0.0
    if (p_tier >= 1 or sk_tier >= 1) and (p_lay + sk_lay > max(60.0, s_lay * 1.4)):
        return 0.65 if s_tier >= 2 else 0.15
    return 1.0


def purity_gate(g):
    """Strict multiplicative gate on ALL Boss/HC reward (closes the (1-SIRA_GATE) loophole for Precision-3)."""
    if float(os.environ.get('ECON_SIRA_PURITY') or 0.0) <= 0.0:
        return 1.0
    real = g.get('real') or {}
    snap = real.get('lend') or real.get('l14')
    if not snap:
        return 1.0
    bonds = snap.get('bonds') or {}
    _, s_tier, s_lay = _bond_info(bonds, 'siracusaShip')
    return _crutch_mult(bonds, s_tier, s_lay)


def breakdown(g):
    """Return dict of shaping components (before multiplying by ECON_SIRA_ALPHA). Max raw total <= 14.0."""
    real = g.get('real') or {}
    snap = real.get('lend') or real.get('l14')
    if not snap:
        return {'sira': 0.0, 'mult': 0.0, 'carry': 0.0, 'thresh': 0.0, 'bench': 0.0, 'noact': 0.0, 'total': 0.0}
    dead = bool(real.get('dead'))
    rnd = int(real.get('round') or 0)
    if dead and rnd < 9:
        return {'sira': 0.0, 'mult': 0.0, 'carry': 0.0, 'thresh': 0.0, 'bench': 0.0, 'noact': 0.0, 'total': 0.0}
    # Win-multiplied shaping scale: rewards WINNING Siracusa+Multi-Mult builds far more than losing/paper boards
    if dead:
        surv_scale = 0.15
    elif real.get('hcl'):
        surv_scale = 2.0
    elif real.get('win'):
        surv_scale = 1.6
    else:
        surv_scale = 0.70

    bonds = snap.get('bonds') or {}
    board = snap.get('board') or []

    # 1. Siracusa core formation & scaling — smooth per-operator staircase 1..6 + strong 6-Siracusa spike (max 6.2)
    s_cnt, s_tier, s_lay = _bond_info(bonds, 'siracusaShip')
    r_sira = 0.35 * min(6, s_cnt)
    if s_tier >= 2 or s_cnt >= 6:
        r_sira += 2.3
    elif s_tier >= 1 or s_cnt >= 3:
        r_sira += 0.70
    r_sira += 1.8 * min(1.0, s_lay / 500.0)

    # Strict Siracusa commitment gate: non-Siracusa relapses (e.g. 灵巧/助力) get almost zero shaping
    sira_gate = min(1.0, 0.05 + 0.22 * min(5, s_cnt) + 0.30 * min(1.0, s_lay / 120.0))

    # 2. Adaptive multi-multiplier damage bond: Kjerag (谢拉格) and/or Victoria (维多利亚) + Harmony (魔王) synergy
    #    Smooth 0->1->2->3 per-unit ramp so PPO immediately rewards picking up the first Kjerag/Victoria units,
    #    then spikes strongly on 3-unit activation & high layers!
    k_cnt, k_tier, k_lay = _bond_info(bonds, 'kjeragShip')
    v_cnt, v_tier, v_lay = _bond_info(bonds, 'victoriaShip')
    m_cnt, m_tier, _ = _bond_info(bonds, 'maniShip')
    best_m = max(k_lay, v_lay)
    second_m = min(k_lay, v_lay)
    k_act = (k_tier >= 1 or k_cnt >= 3)
    v_act = (v_tier >= 1 or v_cnt >= 3)
    mult_ramp = 1.20 * min(3, max(k_cnt, v_cnt))
    mult_act_bonus = (3.50 if (k_act or v_act) else 0.0) + (1.50 if (k_act and v_act) else 0.0)
    r_mult = sira_gate * (
        mult_ramp
        + mult_act_bonus
        + 2.40 * min(1.0, best_m / 260.0)
        + 0.70 * min(1.0, second_m / 180.0)
        + (1.20 if (m_tier >= 1 or m_cnt >= 1) and (k_act or v_act or s_tier >= 1) else 0.0)
    )

    # 3. Multi-multiplier transfer carry, multi-Bellone stacking & Lv5/Lv6 tech ramp
    #    Breaks Lv4 reroll local optimum so PPO unlocks 5/6-cost carries (贝洛内/异拉/锏/魔王/缪尔赛思/老鲤/可露希尔/银灰/初雪/维娜)
    best_carry = 0.0
    carry_presence = 0.0
    seen_carries = set()
    bellone_gold = 0
    bellone_norm = 0
    for entry in board:
        if not entry or len(entry) < 2:
            continue
        cid, items = entry[0], entry[1] or []
        if cid == 'chess_char_5_13_b':
            bellone_gold += 1
        elif cid == 'chess_char_5_13_a':
            bellone_norm += 1
        pref = cid[:-2] if cid.endswith(('_a', '_b')) else cid
        if pref in ('chess_char_5_13', 'chess_char_4_16', 'chess_char_6_06', 'chess_char_6_14', 'chess_char_6_12'):
            if pref not in seen_carries:
                seen_carries.add(pref)
                carry_presence += 0.50 if cid.endswith('_b') else 0.25
        if not any(cid.startswith(p) for p in CARRY_PREFIXES):
            continue
        if MORPH_ITEM not in items:
            continue
        for it in items:
            t_bond = TRANSFER_ITEM_BOND.get(it)
            if not t_bond:
                continue
            _, _, t_lay = _bond_info(bonds, t_bond)
            mult_w = 1.0 if t_bond in ('kjeragShip', 'victoriaShip') else 0.75
            score = mult_w * (0.9 + 1.3 * min(1.0, t_lay / 220.0))
            if score > best_carry:
                best_carry = score
    # Extra reward for stacking 2-3 golden Bellones (user dream spec)
    extra_bellone = min(1.6, 0.80 * max(0, bellone_gold - 1) + 0.25 * max(0, bellone_gold + bellone_norm - 1))
    shop_lvl = int(real.get('lvl') or 0)
    # Balanced Lv5/Lv6 tech bonus when alive at R14+ (supports 5/6-cost carries without distorting v23 economy)
    r_tech = 0.0 if dead else (sira_gate * (1.50 if shop_lvl >= 6 else (0.70 if shop_lvl >= 5 else 0.0)))
    r_carry = min(2.2, best_carry) + min(1.6, carry_presence) + extra_bellone + r_tech

    # 4. High-threshold breakpoint bonds: Swift (229L = 100%, activated), Indomitable (205L = 100%)
    _, sw_tier, sw_lay = _bond_info(bonds, 'swiftShip')
    r_sw = (
        1.6 * min(1.0, sw_lay / 229.0)
        + (0.3 if sw_lay >= 40 else 0.0)
        + (1.2 if sw_lay >= 229 else 0.0)
        + (0.80 if (sw_tier >= 1 and sw_lay >= 80) else 0.0)
    )

    _, in_tier, in_lay = _bond_info(bonds, 'indomShip')
    r_in = 0.8 * min(1.0, in_lay / 205.0) + (0.4 if in_lay >= 205 else 0.0)
    r_thresh = sira_gate * (r_sw + r_in)

    # 5. Bench-active economy/trigger engines (投资人 / 奇迹 / 远见 — activate from bench with 0 board slots!)
    iv_cnt, iv_tier, iv_lay = _bond_info(bonds, 'investShip')
    has_gold_suzuran = any(e and e[0] == 'chess_char_5_12_b' for e in board)
    iv_active = (iv_tier >= 1 or iv_cnt >= 3)
    r_iv = (
        0.90 * min(3, iv_cnt)
        + (2.60 if iv_active else 0.0)
        + 0.90 * min(1.0, iv_lay / 100.0)
        + (0.90 if (iv_active and iv_lay >= 100.0) else 0.0)
    )
    # Synergy bonus for combining 6-Siracusa with Investor (2x engine) and/or Kjerag/Victoria (2nd multiplier)
    if (s_tier >= 2 or s_cnt >= 6) and (iv_active or k_act or v_act):
        r_iv += 2.20 if (iv_active and (k_act or v_act)) else 1.00

    mi_cnt, mi_tier, mi_lay = _bond_info(bonds, 'miraShip')
    r_mi = (0.15 if (mi_tier >= 1 or mi_cnt >= 2) else 0.0) + 0.25 * min(1.0, mi_lay / 100.0) + (0.15 if mi_lay >= 100.0 else 0.0)

    vi_cnt, vi_tier, vi_lay = _bond_info(bonds, 'visiShip')
    r_vi = (
        (0.10 if (vi_tier >= 1 or vi_cnt >= 2) else 0.0)
        + 0.15 * min(1.0, vi_lay / 80.0)
        + (0.10 if vi_lay >= 80.0 else 0.0)
        + 0.10 * min(1.0, max(0.0, vi_lay - 80.0) / 70.0)
        + (0.15 if vi_lay >= 150.0 else 0.0)
    )
    r_bench = sira_gate * (r_iv + r_mi + r_vi)

    # 6. Inactive-bond stacking & Pro Morph-transfer stackers (金铃兰 + 谢转忍冬精2 + 叙拉古转锏精2!) (max 3.0)
    inactive_sum = 0.0
    for bid in ('swiftShip', 'kjeragShip', 'victoriaShip', 'indomShip'):
        _, tier, lay = _bond_info(bonds, bid)
        if tier == 0 and lay >= 18.0:
            inactive_sum += min(1.0, lay / 140.0)
    has_suzuran = any(e and e[0].startswith('chess_char_5_12_') for e in board)
    is_suzuran_band = (g.get('band') == 'band_gain')
    has_stacker = False
    morph_stacker_bonus = 0.0
    pro_combo_bonus = 0.35 if has_gold_suzuran else 0.0
    for entry in board:
        if not entry or len(entry) < 2:
            continue
        cid, items = entry[0], entry[1] or []
        is_gold = cid.endswith('_b')
        if cid == 'chess_char_6_06_b':  # 金异拉 shares kill-stacking to all Siracusa!
            pro_combo_bonus += 0.45
        if any(cid.startswith(p) for p in STACKER_PREFIXES[:3]):  # 忍冬 / 锏 / 哈洛德
            has_stacker = True
            if MORPH_ITEM in items:
                for it in items:
                    t_bond = TRANSFER_ITEM_BOND.get(it)
                    if not t_bond:
                        continue
                    _, _, t_lay = _bond_info(bonds, t_bond)
                    if cid.startswith('chess_char_3_13_') and t_bond in ('kjeragShip', 'victoriaShip'):
                        pro_combo_bonus += 0.90 if is_gold else 0.50
                    elif cid.startswith('chess_char_6_14_') and t_bond in ('siracusaShip', 'victoriaShip'):
                        pro_combo_bonus += 1.00 if is_gold else 0.55
                    synergy = 1.0 if (has_suzuran or is_suzuran_band) else 0.65
                    sc = synergy * (0.45 + 0.55 * min(1.0, t_lay / 150.0))
                    if sc > morph_stacker_bonus:
                        morph_stacker_bonus = sc
    r_noact = min(1.0, 0.55 * inactive_sum) + min(1.0, morph_stacker_bonus) + min(1.5, pro_combo_bonus) + (0.25 if (has_suzuran and has_stacker) else 0.0)
    r_noact = sira_gate * min(3.0, r_noact)

    cm = _crutch_mult(bonds, s_tier, s_lay)
    scale = surv_scale * cm
    total = scale * (r_sira + r_mult + r_carry + r_thresh + r_bench + r_noact)
    return {
        'sira': round(scale * r_sira, 3),
        'mult': round(scale * r_mult, 3),
        'carry': round(scale * r_carry, 3),
        'thresh': round(scale * r_thresh, 3),
        'bench': round(scale * r_bench, 3),
        'noact': round(scale * r_noact, 3),
        'total': round(total, 3),
    }


def sira_commit(g):
    """Return Siracusa commitment factor in [0.0, 1.0] for decayable multiplicative Boss-reward gating."""
    real = g.get('real') or {}
    snap = real.get('lend') or real.get('l14')
    if not snap:
        return 0.0
    bonds = snap.get('bonds') or {}
    s_cnt, s_tier, s_lay = _bond_info(bonds, 'siracusaShip')
    cm = _crutch_mult(bonds, s_tier, s_lay)
    if s_tier >= 2 or s_cnt >= 6:
        return 1.0 * cm
    if s_tier >= 1 or s_cnt >= 3:
        if float(os.environ.get('ECON_SIRA_PURITY') or 0.0) > 0.0:
            base = 0.35 + 0.50 * min(1.0, s_lay / 200.0)
        else:
            base = 0.72 + 0.18 * min(1.0, s_lay / 150.0)
        return base * cm
    if s_cnt >= 1:
        return 0.10 * min(2, s_cnt) * cm
    return 0.0


def bonus(g):
    alpha = float(os.environ.get('ECON_SIRA_ALPHA') or 0.0)
    if alpha <= 0.0:
        return 0.0
    return alpha * breakdown(g)['total']
