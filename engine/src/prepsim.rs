//! The prep's layers that depend on who stands where, asked of the match itself. The formulas (teach / theory::prep_positional, laychoice::pos_by_bond) know one
//! trait to hand over: a flat "bond +n layers". 铃兰 (at the next prep's start the "gained" traits of the one in front happen again, elite: of the two in front) and
//! 塞雷娅 (she has the "prep end" trait of the one in front) reach many more: 哈洛德 / 忍冬 / 锏, 截云, 夏栎 / 星源, 维娜, 隐德来希 …, and elite 铃兰 counts as nothing at
//! all there. Here the traits themselves run on a copy, so every one of them counts what it brings now.
//!
//! ECON_PREP_SIM=1 switches it on (unset: the formulas, matches as before). Two forms:
//!   by_bond   the board as it stands: every trait that looks at places runs, the layers it brings per bond, at this prep's end and at the next prep's start
//!   table     for the search over layouts (crate::theory, crate::exact): what each such operator brings alone and with each other operator in front of it, two in front, or behind it
//!             (state "prep": [[holder uid, slot (0 alone, 1, 2, -1), partner uid, {bond: layers}]…]; slots 1, 2, -1: beyond "alone")
//! At the Hidden Core nothing comes after the battle: the next prep's start brings nothing.
//! Not in the table: 罗比菈塔's own row (by_bond counts it), 塞雷娅 in front of 塞雷娅; 罗比菈塔 in front of 塞雷娅 counts a row of two.
//!
//! ECON_FACE_GEAR=1: 铃兰 in front of whom no layers are to be had is worth something all the same where her partner gives equipment or free refreshes, 塞雷娅 where it gives funds: `gear`
//! names such a pair as one more relation for the placement model to keep (crate::laychoice::place), never at the cost of layers.
use crate::data::{Data, Garrison};
use crate::game::{Dir, Game, Key, Kind, Piece};
use crate::econ::cands::BONDS;
use crate::laychoice::{layers_now, NB};
use serde_json::{json, Value};

fn flag(k: &str) -> bool { std::env::var(k).map(|v| v == "1").unwrap_or(false) }
pub fn on() -> bool { static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *C.get_or_init(|| flag("ECON_PREP_SIM")) }
pub fn gear_on() -> bool { static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *C.get_or_init(|| flag("ECON_FACE_GEAR")) }
pub fn auto_face_on() -> bool { static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *C.get_or_init(|| flag("ECON_AUTO_FACE")) }

fn text<'a>(g: &'a Garrison, k: &str) -> &'a str { g.raw.get("bbStr").and_then(|s| s.get(k)).and_then(|x| x.as_str()).unwrap_or("") }
fn event(g: &Garrison) -> &str { g.raw.get("eventType").and_then(|v| v.as_str()).unwrap_or("") }
fn traits<'d>(d: &'d Data, p: &Piece) -> Vec<&'d Garrison> { d.ch(p.id).garrisons.iter().filter_map(|g| d.garrison(g)).collect() }
/// the slots a trait looks at: 1 / 2 tiles ahead, -1 behind; [] none (another trait), Some row: the operators of its row
fn slots(g: &Garrison) -> (&'static [i8], bool) {
    match g.effect_key.as_str() {
        "SERVER_ADD_BOND_POSITION" | "SERVER_ADD_BOND_POSITION_COUNT_SELL_PRICE" => (if text(g, "dir") == "behind" { &[-1] } else { &[1] }, false),
        "SERVER_FRONT_SAME_EFFECT_PREP_FIN" => (&[1], false),
        "SERVER_TRIGGER_ANOTHER" if text(g, "scope") == "front" => (&[1], false),
        "SERVER_TRIGGER_FRONT_COUNT" => (if crate::jsv::to_number(g.bb.get("count")) >= 2.0 { &[1, 2] } else { &[1] }, false),
        "SERVER_ADD_BOND_METHOD" if text(g, "add_method") == "same_row" => (&[], true),
        _ => (&[], false),
    }
}
/// the places the prep traits of `id` look at, as `slots` has them, the nearest first
pub fn reach(d: &Data, id: crate::data::CId) -> Vec<i32> {
    let mut o: Vec<i32> = d.ch(id).garrisons.iter().filter_map(|g| d.garrison(g)).filter(|h| EVENTS.contains(&event(h))).flat_map(|h| slots(h).0.iter().map(|&x| x as i32)).collect();
    o.sort_by_key(|x| (x.abs(), *x)); o.dedup(); o
}
const EVENTS: [&str; 2] = ["SERVER_PREP_FIN", "SERVER_PREP_START"];
/// the hidden round's battle is the last: no prep after it
fn last_round(g: &Game) -> bool { Some(g.round) == g.d.hidden_round() }
/// the layers per bond that the traits of `u` for `ev` bring on this board (the board stays changed by them)
fn run(g: &mut Game, u: u32, ev: &str) -> [f64; NB] {
    let a = layers_now(g);
    g.trigger_garrisons(u, ev, None);
    let mut b = layers_now(g);
    for i in 0..NB { b[i] -= a[i]; }
    b
}
/// what the traits that look at places bring on the board as it stands: (at this prep's end, at the next prep's start)
pub fn by_bond(g: &Game) -> ([f64; NB], [f64; NB]) {
    let (mut fin, mut start) = ([0.0; NB], [0.0; NB]);
    let hs: Vec<(u32, usize)> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).flat_map(|x| {
        let t = traits(g.d, &x.1);
        (0..2).filter(move |&e| t.iter().any(|h| event(h) == EVENTS[e] && { let s = slots(h); !s.0.is_empty() || s.1 })).map(|e| (x.1.uid, e)).collect::<Vec<_>>()
    }).filter(|x| x.1 == 0 || !last_round(g)).collect();
    if hs.is_empty() { return (fin, start); }
    let mut gc = g.clone();
    for e in 0..2 { for h in hs.iter().filter(|h| h.1 == e) {
        let v = run(&mut gc, h.0, EVENTS[e]);
        let o = if e == 0 { &mut fin } else { &mut start };
        for i in 0..NB { o[i] += v[i]; }
    } }
    (fin, start)
}
/// by_bond in all for a layout of the board's operators
pub fn of_plan(g: &Game, plan: &[(u32, Key, Dir)]) -> f64 {
    let mut gc = g.clone();
    for x in gc.board.v.iter_mut() { if let Some(p) = plan.iter().find(|p| p.0 == x.1.uid) { x.0 = p.1; x.1.dir = Some(p.2); } }
    let (a, b) = by_bond(&gc);
    a.iter().chain(&b).sum()
}

fn map(v: &[f64; NB]) -> Value { Value::Object((0..NB).filter(|&i| v[i].abs() > 1e-9).map(|i| (BONDS[i].to_string(), json!(v[i]))).collect()) }
/// everything the table depends on besides the places
fn key(g: &Game) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (g.seed, g.round, &g.band_id, g.shop.level, g.shop.free_refreshes, g.lp.to_bits(), g.funds.to_bits(), g.rc.spent.to_bits(), g.rc.refreshes, g.rc.gained_chess).hash(&mut h);
    let mut b: Vec<(u32, u16)> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| (x.1.uid, x.1.id)).collect(); b.sort(); b.hash(&mut h);
    for p in g.hand.iter().flatten() { (p.uid, p.id).hash(&mut h); }
    for v in layers_now(g) { v.to_bits().hash(&mut h); }
    for s in g.bonds.iter().flatten() { (s.active, s.count.to_bits()).hash(&mut h); }
    h.finish()
}
thread_local! { static SEEN: std::cell::RefCell<Vec<(u64, Value)>> = const { std::cell::RefCell::new(vec![]) }; }
/// the table (module comment); an empty one when nobody on the board has such a trait
pub fn table(g: &Game) -> Value {
    let hs: Vec<(u32, Vec<i8>)> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).filter_map(|x| {
        let mut s: Vec<i8> = traits(g.d, &x.1).iter().filter(|h| EVENTS.contains(&event(h))).flat_map(|h| slots(h).0.to_vec()).collect(); s.sort(); s.dedup();
        if s.is_empty() { None } else { Some((x.1.uid, s)) }
    }).collect();
    if hs.is_empty() { return json!([]); }
    let k = key(g);
    if let Some(v) = SEEN.with(|s| s.borrow().iter().find(|x| x.0 == k).map(|x| x.1.clone())) { return v; }
    // everybody far from everybody, in the board's order (a tie for the most layers goes by it)
    let mut apart = g.clone();
    let mut ks: Vec<Key> = g.board.v.iter().map(|x| x.0).collect(); ks.sort();
    for x in apart.board.v.iter_mut() { x.0 = (1000 + 10 * ks.iter().position(|k| *k == x.0).unwrap() as i32, 1000); x.1.dir = Some(Dir::Right); }
    let evs: &[&str] = if last_round(g) { &EVENTS[..1] } else { &EVENTS };
    // the layers of holder h with operator t in `slot`
    let with = |h: u32, slot: i8, t: u32| -> [f64; NB] {
        let mut gc = apart.clone();
        let at = gc.board.v.iter().find(|x| x.1.uid == h).unwrap().0;
        if slot != 0 { for x in gc.board.v.iter_mut() { if x.1.uid == t { x.0 = (at.0, at.1 + slot as i32); x.1.dir = Some(Dir::Up); } } }
        let mut o = [0.0; NB];
        for ev in evs { let v = run(&mut gc, h, ev); for i in 0..NB { o[i] += v[i]; } }
        o
    };
    let ops: Vec<u32> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| x.1.uid).collect();
    let mut out: Vec<Value> = vec![];
    for (h, ss) in &hs {
        let own = with(*h, 0, *h);
        if own.iter().any(|v| *v != 0.0) { out.push(json!([h, 0, h, map(&own)])); }
        for s in ss { for t in &ops {
            if t == h { continue; }
            let mut v = with(*h, *s, *t);
            for i in 0..NB { v[i] -= own[i]; }
            if v.iter().any(|x| x.abs() > 1e-9) { out.push(json!([h, s, t, map(&v)])); }
        } }
    }
    let v = Value::Array(out);
    SEEN.with(|s| { let mut s = s.borrow_mut(); if s.len() >= 32 { s.remove(0); } s.push((k, v.clone())); });
    v
}

/// what a trait is worth besides layers, for the choice among partners: pieces of equipment by their tier, a refresh, funds (a rough order, no measured value)
fn gear_of(h: &Garrison) -> f64 {
    let n = |k: &str| { let x = crate::jsv::to_number(h.bb.get(k)); if x.is_finite() { x } else { 0.0 } };
    match h.effect_key.as_str() {
        "SERVER_GAIN_EQUIP" => n("count") * text(h, "chess").trim_start_matches("chess_item_").chars().next().and_then(|c| c.to_digit(10)).unwrap_or(1) as f64,
        "SERVER_POOL_EQUIP" => n("count") * if h.id.ends_with("_b") { 3.0 } else { 2.0 },
        "SERVER_GAIN_FREE_REFRESH_UPGRADE_COUNT" | "SERVER_GAIN_FREE_REFRESH_COUNT" => 2.0,
        "SERVER_GAIN_SPECIAL_REFRESH_BOND_CHAR" => 1.0,
        "SERVER_ONCE_GOLD" => n("count"),
        _ => 0.0,
    }
}
/// a relation as crate::theory::Link: (holder, partner, the partner's offsets in the holder's frame)
pub type Pair = (u32, u32, Vec<(i32, i32)>);
/// ECON_FACE_GEAR: (the useful relations without layers that stand on the board now, those that could be added to it). A holder counts as busy where a layer relation of `links` or a
/// useful one stands; the last round has none
pub fn gear(g: &Game, links: &[Pair]) -> (Vec<Pair>, Vec<Pair>) {
    let (mut now, mut more) = (vec![], vec![]);
    if !gear_on() || last_round(g) { return (now, more); }
    let ops: Vec<&(Key, Piece)> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).collect();
    for x in &ops {
        // (the trait's reach, whose traits it repeats)
        let (n, ev) = match traits(g.d, &x.1).iter().find_map(|h| match h.effect_key.as_str() {
            "SERVER_TRIGGER_ANOTHER" | "SERVER_TRIGGER_FRONT_COUNT" if !slots(h).0.is_empty() => Some((slots(h).0.len() as i32, "SERVER_GAIN")),
            "SERVER_FRONT_SAME_EFFECT_PREP_FIN" => Some((1, "SERVER_PREP_FIN")),
            _ => None }) { Some(z) => z, None => continue };
        let off: Vec<(i32, i32)> = (1..=n).map(|i| (i, 0)).collect();
        let worth = |p: &Piece| traits(g.d, p).iter().filter(|h| event(h) == ev).map(|h| gear_of(h)).sum::<f64>();
        let v = x.1.dir.unwrap_or(Dir::Right).vec();
        let (mut free, mut taken) = (n as usize, vec![x.1.uid]);
        for l in links.iter().filter(|l| l.0 == x.1.uid) { if !taken.contains(&l.1) { free = free.saturating_sub(1); taken.push(l.1); } }
        for i in 1..=n { if let Some(o) = ops.iter().find(|o| o.0 == (x.0 .0 + v.0 * i, x.0 .1 + v.1 * i)) {
            if free > 0 && !taken.contains(&o.1.uid) && worth(&o.1) > 0.0 { now.push((x.1.uid, o.1.uid, off.clone())); free -= 1; taken.push(o.1.uid); }
        } }
        let mut c: Vec<(f64, u32)> = ops.iter().filter(|o| !taken.contains(&o.1.uid)).map(|o| (worth(&o.1), o.1.uid)).filter(|c| c.0 > 0.0).collect();
        c.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        for (_, u) in c.into_iter().take(free) { more.push((x.1.uid, u, off.clone())); }
    }
    (now, more)
}

/// Breakpoint-aware value of gained layers for ECON_AUTO_FACE=1 (respects V3_1_1 hard caps + opportunistic 100L Investor:
/// when push_inv100 is false, 铃兰 prefers 2x 奥斯塔/缪尔赛思/忍冬/锏 and 塞雷娅 prefers 魔王/安洁莉娜 over low-progress 锡人/可露希尔).
fn weighted_layer_gain(cur: &[f64; NB], delta: &[f64; NB], push_inv100: bool) -> f64 {
    let mut sum = 0.0;
    for i in 0..NB {
        let d = delta[i];
        if d <= 1e-9 { continue; }
        let c = cur[i];
        let v = match BONDS[i] {
            "investShip" => if c < 100.0 {
                (if push_inv100 { 2.4 } else { 0.7 }) * d.min(100.0 - c)
            } else {
                0.0
            },
            "swiftShip" => if c < 229.0 { 1.0 * d.min(229.0 - c) } else { 0.0 },
            "indomShip" => if c < 205.0 { 1.0 * d.min(205.0 - c) } else { 0.0 },
            "miraShip" => if c < 100.0 { 0.8 * d.min(100.0 - c) } else { 0.0 },
            "visiShip" => if c < 150.0 { 0.8 * d.min(150.0 - c) } else { 0.0 },
            "skillfulShip" => if c < 400.0 { 0.8 * d.min(400.0 - c) } else { 0.0 },
            "siracusaShip" | "kjeragShip" | "victoriaShip" => 1.2 * d,
            _ => d,
        };
        sum += v;
    }
    sum
}

/// Gear / free-refresh / gold value for targets repeated by 铃兰/金铃兰 (SERVER_GAIN) or 塞雷娅 (SERVER_PREP_FIN).
fn auto_face_gear_val(g: &Game, p: &Piece, rep_ev: &str, inv_mult: f64) -> f64 {
    let mut sum = 0.0;
    for h in traits(g.d, p) {
        if event(h) != rep_ev { continue; }
        let n = |k: &str, def: f64| -> f64 {
            let x = crate::jsv::to_number(h.bb.get(k));
            if x.is_finite() && x > 0.0 { x } else { def }
        };
        let v = match h.effect_key.as_str() {
            "SERVER_GAIN_EQUIP" => {
                let it = text(h, "chess");
                let cnt = n("count", 1.0);
                if it.starts_with("chess_item_6_03_e_") { cnt * 22.0 }       // 缪尔赛思: 变形同构体!
                else if it.starts_with("chess_item_4_10_e_") { cnt * 12.0 }  // 耶拉: 谢拉格不融冰!
                else {
                    let tier = it.trim_start_matches("chess_item_").chars().next().and_then(|c| c.to_digit(10)).unwrap_or(2) as f64;
                    cnt * tier * 2.5
                }
            }
            "SERVER_GAIN_FREE_REFRESH_UPGRADE_COUNT" => {
                // 奥斯塔: dynamic free-refresh decay (super high when free_refreshes==0, decays as free_refreshes piles up!)
                let fr = g.shop.free_refreshes;
                if fr == 0 { 24.0 } else if fr <= 2 { 18.0 } else if fr <= 5 { 12.0 } else if fr <= 9 { 6.0 } else { 2.0 }
            }
            "SERVER_GAIN_FREE_REFRESH_COUNT" | "SERVER_GAIN_SPECIAL_REFRESH_BOND_CHAR" => 8.0,
            "SERVER_POOL_EQUIP" => n("count", 1.0) * 6.0,
            "SERVER_ONCE_GOLD" => n("count", 1.0) * 4.0,
            _ => 0.0,
        };
        sum += v;
    }
    if rep_ev == "SERVER_GAIN" { sum * inv_mult } else { sum }
}

fn invest_mult_now(g: &Game) -> f64 {
    let Some(b) = g.d.bid("investShip") else { return 1.0; };
    let Some(st) = g.bonds.get(b as usize).and_then(|x| *x) else { return 1.0; };
    if !st.active { return 1.0; }
    if st.layers >= 100.0 { 3.0 } else { 2.0 }
}

fn apply_alignment_clone<'d>(g: &Game<'d>, desired: &[(u32, Key, Dir)], locked: &[u32], all_tiles: &[Key]) -> Option<Game<'d>> {
    let orig_chess_n = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).count();
    let orig_total_n = g.board.v.len();
    let desired_uids: Vec<u32> = desired.iter().map(|x| x.0).collect();
    let desired_keys: Vec<Key> = desired.iter().map(|x| x.1).collect();

    // Collect bystanders sitting on any desired tile
    let mut bystanders: Vec<(u32, Key, Dir, Piece)> = vec![];
    for &dk in &desired_keys {
        if let Some(p) = g.board.get(dk) {
            if !desired_uids.contains(&p.uid) {
                if p.kind != Kind::Chess || locked.contains(&p.uid) { return None; }
                bystanders.push((p.uid, dk, p.dir.unwrap_or(Dir::Right), p.clone()));
            }
        }
    }

    let mut gc = g.clone();

    // Tiles currently free or about to be vacated by desired pieces (and not targeted by desired)
    let mut reserved: Vec<Key> = desired_keys.clone();
    let mut vacated: Vec<Key> = vec![];
    for &u in &desired_uids {
        if let Some(crate::game::Loc::Board(k)) = gc.find(u) {
            if !desired_keys.contains(&k) { vacated.push(k); }
        }
    }

    // Assign each bystander a legal destination tile (closest Manhattan distance among empty or vacated tiles)
    let mut bystander_dests: Vec<(u32, Key, Dir)> = vec![];
    for (buid, bfrom, bdir, bp) in &bystanders {
        let mut best: Option<(i32, Key)> = None;
        for &cand_k in all_tiles {
            if reserved.contains(&cand_k) { continue; }
            let is_empty = !gc.board.has(cand_k);
            let is_vac = vacated.contains(&cand_k);
            if !is_empty && !is_vac { continue; }
            if !gc.legal(bp, cand_k.0, cand_k.1, None) { continue; }
            let dist = (cand_k.0 - bfrom.0).abs() + (cand_k.1 - bfrom.1).abs();
            // Prefer truly empty tiles first so bystanders can move out before desired moves
            let cost = dist + if is_empty { 0 } else { 50 };
            if best.map(|x| cost < x.0).unwrap_or(true) { best = Some((cost, cand_k)); }
        }
        let (_, dst) = best?;
        reserved.push(dst);
        bystander_dests.push((*buid, dst, *bdir));
    }

    // Build full target plan: bystanders + desired
    let mut plan: Vec<(u32, Key, Dir)> = bystander_dests;
    plan.extend_from_slice(desired);

    // Execute moves in multiple passes; if a direct swap fails due to melee/ranged class mismatch, park the occupant on an empty legal tile.
    let at_goal = |gg: &Game, u: u32, k: Key, d: Dir| -> bool {
        matches!(gg.find(u), Some(crate::game::Loc::Board(ck)) if ck == k)
            && gg.piece(u).and_then(|p| p.dir).unwrap_or(Dir::Right) == d
    };
    for _pass in 0..6 {
        let mut all_ok = true;
        for &(u, k, d) in &plan {
            if at_goal(&gc, u, k, d) { continue; }
            all_ok = false;
            if gc.move_to_board(u, k.0, k.1, d).is_ok() { continue; }
            // Direct swap failed (likely melee vs ranged). If k is occupied by another chess piece, park that occupant on an empty legal tile first.
            if let Some(occ) = gc.board.get(k).cloned() {
                if occ.kind == Kind::Chess && !locked.contains(&occ.uid) {
                    let odir = occ.dir.unwrap_or(Dir::Right);
                    for &ek in all_tiles {
                        if gc.board.has(ek) { continue; }
                        if !gc.legal(&occ, ek.0, ek.1, None) { continue; }
                        if gc.move_to_board(occ.uid, ek.0, ek.1, odir).is_ok() {
                            let _ = gc.move_to_board(u, k.0, k.1, d);
                            break;
                        }
                    }
                }
            }
        }
        if all_ok { break; }
    }

    // Strict verification: 0 pieces lost, all desired pieces at exact tile & facing
    let new_chess_n = gc.board.v.iter().filter(|x| x.1.kind == Kind::Chess).count();
    if new_chess_n != orig_chess_n || gc.board.v.len() != orig_total_n { return None; }
    for &(u, k, d) in desired {
        if !at_goal(&gc, u, k, d) { return None; }
    }
    Some(gc)
}

/// ECON_AUTO_FACE=1: post-placement positional alignment for 铃兰 / 金铃兰 (front 1 / front 2 SERVER_GAIN)
/// and 塞雷娅 (front 1 SERVER_PREP_FIN) on normal prep rounds (R1–R13).
/// Rules to protect combat performance:
///   1. Never modifies Boss rounds (R14 Final Assault / R15 Hidden Core) — keeps `placement-v0.2.0.genrs` boss layout intact.
///   2. Only aligns 铃兰/金铃兰/塞雷娅 (never touches sniper carries like 空弦).
///   3. Only acts on genuinely high-value targets (score >= 8.0, e.g. 忍冬/锏/缪尔赛思/耶拉/奥斯塔/锡人/哈洛德/可露希尔/魔王/安洁莉娜).
///   4. Strongly prefers preserving the holder's combat facing direction and avoiding bystander displacement.
pub fn auto_face(g: &mut Game) {
    // Never disturb Final Assault (R14) or Hidden Core (R15) boss combat layouts
    if g.wave.is_none() || last_round(g) { return; }
    let ops: Vec<(Key, Piece)> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).cloned().collect();
    if ops.len() < 2 { return; }

    struct Holder {
        uid: u32,
        ev: &'static str,
        rep_ev: Option<&'static str>,
        reach: i32,
        behind: bool,
    }

    let mut holders: Vec<Holder> = vec![];
    for (_, p) in &ops {
        let ts = traits(g.d, p);
        for h in ts {
            let ev_s = event(h);
            let ev_static = match ev_s {
                "SERVER_PREP_FIN" => "SERVER_PREP_FIN",
                "SERVER_PREP_START" => "SERVER_PREP_START",
                _ => continue,
            };
            let (ss, is_row) = slots(h);
            if is_row || ss.is_empty() { continue; }
            let (reach, behind, rep_ev) = match h.effect_key.as_str() {
                "SERVER_TRIGGER_FRONT_COUNT" => (ss.len() as i32, false, Some("SERVER_GAIN")),
                "SERVER_TRIGGER_ANOTHER" if text(h, "scope") == "front" => (1, false, Some("SERVER_GAIN")),
                "SERVER_FRONT_SAME_EFFECT_PREP_FIN" => (1, false, Some("SERVER_PREP_FIN")),
                _ => continue,
            };
            if !holders.iter().any(|x| x.uid == p.uid) {
                holders.push(Holder { uid: p.uid, ev: ev_static, rep_ev, reach, behind });
            }
        }
    }
    if holders.is_empty() { return; }

    // Build an isolated board copy to evaluate exact single-target values cleanly
    let cur_layers = layers_now(g);
    let inv_mult = invest_mult_now(g);
    let inv_layers = g.d.bid("investShip").map(|b| g.layers_of(b)).unwrap_or(0.0);
    let has_closure = ops.iter().any(|(_, p)| g.d.ch(p.id).id.starts_with("chess_char_5_21_"));
    let push_inv100 = inv_layers < 100.0
        && g.round <= 12
        && ((has_closure && g.round <= 11) || (inv_layers >= 32.0 && g.round <= 11) || inv_layers >= 60.0);
    let mut apart = g.clone();
    let mut ks: Vec<Key> = g.board.v.iter().map(|x| x.0).collect();
    ks.sort();
    for x in apart.board.v.iter_mut() {
        let idx = ks.iter().position(|k| *k == x.0).unwrap_or(0) as i32;
        x.0 = (1000 + 10 * idx, 1000);
        x.1.dir = Some(Dir::Right);
    }

    let eval_pair = |h: &Holder, tgt_uid: u32| -> f64 {
        let mut gc = apart.clone();
        let at = match gc.board.v.iter().find(|x| x.1.uid == h.uid) { Some(x) => x.0, None => return 0.0 };
        let own = run(&mut gc.clone(), h.uid, h.ev);
        let step = if h.behind { -1 } else { 1 };
        for x in gc.board.v.iter_mut() {
            if x.1.uid == tgt_uid {
                x.0 = (at.0, at.1 + step);
                x.1.dir = Some(Dir::Up);
            }
        }
        let mut delta = run(&mut gc, h.uid, h.ev);
        for i in 0..NB { delta[i] -= own[i]; }
        let mut score = weighted_layer_gain(&cur_layers, &delta, push_inv100);
        if let Some(rev) = h.rep_ev {
            if let Some(tp) = g.piece(tgt_uid) {
                score += auto_face_gear_val(g, tp, rev, inv_mult);
            }
        }
        score
    };

    // Score all targets for each holder and sort holders by highest max potential value first.
    // Require score >= 8.0 so we only perturb combat layout for genuinely high-value triggers (忍冬/锏/缪尔赛思/耶拉/奥斯塔/锡人/可露希尔/魔王/安洁莉娜).
    let mut ranked_holders: Vec<(f64, Holder, Vec<(u32, f64)>)> = vec![];
    for h in holders {
        let mut tscores: Vec<(u32, f64)> = ops.iter()
            .filter(|(_, p)| p.uid != h.uid)
            .map(|(_, p)| (p.uid, eval_pair(&h, p.uid)))
            .filter(|&(_, v)| v >= 8.0)
            .collect();
        tscores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
        if tscores.is_empty() { continue; }
        let top_sum: f64 = tscores.iter().take(h.reach as usize).map(|x| x.1).sum();
        ranked_holders.push((top_sum, h, tscores));
    }
    if ranked_holders.is_empty() { return; }
    ranked_holders.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.uid.cmp(&b.1.uid)));

    // Deployable tiles of the current field
    let all_tiles: Vec<Key> = g.deploy_map_now().into_iter().map(|(k, _)| k).collect();
    if all_tiles.is_empty() { return; }

    let mut locked: Vec<u32> = vec![];
    let is_carry = |id: &str| -> bool {
        id.starts_with("chess_char_5_13_") || id.starts_with("chess_char_6_06_")
            || id.starts_with("chess_char_4_16_") || id.starts_with("chess_char_3_14_")
    };

    for (_, h, tscores) in ranked_holders {
        if locked.contains(&h.uid) { continue; }
        let Some(hp) = g.piece(h.uid).cloned() else { continue; };
        let Some(crate::game::Loc::Board(hk0)) = g.find(h.uid) else { continue; };
        let hdir0 = hp.dir.unwrap_or(Dir::Right);

        // Compute current live score of holder h on the current board
        let score_of_uid = |u: u32| -> f64 { tscores.iter().find(|x| x.0 == u).map(|x| x.1).unwrap_or(0.0) };
        let cur_live_score = {
            let mut s = 0.0;
            let (dr, dc) = (if h.behind { hdir0.opposite() } else { hdir0 }).vec();
            for step in 1..=h.reach {
                let k = (hk0.0 + dr * step, hk0.1 + dc * step);
                if let Some(p) = g.board.get(k) {
                    if p.kind == Kind::Chess && p.uid != h.uid { s += score_of_uid(p.uid); }
                }
            }
            s
        };
        let ideal_top: f64 = tscores.iter().take(h.reach as usize).map(|x| x.1).sum();
        if cur_live_score >= ideal_top - 1e-6 {
            // Already optimal! Lock holder + its active targets and move on with 0 disruption.
            locked.push(h.uid);
            let (dr, dc) = (if h.behind { hdir0.opposite() } else { hdir0 }).vec();
            for step in 1..=h.reach {
                if let Some(p) = g.board.get((hk0.0 + dr * step, hk0.1 + dc * step)) {
                    if p.kind == Kind::Chess && score_of_uid(p.uid) > 1e-6 && !locked.contains(&p.uid) { locked.push(p.uid); }
                }
            }
            continue;
        }

        // Build candidate target tuples: for reach==2 try top pairs (both orders!) first, then single targets
        let mut target_sets: Vec<(f64, Vec<u32>)> = vec![];
        let top_k = tscores.len().min(6);
        if h.reach >= 2 && top_k >= 2 {
            for i in 0..top_k {
                for j in (i + 1)..top_k {
                    let v = tscores[i].1 + tscores[j].1;
                    target_sets.push((v, vec![tscores[i].0, tscores[j].0]));
                    target_sets.push((v, vec![tscores[j].0, tscores[i].0]));
                }
            }
        }
        for i in 0..top_k {
            target_sets.push((tscores[i].1, vec![tscores[i].0]));
        }
        target_sets.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        // Search over legal tile alignments, maximizing (value_gain * 100 - disruption_cost)
        let mut best_choice: Option<(f64, Vec<(u32, Key, Dir)>)> = None;
        let mut best_val_found = cur_live_score;

        for (tval, tuids) in &target_sets {
            if *tval <= cur_live_score + 1e-6 { continue; }
            if *tval + 1e-6 < best_val_found { break; } // already found a strictly higher-value legal placement
            let tpieces: Vec<(u32, Key, Dir, Piece)> = tuids.iter().filter_map(|&u| {
                let p = g.piece(u)?.clone();
                let crate::game::Loc::Board(k) = g.find(u)? else { return None; };
                Some((u, k, p.dir.unwrap_or(Dir::Right), p))
            }).collect();
            if tpieces.len() != tuids.len() { continue; }

            let mut best_for_tuple: Option<(f64, Vec<(u32, Key, Dir)>)> = None;
            for &hk in &all_tiles {
                if !g.legal(&hp, hk.0, hk.1, None) { continue; }
                for d in [Dir::Right, Dir::Left, Dir::Up, Dir::Down] {
                    let step_dir = if h.behind { d.opposite() } else { d };
                    let (dr, dc) = step_dir.vec();
                    let mut ok = true;
                    let mut desired = Vec::with_capacity(1 + tpieces.len());
                    desired.push((h.uid, hk, d));
                    for (idx, (tu, tk0, tdir0, tp)) in tpieces.iter().enumerate() {
                        let tk = (hk.0 + dr * (idx as i32 + 1), hk.1 + dc * (idx as i32 + 1));
                        if !crate::game::in_field(tk.0, tk.1) || !g.legal(tp, tk.0, tk.1, None) { ok = false; break; }
                        // If target is already locked, it MUST stay on its exact current tile!
                        if locked.contains(tu) && tk != *tk0 { ok = false; break; }
                        desired.push((*tu, tk, *tdir0));
                    }
                    if !ok { continue; }

                    // Check bystanders are not locked or summons, and compute disruption cost
                    // Strongly penalize changing holder's attack direction away from enemies (+18) or displacing bystanders (+40/+80)
                    let d_uids: Vec<u32> = desired.iter().map(|x| x.0).collect();
                    let mut disrupt = ((hk.0 - hk0.0).abs() + (hk.1 - hk0.1).abs()) as f64;
                    if d != hdir0 { disrupt += if d == hdir0.opposite() { 28.0 } else { 14.0 }; }
                    for (idx, (_, tk0, _, tp)) in tpieces.iter().enumerate() {
                        let tk = desired[idx + 1].1;
                        let dist = ((tk.0 - tk0.0).abs() + (tk.1 - tk0.1).abs()) as f64;
                        if dist > 0.0 {
                            let w = if is_carry(&g.d.ch(tp.id).id) { 25.0 } else { 4.0 };
                            disrupt += w + dist;
                        }
                    }
                    for &(_, dk, _) in &desired {
                        if let Some(occ) = g.board.get(dk) {
                            if !d_uids.contains(&occ.uid) {
                                if occ.kind != Kind::Chess || locked.contains(&occ.uid) { ok = false; break; }
                                let w = if is_carry(&g.d.ch(occ.id).id) { 80.0 } else { 40.0 };
                                disrupt += w;
                            }
                        }
                    }
                    if !ok { continue; }

                    if best_for_tuple.as_ref().map(|x| disrupt < x.0).unwrap_or(true) {
                        best_for_tuple = Some((disrupt, desired));
                    }
                }
            }

            if let Some((disrupt, desired)) = best_for_tuple {
                // Verify legality on clone before accepting
                if apply_alignment_clone(g, &desired, &locked, &all_tiles).is_some() {
                    let score = *tval * 100.0 - disrupt;
                    if *tval > best_val_found + 1e-6 || best_choice.as_ref().map(|x| score > x.0).unwrap_or(true) {
                        best_val_found = *tval;
                        best_choice = Some((score, desired));
                    }
                }
            }
        }

        if let Some((_, desired)) = best_choice {
            if let Some(gc) = apply_alignment_clone(g, &desired, &locked, &all_tiles) {
                *g = gc;
                for (u, _, _) in desired {
                    if !locked.contains(&u) { locked.push(u); }
                }
            }
        }
    }
}
