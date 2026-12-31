use stronghold_rs::{
    data::Data,
    game::{Dir, Game, Key, Kind, Piece},
    teach::{self, GenCfg, SimCtx},
    waves,
};

fn make_item(g: &mut Game, item_id: &str) -> Piece {
    let idx = g.d.items.iter().position(|x| x.id == item_id).unwrap_or_else(|| panic!("missing item {item_id}")) as u16;
    g.uid_seq += 1;
    Piece {
        uid: g.uid_seq, kind: Kind::Item, id: idx, items: vec![], count: None, owner_uid: None,
        pool_copies: 0, bought_round: 1, meta: Default::default(), dir: None,
        defer_merge: false, pending_fusion: false, merged_into: None,
    }
}

fn make_chess(g: &mut Game, char_id: &str, item_ids: &[&str]) -> Piece {
    let idx = g.d.chess.iter().position(|x| x.id == char_id).unwrap_or_else(|| panic!("missing chess {char_id}")) as u16;
    let items: Vec<Piece> = item_ids.iter().map(|it| make_item(g, it)).collect();
    g.uid_seq += 1;
    Piece {
        uid: g.uid_seq, kind: Kind::Chess, id: idx, items, count: None, owner_uid: None,
        pool_copies: 3, bought_round: 1, meta: Default::default(), dir: Some(Dir::Right),
        defer_merge: false, pending_fusion: false, merged_into: None,
    }
}

fn face_towards(from: Key, target: (f64, f64)) -> Dir {
    let dr = target.0 - from.0 as f64;
    let dc = target.1 - from.1 as f64;
    if dc.abs() >= dr.abs() {
        if dc >= 0.0 { Dir::Right } else { Dir::Left }
    } else if dr >= 0.0 {
        Dir::Up
    } else {
        Dir::Down
    }
}

struct BossScout {
    name: String,
    fly: bool,
    samples: Vec<(f64, f64)>,
}

impl teach::FinalObserver for BossScout {
    fn attach(&mut self, _battle: &mut stronghold_rs::sim::Battle) {}
    fn frame(&mut self, b: &stronghold_rs::sim::Battle, _team_lp: f64) {
        if b.tick_count % 30 != 0 || self.samples.len() >= 40 { return; }
        if let Some(e) = b.units.iter().filter(|u| matches!(u.kind, stronghold_rs::sim::Kind::Enemy) && u.alive && u.deployed)
            .max_by(|a, c| a.base.max_hp.partial_cmp(&c.base.max_hp).unwrap_or(std::cmp::Ordering::Equal))
        {
            if self.name.is_empty() {
                self.name = e.def_id.clone();
                self.fly = e.motion == "FLY";
            }
            self.samples.push((e.y, e.x)); // row=y, col=x
        }
    }
}

fn place_around_boss(g: &mut Game, target: (f64, f64), shift_c: i32) {
    let tiles = g.deploy_map_now();
    let pieces: Vec<Piece> = g.board.v.iter().map(|x| x.1.clone()).collect();
    g.board.clear();
    let mut used: Vec<Key> = vec![];
    // Sort pieces: Bellones & Degenbrecher & Ines-alt first so carries get the prime tiles right on the boss!
    let mut ordered = pieces;
    ordered.sort_by_key(|p| {
        let id = g.d.ch(p.id).id.as_str();
        if id.starts_with("chess_char_5_13_") { 0 }      // 贝洛内
        else if id.starts_with("chess_char_6_14_") { 1 } // 锏
        else if id.starts_with("chess_char_3_13_") { 2 } // 忍冬
        else if id.starts_with("chess_char_6_12_") { 3 } // 魔王
        else if id.starts_with("chess_char_5_12_") { 4 } // 铃兰
        else if id.starts_with("chess_char_5_07_") { 5 } // 圣聆初雪
        else { 6 }
    });
    let adj_target = (target.0, target.1 + shift_c as f64);
    for mut p in ordered {
        let mut legal_tiles: Vec<(f64, Key)> = tiles.iter().filter_map(|&(k, _)| {
            if used.contains(&k) || !g.legal(&p, k.0, k.1, None) { return None; }
            let d2 = (k.0 as f64 - adj_target.0).powi(2) + (k.1 as f64 - adj_target.1).powi(2);
            Some((d2, k))
        }).collect();
        legal_tiles.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        if let Some((_, k)) = legal_tiles.first().copied() {
            used.push(k);
            p.dir = Some(face_towards(k, target));
            g.board.set(k, p);
        }
    }
    g.recompute();
}

fn main() {
    let mode = "mode_single_20";
    let d = Data::load(&stronghold_rs::data::version_dir(), mode);
    let sim = SimCtx::load(&stronghold_rs::env::simdata_path());
    let gc = GenCfg::from_env().expect("set ECON_GEN_RS");
    let label = std::env::var("DREAM_LABEL").unwrap_or_else(|_| "Dream".into());

    let variants: Vec<(&str, Vec<(&str, Vec<&str>)>)> = vec![
        ("方案B: 双贝洛内★+异拉+妮芙", vec![
            ("chess_char_6_12_b", vec![]),
            ("chess_char_6_14_b", vec!["chess_item_6_03_e_a", "chess_item_3_01_e_b"]),
            ("chess_char_5_13_b", vec!["chess_item_6_03_e_a", "chess_item_4_10_e_b"]),
            ("chess_char_5_13_b", vec!["chess_item_6_03_e_a", "chess_item_4_10_e_b"]),
            ("chess_char_3_13_b", vec!["chess_item_6_03_e_a", "chess_item_4_10_e_b"]),
            ("chess_char_5_12_b", vec!["chess_item_4_10_e_b"]),
            ("chess_char_6_06_b", vec!["chess_item_3_14_e_b", "chess_item_4_10_e_b"]),
            ("chess_char_6_10_b", vec!["chess_item_3_14_e_b"]),
        ]),
        ("方案C: 三贝洛内★+异拉[迅捷粮]", vec![
            ("chess_char_6_12_b", vec![]),
            ("chess_char_6_14_b", vec!["chess_item_6_03_e_a", "chess_item_3_01_e_b"]),
            ("chess_char_5_13_b", vec!["chess_item_6_03_e_a", "chess_item_4_10_e_b"]),
            ("chess_char_5_13_b", vec!["chess_item_6_03_e_a", "chess_item_4_10_e_b"]),
            ("chess_char_5_13_b", vec!["chess_item_6_03_e_a", "chess_item_4_10_e_b"]),
            ("chess_char_3_13_b", vec!["chess_item_6_03_e_a", "chess_item_4_10_e_b"]),
            ("chess_char_5_12_b", vec!["chess_item_4_10_e_b"]),
            ("chess_char_6_06_b", vec!["chess_item_6_03_e_a", "chess_item_3_04_e_b"]),
        ]),
        ("方案D: 双贝洛内★+圣聆初雪★(挂冰)+异拉[迅捷粮]", vec![
            ("chess_char_6_12_b", vec![]),
            ("chess_char_6_14_b", vec!["chess_item_6_03_e_a", "chess_item_3_01_e_b"]),
            ("chess_char_5_13_b", vec!["chess_item_6_03_e_a", "chess_item_4_10_e_b"]),
            ("chess_char_5_13_b", vec!["chess_item_6_03_e_a", "chess_item_4_10_e_b"]),
            ("chess_char_3_13_b", vec!["chess_item_6_03_e_a", "chess_item_4_10_e_b"]),
            ("chess_char_5_12_b", vec!["chess_item_4_10_e_b"]),
            ("chess_char_6_06_b", vec!["chess_item_6_03_e_a", "chess_item_3_04_e_b"]),
            ("chess_char_5_07_b", vec!["chess_item_3_14_e_b", "chess_item_4_10_e_b"]),
        ]),
    ];

    let hidden_bosses: Vec<String> = d.boss_weights(true).into_iter().map(|(id, _)| id).collect();
    println!("================ {label} (贴脸Boss最优站位实测) ================");

    // First scout each boss's actual standing/walking coordinates!
    let mut boss_pos: Vec<(String, bool, Vec<(f64, f64)>)> = vec![];
    for (bi, hbid) in hidden_bosses.iter().enumerate() {
        let mut g = Game::new(&d, 42000 + bi as u32);
        g.strict_bans = false;
        g.round = 15;
        g.lp = 20.0;
        g.setup.hidden_boss_id = Some(hbid.clone());
        g.wave = None;
        g.boss_wave = Some(waves::build_boss_wave(&d, &g.setup, 15, hbid, true));
        let tiles = g.deploy_map_now();
        let p = make_chess(&mut g, "chess_char_5_12_b", &[]);
        if let Some(&(k, _)) = tiles.iter().find(|&&(k, _)| g.legal(&p, k.0, k.1, None)) {
            g.board.set(k, p);
        }
        g.recompute();
        let mut sc = BossScout { name: String::new(), fly: false, samples: vec![] };
        let mut tlp = 20.0;
        let _ = teach::run_final_observed(&mut g, &sim, true, &mut tlp, Some(&mut sc));
        let pts = if sc.samples.is_empty() {
            vec![(2.5, 10.0)]
        } else {
            let first = sc.samples[0];
            let mid = sc.samples[sc.samples.len() / 3];
            let late = sc.samples[(sc.samples.len() * 2) / 3];
            vec![first, mid, late]
        };
        println!("  [探路 {hbid:8}] def={} fly={} 轨迹采样={:?}", sc.name, sc.fly, pts);
        boss_pos.push((sc.name, sc.fly, pts));
    }

    for (vname, roster) in &variants {
        println!("\n--- {vname} ---");
        let mut secs_win = vec![];
        let mut wins = 0usize;
        for (bi, hbid) in hidden_bosses.iter().enumerate() {
            let mut g = Game::new(&d, 42000 + bi as u32);
            g.strict_bans = false;
            g.band_id = Some("band_gain".into());
            g.round = 15;
            g.lp = 20.0;
            g.setup.hidden_boss_id = Some(hbid.clone());
            g.wave = None;
            g.boss_wave = Some(waves::build_boss_wave(&d, &g.setup, 15, hbid, true));
            g.deploy_map_now();

            if let Some(b) = d.bid("siracusaShip") { g.layers.push((b, 650.0)); }
            if let Some(b) = d.bid("kjeragShip") { g.layers.push((b, 420.0)); }
            if let Some(b) = d.bid("swiftShip") { g.layers.push((b, 230.0)); }

            let tiles = g.deploy_map_now();
            let mut used = vec![];
            for (cid, eqs) in roster {
                let p = make_chess(&mut g, cid, eqs);
                let tile = tiles.iter().find(|&&(k, _)| !used.contains(&k) && g.legal(&p, k.0, k.1, None))
                    .map(|&(k, _)| k).unwrap_or((2, 10));
                used.push(tile);
                g.board.set(tile, p);
            }
            g.recompute();

            let mut cands = vec![];
            {
                let mut g0 = g.clone();
                let _ = teach::gen_pick_or_search(&mut g0, &gc);
                cands.push(g0);
            }
            for &pt in &boss_pos[bi].2 {
                for shift in [-1, 0, 1] {
                    let mut gx = g.clone();
                    place_around_boss(&mut gx, pt, shift);
                    cands.push(gx);
                }
            }

            let mut best_out: Option<(teach::FinalOut, f64)> = None;
            for mut cg in cands {
                let mut tlp = 20.0;
                let out = teach::run_final(&mut cg, &sim, true, &mut tlp);
                let better = match &best_out {
                    None => true,
                    Some((bo, _)) => {
                        if out.victory != bo.victory { out.victory }
                        else if out.victory { out.elapsed_real < bo.elapsed_real }
                        else { out.pool.0 < bo.pool.0 }
                    }
                };
                if better { best_out = Some((out, tlp)); }
            }
            let (out, tlp) = best_out.unwrap();
            let dmg_pct = 100.0 * (1.0 - out.pool.0 / out.pool.1.max(1.0));
            let sec = out.elapsed_real / out.scale.max(1e-9);
            if out.victory { wins += 1; secs_win.push(sec); }
            let dps_m = (out.pool.1 - out.pool.0) / 1e6 / sec.max(0.1);
            let mut top_ops: Vec<(String, f64)> = out.tally.iter().filter_map(|v| {
                let a = v.as_array()?;
                Some((a.first()?.as_str()?.to_string(), a.get(1)?.as_f64()?))
            }).collect();
            top_ops.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_str: String = top_ops.into_iter().take(3)
                .map(|(nm, dm)| format!("{}:{:.1}M", nm, dm / 1e6))
                .collect::<Vec<_>>().join(" ");
            println!(
                "  [{hbid:8}] 血池={:5.2}M | {} | 伤害={:5.1}% | 用时={:5.1}s | 均DPS={:5.2}M/s | 剩LP={:2.0} | Top: {}",
                out.pool.1 / 1e6,
                if out.victory { "击杀✅" } else { "未杀❌" },
                dmg_pct, sec, dps_m, tlp, top_str
            );
        }
        let avg_s = if secs_win.is_empty() { 0.0 } else { secs_win.iter().sum::<f64>() / secs_win.len() as f64 };
        println!("  => 汇总: 通关 {}/{} | 平均击杀用时: {:.1}s", wins, hidden_bosses.len(), avg_s);
    }
}
