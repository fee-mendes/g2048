use g2048_worker::endgame::{pack, Solver};

fn board(rows: [[u8; 4]; 4]) -> u64 {
    let mut c = [0u8; 16];
    for (y, row) in rows.iter().enumerate() {
        c[y * 4..y * 4 + 4].copy_from_slice(row);
    }
    pack(&c)
}

#[test]
fn adjacent_32768s_win_now() {
    let mut s = Solver::new(10);
    let mut c = [0u8; 16];
    c[0] = 15;
    c[1] = 15;
    assert_eq!(s.best(pack(&c)).0, 1.0);
}

#[test]
fn big_tiles_may_not_slide_into_space() {
    let s = Solver::new(10);
    let b = board([[0, 12, 0, 0], [0; 4], [0; 4], [0; 4]]);
    assert!(s.apply(b, 1).is_none()); // left slides the 4096 into empty space
    assert!(s.apply(b, 0).is_none()); // up: nothing moves
    assert!(s.apply(b, 3).is_none()); // down slides it
}

#[test]
fn big_tiles_may_not_follow_small_merges() {
    let s = Solver::new(10);
    // 2 2 4096 _ : left would merge the 2s and shift the 4096.
    let b = board([[1, 1, 12, 0], [0; 4], [0; 4], [0; 4]]);
    assert!(s.apply(b, 1).is_none());
}

#[test]
fn big_merge_is_success() {
    let s = Solver::new(10);
    // 1024 _ 1024 _ : merging across the gap starts the cascade.
    let b = board([[10, 0, 10, 0], [0; 4], [0; 4], [0; 4]]);
    assert_eq!(s.apply(b, 1), Some((board([[11, 0, 0, 0], [0; 4], [0; 4], [0; 4]]), true)));
}

#[test]
fn one_merge_away() {
    // Only the top row can move: left, spawn, left again merges the 32768s.
    let mut s = Solver::new(6);
    s.max_sum = u32::MAX;
    let b = board([[15, 14, 14, 0], [13, 12, 11, 10], [9, 8, 7, 6], [5, 4, 3, 2]]);
    let (p, m) = s.best(b);
    assert_eq!(m, 1);
    assert_eq!(p, 1.0);
}

#[test]
fn layered_matches_dfs() {
    // Snake 32768..256 plus a 128; win = build another 128 next to it in 7 free cells.
    let b = board([[15, 14, 13, 12], [8, 9, 10, 11], [7, 0, 0, 0], [0, 0, 1, 0]]);
    let mut dfs = Solver::new(7);
    let (p1, m1) = dfs.best(b);
    let layered = Solver::new(7);
    let layers = layered.solve_layers(b, None, false);
    let dir = std::env::temp_dir().join(format!("endgame-test-{}", std::process::id()));
    let on_disk = layered.solve_layers(b, Some(&dir), false);
    assert_eq!(layered.best_from(&on_disk, b), layered.best_from(&layers, b));
    assert_eq!(on_disk.value(layers_probe(&layers)), layers.value(layers_probe(&layers)));
    std::fs::remove_dir_all(&dir).unwrap();
    let (p2, m2) = layered.best_from(&layers, b);
    eprintln!("p={p1} move={m1} dfs_states={} layered_states={}", dfs.memo.len(), layers.states());
    assert!((p1 - p2).abs() < 1e-5, "{p1} vs {p2}");
    assert_eq!(m1, m2);
    assert!(p1 > 0.0);
}

/// Some afterstate deep in the solved set (for comparing stores).
fn layers_probe(l: &g2048_worker::endgame::Layers) -> u64 {
    let s = Solver::new(7);
    let b = board([[15, 14, 13, 12], [8, 9, 10, 11], [7, 0, 0, 0], [0, 0, 1, 0]]);
    let (a, _) = s.apply(b, 1).unwrap();
    assert!(l.value(a) > 0.0);
    a
}

#[test]
fn symmetries_map_moves_consistently() {
    use g2048_worker::endgame::{sym_move, transform};
    let s = Solver::with_mode(16, g2048_worker::endgame::Mode::Free);
    let b = board([[1, 0, 2, 0], [3, 3, 0, 1], [0, 4, 0, 0], [2, 0, 0, 5]]);
    for t in 0..8 {
        for m in 0..4 {
            let real = s.apply(b, m).map(|x| transform(t, x.0));
            let mapped = s.apply(transform(t, b), sym_move(t, m)).map(|x| x.0);
            assert_eq!(real, mapped, "symmetry {t} move {m}");
        }
    }
}

#[test]
fn seeds_cover_small_arrangements() {
    use g2048_worker::endgame::seeds;
    let layout = board([[15, 14, 13, 12], [11, 10, 9, 8], [7, 6, 5, 4], [0, 0, 0, 0]]);
    // 4 free cells, tiles below 16 summing to <= 4: empty, one 2 (4 ways), one 4 (4), two 2s (6).
    assert_eq!(seeds(layout, 4, 4).len(), 1 + 4 + 4 + 6);
}

#[test]
fn table_lookup_in_any_orientation() {
    use g2048_worker::endgame::{canonical, seeds, sym_move, transform, Table};
    let big = 7;
    let game = board([[15, 14, 13, 12], [8, 9, 10, 11], [7, 0, 0, 0], [0, 0, 1, 0]]);
    let layout = canonical(g2048_worker::endgame::bigs(game, big));
    let solver = Solver::new(big);
    let dir = std::env::temp_dir().join(format!("endgame-table-{}", std::process::id()));
    solver.solve_seeds(&seeds(layout, big, 8), Some(&dir), false);
    std::fs::write(dir.join("table"), format!("{layout:016x} {big} fixed 0\n")).unwrap();
    let table = Table::open(&dir).unwrap();
    // The game board and a rotated/mirrored copy must get the same probability, with the
    // move mapped through the symmetry.
    let (p, m) = table.suggest(game).expect("layout matches");
    assert!(p > 0.0);
    for t in 1..8 {
        let (pt, mt) = table.suggest(transform(t, game)).unwrap();
        assert_eq!(pt, p, "symmetry {t}");
        assert_eq!(mt, sym_move(t, m), "symmetry {t}");
    }
    // Same answer as solving from this board alone.
    let own = solver.solve_layers(game, None, false);
    assert_eq!(solver.best_from(&own, game).0, p);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn build_to_cascades_into_the_target() {
    // 16384 is missing; 8192 4096 sit in the snake next to a 2048 pair: left merges the 2048s
    // (big merge, not yet success), then the chain cascades into 16384.
    let mut s = Solver::build_to(11, 14);
    let b = board([[15, 13, 12, 11], [0, 0, 0, 11], [0; 4], [0; 4]]);
    // up: 2048 (row 1) merges into the 2048 above -> 4096 next to 4096.
    let (p, _) = s.best(b);
    assert!(p > 0.99, "{p}");
    // No success before the 16384 exists.
    let (nb, won) = s.apply(b, 0).unwrap();
    assert!(!won);
    assert_eq!(nb, board([[15, 13, 12, 12], [0; 4], [0; 4], [0; 4]]));
}

#[test]
fn squeeze_detects_scrambled_16384_build() {
    use g2048_worker::endgame::squeeze;
    // Game 2009 at depth 5, just before dying: building 16384 next to the 32768.
    let b = board([[15, 13, 10, 8], [12, 11, 9, 7], [4, 6, 5, 4], [2, 1, 2, 1]]);
    assert_eq!(squeeze(b, 9, 1, 9, 11), Some((8, 14)));
    assert_eq!(squeeze(b, 6, 1, 9, 11), Some((5, 14)));
    assert_eq!(squeeze(b, 5, 1, 9, 11), None); // the 16 appears twice
    // With min_big 7 only 128 and up may be fixed: 7 free cells at 128.
    assert_eq!(squeeze(b, 9, 7, 9, 11), Some((8, 14)));
    // Complete chain 16384..: the build is a partner for the 16384 (making 32768).
    let chain = board([[14, 13, 12, 11], [7, 8, 9, 10], [0, 1, 0, 0], [0; 4]]);
    assert_eq!(squeeze(chain, 9, 7, 9, 11), Some((8, 15)));
}

#[test]
fn compact_table_matches_memory() {
    use g2048_worker::endgame::{bigs, canonical, seeds, Packing};
    let big = 7;
    let game = board([[15, 14, 13, 12], [8, 9, 10, 11], [7, 0, 0, 0], [0, 0, 1, 0]]);
    let layout = canonical(bigs(game, big));
    let mem = Solver::new(big).solve_seeds(&seeds(layout, big, 8), None, false);
    let mut s = Solver::new(big);
    s.packing = Some(Packing::new(layout));
    let dir = std::env::temp_dir().join(format!("endgame-compact-{}", std::process::id()));
    let disk = s.solve_seeds(&seeds(layout, big, 8), Some(&dir), false);
    let probe = Solver::new(big);
    let mut checked = 0;
    for b in seeds(layout, big, 8) {
        for m in 0..4 {
            if let Some((a, false)) = probe.apply(b, m) {
                assert!((mem.value(a) - disk.value(a)).abs() <= 1.0 / 65535.0, "{a:016x}");
                checked += 1;
            }
        }
    }
    assert!(checked > 10);
    std::fs::remove_dir_all(&dir).unwrap();
}
