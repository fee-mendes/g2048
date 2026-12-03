use g2048_worker::xue::{search, search_fast, Board, Cache, Game};

/// The bitboard search must agree with the reference search, score and move, on real boards.
#[test]
fn fast_search_matches_reference() {
    let mut g = Game::new(7);
    let (mut c1, mut c2) = (Cache::new(), Cache::new());
    let mut checked = 0;
    for step in 0..3000 {
        let (mut m1, mut m2) = (0, 0);
        c1.clear();
        c2.clear();
        let h1 = search(&g.board, 2, &mut c1, &mut m1);
        let h2 = search_fast(&g.board, 2, &mut c2, &mut m2).expect("small ranks");
        assert_eq!((h1, m1), (h2, m2), "step {step}");
        checked += 1;
        if m1 < 0 || !g.board.do_move(m1 as usize) || !g.spawn() {
            break;
        }
    }
    assert!(checked > 500, "{checked}");
    let _ = Board::default();
}
