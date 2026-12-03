use g2048_worker::xue::GlibcRand;

/// First values of glibc's rand() after srand(seed), recorded from a C program on glibc.
#[test]
fn matches_glibc() {
    let cases: [(u32, [i32; 5]); 4] = [
        (1, [1804289383, 846930886, 1681692777, 1714636915, 1957747793]),
        (3016, [762502768, 1754473888, 567561703, 911386423, 1090776467]),
        (2001, [215583612, 99889016, 170899107, 1107339941, 2083378465]),
        (4000000000, [1111130805, 1380198982, 1306113867, 1557021840, 1956528986]),
    ];
    for (seed, want) in cases {
        let mut g = GlibcRand::new(seed);
        let got: Vec<i32> = (0..5).map(|_| g.next()).collect();
        assert_eq!(got, want, "seed {seed}");
    }
}
