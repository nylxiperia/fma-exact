use fma_exact::float::{BF16, E4M3, E5M2, FP16, Span};
use fma_exact::schedule::{Schedule, Shape, Tree};
use fma_exact::search::{Outcome, Problem};
use std::time::{Duration, Instant};

#[test]
fn brute_force_global_fp8() {
    // Enumerate all finite coefficients independently of the contractor.
    for f in [E4M3, E5M2] {
        let s = Schedule {
            f,
            shape: Shape::Exp2,
            tree: Tree::Horner,
            clamp: f.one() - 1,
        };
        let p = Problem {
            s,
            start: 0,
            ord_start: None,
            targets: (0..f.one()).map(|x| [f.value(x).exp2(), 0.]).collect(),
            mono: false,
            fixed_first: false,
            split: None,
        };
        let score = |c: &[u16]| {
            (0..f.one())
                .rev()
                .map(|u| (f.value(s.eval(u, c)) - p.targets[u as usize][0]).abs())
                .fold(0.0, f64::max)
        };
        let mut minimum = f64::INFINITY;
        let Span(l, h) = f.finite();
        for i in l..=h {
            for j in l..=h {
                minimum = minimum.min(score(&[f.from_ord(i), f.from_ord(j)]));
            }
        }
        let (best, done, _) = p.optimize(
            &[f.half(), f.half()],
            65536,
            3,
            Instant::now() + Duration::from_secs(10),
        );
        assert!(done);
        assert_eq!(score(&best), minimum);
    }
}

#[test]
fn exhaustive_small_boxes() {
    for f in [BF16, FP16, E5M2] {
        for tree in [Tree::Horner, Tree::Estrin] {
            for n in 3..=5 {
                let s = Schedule {
                    f,
                    shape: Shape::General,
                    tree,
                    clamp: f.one(),
                };
                let center = [
                    f.half(),
                    f.one(),
                    f.half() | f.sign,
                    f.half(),
                    f.half() | f.sign,
                ];
                let start = f.half() - 2;
                let p = Problem {
                    s,
                    start,
                    ord_start: None,
                    targets: (start..=s.clamp).map(|u| [f.value(u).cos(), 0.]).collect(),
                    mono: false,
                    fixed_first: false,
                    split: None,
                };
                let score = |c: &[u16]| {
                    (start..=s.clamp)
                        .map(|u| (f.value(s.eval(u, c)) - p.targets[(u - start) as usize][0]).abs())
                        .fold(0.0, f64::max)
                };
                let mut optimum = f64::INFINITY;
                for mut i in 0..3i32.pow(n as u32) {
                    let mut b = center;
                    for c in &mut b[..n] {
                        *c = f.from_ord(f.to_ord(*c) + (i % 3) - 1);
                        i /= 3
                    }
                    optimum = optimum.min(score(&b[..n]));
                }
                let (best, done, _) =
                    p.optimize(&center[..n], 1, 2, Instant::now() + Duration::from_secs(10));
                assert!(done);
                assert_eq!(score(&best), optimum);
            }
        }
    }
}

#[test]
fn every_wrapper_preserves_its_preimage() {
    for f in [E4M3, E5M2] {
        for shape in [
            Shape::Centered,
            Shape::Offset,
            Shape::Odd,
            Shape::Tanh,
            Shape::Even,
            Shape::TimesCentered,
            Shape::Exp2,
            Shape::General,
        ] {
            let s = Schedule {
                f,
                shape,
                tree: Tree::Horner,
                clamp: f.one() + 3,
            };
            for u in [0, 1, f.half(), f.one(), f.one() + 3] {
                for x in [u, u | f.sign] {
                    for g in [
                        Span(-1, 0),
                        Span(0, 0),
                        Span(-33, 40),
                        Span(15, 60),
                        Span(1, 2),
                        f.finite(),
                    ] {
                        let p = s.invert(x, g);
                        for o in f.finite().0..=f.finite().1 {
                            let y = s.finish(x, f.from_ord(o));
                            assert_eq!(p.iter().any(|r| r.contains(o)), g.contains(f.to_ord(y)));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn two_piece_junction_matches_enumeration() {
    check_junction(Shape::Centered)
}

#[test]
fn free_offset_junction_matches_enumeration() {
    check_junction(Shape::Offset)
}

fn check_junction(shape: Shape) {
    let f = E5M2;
    let start = f.half();
    let j = 4;
    let s = Schedule {
        f,
        shape,
        tree: Tree::Horner,
        clamp: f.one() + 2,
    };
    let n = (s.clamp - start + 1) as usize;
    let p = Problem {
        s,
        start,
        ord_start: None,
        targets: vec![[0.; 2]; n],
        mono: true,
        fixed_first: false,
        split: Some(j),
    };
    let x = [f.half() - 4, 0, 0, f.half() - 4, 0, 0];
    for threshold in (f.half()..=f.one()).chain([f.one() + 1]) {
        let goals = vec![[Span(threshold as i32, f.finite().1), f.finite()]; n];
        let sat = (0..729).any(|mut v| {
            let mut c = x;
            for a in &mut c {
                *a = f.from_ord(f.to_ord(*a) + v % 3 - 1);
                v /= 3
            }
            let mut prev = (f64::NEG_INFINITY, f64::INFINITY);
            for u in start..=s.clamp {
                let out = |x| s.lop3(x, start + j as u16, &c[..3], &c[3..]);
                let next = (f.value(out(u)), f.value(out(u | f.sign)));
                if next.0 < f.value(threshold) || next.0 < prev.0 || next.1 > prev.1 {
                    return false;
                }
                prev = next;
            }
            true
        });
        let (result, _) = p.prove(&x, 1, 2, Instant::now() + Duration::from_secs(10), &goals);
        assert!(!matches!(result, Outcome::Timeout));
        assert_eq!(sat, matches!(result, Outcome::Sat(_)));
    }
}

#[test]
fn free_offset_rejects_negative_to_positive_join_drop() {
    let f = BF16;
    let s = Schedule {
        f,
        shape: Shape::Offset,
        tree: Tree::Horner,
        clamp: 0,
    };
    let p = Problem {
        s,
        start: 0,
        ord_start: None,
        targets: vec![[0.5, 0.5]],
        mono: true,
        fixed_first: false,
        split: None,
    };
    let goals = vec![[f.finite(), f.finite()]];
    let (res, _) = p.prove(&[0xbe80, 0, 0], 0, 1, Instant::now() + Duration::from_secs(5), &goals);
    assert!(matches!(res, Outcome::Unsat));
}

#[test]
fn optimize_rejects_infeasible_monotone_seed() {
    let f = BF16;
    let s = Schedule {
        f,
        shape: Shape::Centered,
        tree: Tree::Horner,
        clamp: 0x3f81,
    };
    let p = Problem {
        s,
        start: 0x3f80,
        ord_start: None,
        targets: vec![[0.73, 0.27], [0.73, 0.27]],
        mono: true,
        fixed_first: false,
        split: None,
    };
    let (best, done, _) = p.optimize(&[0xbf00, 0, 0], 0, 1, Instant::now() + Duration::from_secs(5));
    assert!(done && best.is_empty());
}

#[test]
fn brute_force_asymmetric_and_negative_general_domains() {
    // Verify global optimality on signed asymmetric [-1.0, 2.0] and negative-only [-2.0, -0.5].
    for f in [E4M3, E5M2] {
        let domains = [
            (f.to_ord(f.one() | f.sign), f.to_ord(f.one() + (1 << f.frac))),
            (
                f.to_ord((f.one() + (1 << f.frac)) | f.sign),
                f.to_ord(f.half() | f.sign),
            ),
        ];
        for (lo, hi) in domains {
            let s = Schedule {
                f,
                shape: Shape::General,
                tree: Tree::Horner,
                clamp: f.limit - 1,
            };
            let targets: Vec<[f64; 2]> = (lo..=hi)
                .map(|o| {
                    let x = f.value(f.from_ord(o));
                    [(1.0 + x.exp()).ln(), 0.0] // softplus(x)
                })
                .collect();
            let p = Problem {
                s,
                start: 0,
                ord_start: Some(lo),
                targets: targets.clone(),
                mono: false,
                fixed_first: false,
                split: None,
            };
            let score = |c: &[u16]| {
                (lo..=hi)
                    .enumerate()
                    .map(|(i, o)| (f.value(s.eval(f.from_ord(o), c)) - targets[i][0]).abs())
                    .fold(0.0, f64::max)
            };
            let mut minimum = f64::INFINITY;
            let Span(fl, fh) = f.finite();
            for i in fl..=fh {
                for j in fl..=fh {
                    minimum = minimum.min(score(&[f.from_ord(i), f.from_ord(j)]));
                }
            }
            let (best, done, _) = p.optimize(
                &[f.half(), f.half()],
                65536,
                2,
                Instant::now() + Duration::from_secs(10),
            );
            assert!(done, "failed to prove global optimality on [{lo}, {hi}]");
            assert_eq!(score(&best), minimum);
        }
    }
}

#[test]
fn monotone_signed_general_domain_matches_brute_force() {
    let f = E4M3;
    let lo = f.to_ord(f.one() | f.sign);
    let hi = f.to_ord(f.one());
    let s = Schedule {
        f,
        shape: Shape::General,
        tree: Tree::Horner,
        clamp: f.limit - 1,
    };
    let targets: Vec<[f64; 2]> = (lo..=hi)
        .map(|o| {
            let x = f.value(f.from_ord(o));
            [1.0 / (1.0 + (-x).exp()), 0.0]
        })
        .collect();
    let p = Problem {
        s,
        start: 0,
        ord_start: Some(lo),
        targets: targets.clone(),
        mono: true,
        fixed_first: false,
        split: None,
    };
    let check = |c: &[u16]| -> Option<f64> {
        let mut prev = f64::NEG_INFINITY;
        let mut worst = 0.0f64;
        for (i, o) in (lo..=hi).enumerate() {
            let y = f.value(s.eval(f.from_ord(o), c));
            if !y.is_finite() || y < prev {
                return None;
            }
            prev = y;
            worst = worst.max((y - targets[i][0]).abs());
        }
        Some(worst)
    };
    let mut minimum = f64::INFINITY;
    let Span(fl, fh) = f.finite();
    for i in fl..=fh {
        for j in fl..=fh {
            if let Some(e) = check(&[f.from_ord(i), f.from_ord(j)]) {
                minimum = minimum.min(e);
            }
        }
    }
    let (best, done, _) = p.optimize(
        &[f.half(), f.half()],
        65536,
        2,
        Instant::now() + Duration::from_secs(10),
    );
    assert!(done);
    assert_eq!(check(&best), Some(minimum));
}
