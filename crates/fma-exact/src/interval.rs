//! HC4 over a tree of FMAs. Each coefficient occurs once in the tree.
//! Bounds are inclusive ordinals. Infinity at an internal node cannot
//! produce a finite root, even through multiplication by zero.
use crate::float::{Format, Span};
use crate::schedule::Tree;

pub const MAX: usize = 7;
pub type Domain = [Span; MAX];
#[derive(Clone, Copy, Debug)]
pub struct Witness {
    pub u: u16,
    pub goals: [Span; 2],
}
#[derive(Clone, Copy)]
struct Node {
    a: usize,
    b: usize,
    u: u16,
} // out = RN(a + u*b)
#[derive(Clone)]
pub struct Graph {
    n: usize,
    ops: [Node; MAX],
    pub row: Witness,
}
impl Graph {
    pub fn new(f: Format, tree: Tree, n: usize, row: Witness) -> Self {
        let u = row.u;
        let mut ops = [Node { a: 0, b: 0, u }; MAX];
        match tree {
            Tree::Horner => {
                for (j, op) in ops.iter_mut().enumerate().take(n - 1) {
                    *op = Node {
                        a: n - 2 - j,
                        b: n - 1 + j,
                        u,
                    }
                }
            }
            Tree::Estrin => {
                let square = f.mul_rn(u, u);
                assert!(square < f.limit);
                ops[0] = Node { a: 0, b: 1, u };
                if n > 3 {
                    ops[1] = Node { a: 2, b: 3, u }
                }
                if n == 5 {
                    ops[2] = Node {
                        a: n + 1,
                        b: 4,
                        u: square,
                    }
                }
                ops[n - 2] = Node {
                    a: n,
                    b: if n == 3 { 2 } else { 2 * n - 3 },
                    u: square,
                };
            }
        }
        Self { n, ops, row }
    }
    // Intersect a disjunction with the current forward image before
    // taking the hull. At a singleton the disjunction is tested exactly.
    fn filter(&self, f: Format, d: &mut Domain, previous: &mut [Option<Strip>; MAX]) -> bool {
        let n = self.n;
        let mut v = [Span(0, 0); 2 * MAX];
        v[..n].copy_from_slice(&d[..n]);
        for (j, &Node { a, b, u }) in self.ops[..n - 1].iter().enumerate() {
            let x = v[a];
            let y = if u >= f.sign { v[b].reflected() } else { v[b] };
            let apply = |i, k| f.to_ord(f.fma_rn(f.mag(u), f.from_ord(i), f.from_ord(k)));
            let r = Span(apply(y.0, x.0), apply(y.1, x.1)).intersect(f.finite());
            if r.empty() {
                return false;
            }
            v[n + j] = r;
        }
        let root = 2 * n - 2;
        let [a, b] = self.row.goals.map(|g| g.intersect(v[root]));
        v[root] = if a.empty() {
            b
        } else if b.empty() {
            a
        } else {
            Span(a.0.min(b.0), a.1.max(b.1))
        };
        if v[root].empty() {
            return false;
        }
        for j in (0..n - 1).rev() {
            let Node { a, b, u } = self.ops[j];
            let r = v[n + j];
            let x = v[a];
            let y = if u >= f.sign { v[b].reflected() } else { v[b] };
            let apply = |i, k| f.to_ord(f.fma_rn(f.mag(u), f.from_ord(i), f.from_ord(k)));
            // Lower/upper supports are found with the other child at its
            // opposite endpoint. Searching only when the corner fails is key.
            let mut p = x;
            let mut q = y;
            if x.width() > 0 {
                p.0 = first(x, |k| apply(y.1, k) >= r.0);
                p.1 = last(x, |k| apply(y.0, k) <= r.1);
                if p.empty() {
                    return false;
                }
            }
            if y.width() > 0 {
                q.0 = first(y, |i| apply(i, p.1) >= r.0);
                q.1 = last(y, |i| apply(i, p.0) <= r.1);
                if q.empty() {
                    return false;
                }
            } else if p.width() == 0 && !r.contains(apply(q.0, p.0)) {
                return false;
            }
            if a < n && b < n && u < f.sign && p.width() > 0 && q.width() > 0 {
                let here = Strip::new(f, u, r);
                if let Some(prev) = previous[j]
                    && !pair(f, prev, here, &mut p, &mut q)
                {
                    return false;
                }
                previous[j] = Some(here);
            }
            v[a] = p;
            v[b] = if u >= f.sign { q.reflected() } else { q };
        }
        d[..n].copy_from_slice(&v[..n]);
        true
    }
}
#[inline]
pub(crate) fn first(Span(mut l, mut h): Span, test: impl Fn(i32) -> bool) -> i32 {
    if test(l) {
        return l;
    }
    l += 1;
    h += 1;
    while l < h {
        let m = (l + h) >> 1;
        if test(m) { h = m } else { l = m + 1 }
    }
    l
}
#[inline]
pub(crate) fn last(s: Span, test: impl Fn(i32) -> bool) -> i32 {
    -1 - first(s.reflected(), |x| test(-1 - x))
}
#[derive(Clone, Copy)]
pub(crate) struct Strip {
    x: f64,
    pub(crate) l: f64,
    pub(crate) h: f64,
}
impl Strip {
    pub(crate) fn new(f: Format, u: u16, r: Span) -> Self {
        let val = |k| f.value(f.from_ord(k));
        // Allow either midpoint tie and unbounded extreme cells, including
        // saturation. Adjacent midpoints are exactly representable in f64.
        Self {
            x: f.value(u),
            l: if r.0 == f.finite().0 {
                f64::NEG_INFINITY
            } else {
                0.5 * (val(r.0) + val(r.0 - 1))
            },
            h: if r.1 == f.finite().1 {
                f64::INFINITY
            } else {
                0.5 * (val(r.1) + val(r.1 + 1))
            },
        }
    }
}
/// Given two strips l <= a+x*b <= h, eliminate each variable in turn.
/// Products of native inputs and midpoints fit in 23 significant bits.
/// Round differences and quotients outwards, including the denominator.
fn pair(f: Format, mut p: Strip, mut q: Strip, a: &mut Span, b: &mut Span) -> bool {
    if p.x > q.x {
        std::mem::swap(&mut p, &mut q)
    }
    let d = q.x - p.x;
    if d == 0. || ![p.l, p.h, q.l, q.h].iter().all(|x| x.is_finite()) {
        return true;
    }
    let trim = |s: &mut Span, l: f64, h: f64| {
        let lo = (l.next_down() / if l > 0. { d.next_up() } else { d.next_down() }).next_down();
        let hi = (h.next_up() / if h < 0. { d.next_up() } else { d.next_down() }).next_up();
        let value = |i| f.value(f.from_ord(i));
        s.0 = first(*s, |i| value(i) >= lo);
        if s.empty() {
            return false;
        }
        s.1 = last(*s, |i| value(i) <= hi);
        !s.empty()
    };
    trim(a, q.x * p.l - p.x * q.h, q.x * p.h - p.x * q.l) && trim(b, q.l - p.h, q.h - p.l)
}

pub fn contract(f: Format, rows: &[Graph], d: &mut Domain, passes: usize) -> bool {
    for _ in 0..passes {
        let before = *d;
        let mut previous = [None; MAX];
        for row in rows {
            if !row.filter(f, d, &mut previous) {
                return false;
            }
        }
        if before == *d {
            break;
        }
    }
    true
}
