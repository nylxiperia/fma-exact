//! Optional initial enclosure for poorly scaled programs. All numerical
//! approximations in the preconditioner are checked by interval residuals.
use crate::float::{E4M3, Format, Span};
use crate::interval::{Domain, Graph, MAX, Strip, first, last};
use crate::schedule::Tree;

#[derive(Clone, Copy, Default)]
struct I(f64, f64);
impl I {
    fn x(a: f64) -> Self {
        Self(a, a)
    }
    fn add(self, b: Self) -> Self {
        Self((self.0 + b.0).next_down(), (self.1 + b.1).next_up())
    }
    fn mul(self, b: Self) -> Self {
        let a = self.0 * b.0;
        let c = self.1 * b.0;
        let d = self.0 * b.1;
        let e = self.1 * b.1;
        Self(
            a.min(c).min(d).min(e).next_down(),
            a.max(c).max(d).max(e).next_up(),
        )
    }
    fn abs(self) -> f64 {
        self.0.abs().max(self.1.abs())
    }
    fn mid(self) -> f64 {
        (self.0 + self.1) * 0.5
    }
}

type Matrix = [[I; MAX + 1]; MAX];

/// A rounded intermediate q and its unrounded input z obey
/// z = q*t + delta, |t-1| <= 2^(-p), |delta| <= minsub/2.
/// The forward relation q = z*t' + delta' has the same bounds.
/// There is no analogous relative guarantee for saturated E4M3.
fn equation(f: Format, tree: Tree, n: usize, row: &Graph) -> Option<[I; MAX + 1]> {
    let u = row.row.u;
    let [a, b] = row.row.goals;
    let goal = if a.empty() {
        b
    } else if b.empty() {
        a
    } else {
        Span(a.0.min(b.0), a.1.max(b.1))
    };
    if goal.empty() {
        return None;
    }
    let cell = Strip::new(f, u, goal);
    if !(cell.l.is_finite() && cell.h.is_finite()) {
        return None;
    }
    let eps = 1. / (2u32 << f.frac) as f64;
    let factor = I(1. - eps, 1. + eps);
    let half = f.value(1) * 0.5;
    let delta = I(-half, half);
    let x = I::x(f.value(u));
    let mut r = [I::default(); MAX + 1];
    r[MAX] = I(cell.l, cell.h);
    // Propagate the root cell backwards, avoiding division by u by
    // carrying the cumulative power on the innermost expression.
    match tree {
        Tree::Horner => {
            let mut power = I::x(1.);
            for j in 0..n - 2 {
                r[j] = power;
                power = power.mul(x);
                for v in &mut r[..=j] {
                    *v = v.mul(factor)
                }
                r[MAX] = r[MAX].mul(factor).add(power.mul(delta));
            }
            r[n - 2] = power;
            r[n - 1] = power.mul(x);
        }
        Tree::Estrin => {
            let u2 = I::x(f.value(f.mul_rn(u, u)));
            r[0] = factor;
            r[1] = factor.mul(x);
            r[MAX] = r[MAX].add(delta);
            if n >= 4 {
                for v in &mut r[..2] {
                    *v = v.mul(factor)
                }
                r[MAX] = r[MAX].mul(factor).add(u2.mul(delta));
                if n == 5 {
                    for v in &mut r[..2] {
                        *v = v.mul(factor)
                    }
                    r[MAX] = r[MAX].mul(factor).add(u2.mul(delta));
                    r[4] = u2.mul(u2).mul(factor);
                }
                r[3] = u2.mul(x);
            }
            r[2] = u2;
        }
    }
    Some(r)
}

// The midpoints only choose a useful real matrix P. P can be arbitrary,
// even singular: the proof uses c = P*b + (Id-P*A)*c, never P*A = Id.
fn precondition(a: Matrix, n: usize) -> Option<Matrix> {
    let mut m = [[0.; 2 * MAX]; MAX];
    for i in 0..n {
        for j in 0..n {
            m[i][j] = a[i][j].mid()
        }
        m[i][n + i] = 1.;
    }
    for j in 0..n {
        let k = (j..n).max_by(|&i, &l| m[i][j].abs().total_cmp(&m[l][j].abs()))?;
        m.swap(k, j);
        let p = m[j][j];
        if p.abs() < 1e-20 {
            return None;
        }
        for x in &mut m[j] {
            *x /= p
        }
        let pivot = m[j];
        for (i, r) in m.iter_mut().enumerate().take(n) {
            if i == j {
                continue;
            }
            let v = r[j];
            for (x, y) in r.iter_mut().zip(pivot) {
                *x -= v * y
            }
        }
    }
    let mut res = Matrix::default();
    for i in 0..n {
        for j in 0..=MAX {
            let mut s = I::default();
            for (k, row) in a.iter().enumerate().take(n) {
                s = s.add(row[j].mul(I::x(m[i][n + k])));
            }
            if j == i {
                s = s.add(I::x(-1.))
            }
            if j != MAX {
                s = I(-s.1, -s.0)
            }
            if !s.abs().is_finite() {
                return None;
            }
            res[i][j] = s;
        }
    }
    Some(res)
}

pub(crate) fn tighten(f: Format, tree: Tree, n: usize, rows: &[Graph], d: &mut Domain) -> bool {
    if f == E4M3 || !(3..=5).contains(&n) || rows.len() < n {
        return true;
    }
    let value = |i| f.value(f.from_ord(i));
    let mut a = Matrix::default();
    let x = |g: &Graph| f.value(g.row.u);
    let lo = rows.iter().map(x).fold(f64::INFINITY, f64::min);
    let hi = rows.iter().map(x).fold(f64::NEG_INFINITY, f64::max);
    for (i, row) in a.iter_mut().enumerate().take(n) {
        let t =
            lo + (hi - lo) * (1. - (std::f64::consts::PI * i as f64 / (n - 1) as f64).cos()) * 0.5;
        let g = rows
            .iter()
            .min_by(|a, b| (x(a) - t).abs().total_cmp(&(x(b) - t).abs()))
            .unwrap();
        let Some(eq) = equation(f, tree, n, g) else {
            return true;
        };
        *row = eq;
    }
    let Some(res) = precondition(a, n) else {
        return true;
    };
    let cap = d.map(|s| value(s.0).abs().max(value(s.1).abs()));
    let mut v = [1e-20; MAX];
    // Search for a verified supersolution. If some |c_i|/v_i > 1,
    // take its largest ratio. It cannot be a capped component, and the
    // strict residual bound would make that ratio smaller than itself.
    for _ in 0..32 {
        let mut next = v;
        let mut ok = true;
        for i in 0..n {
            if v[i] >= cap[i] {
                continue;
            }
            let mut z = res[i][MAX].abs();
            for (&b, &w) in res[i][..n].iter().zip(&v) {
                z = (z + (b.abs() * w).next_up()).next_up()
            }
            if z >= v[i] {
                next[i] = (1.2 * z).min(cap[i]);
                ok = false
            }
        }
        if ok {
            let mut bounds = d.map(|s| I(value(s.0), value(s.1)));
            for i in 0..n {
                bounds[i] = I(bounds[i].0.max(-v[i]), bounds[i].1.min(v[i]));
                if bounds[i].0 > bounds[i].1 {
                    return false;
                }
            }
            for _ in 0..5 {
                for i in 0..n {
                    let mut z = res[i][MAX];
                    for (&b, &w) in res[i][..n].iter().zip(&bounds) {
                        z = z.add(b.mul(w))
                    }
                    bounds[i] = I(bounds[i].0.max(z.0), bounds[i].1.min(z.1));
                    if bounds[i].0 > bounds[i].1 {
                        return false;
                    }
                }
            }
            for i in 0..n {
                d[i].0 = first(d[i], |o| value(o) >= bounds[i].0);
                if d[i].empty() {
                    return false;
                }
                d[i].1 = last(d[i], |o| value(o) <= bounds[i].1);
                if d[i].empty() {
                    return false;
                }
            }
            break;
        }
        v = next;
    }
    true
}
