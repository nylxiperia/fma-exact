//! Preorder refutations. No range reduction is implicit in the stream.
//! A split writes its coefficient number and i16 ordinal. 0x80 and 0x81
//! carry respectively one or two raw input encodings (little-endian).
use crate::float::{Format, Span};
use crate::schedule::{Schedule, Shape, Tree};
use crate::search::Goals;

type Box4 = [Span; 4];

struct Builder<'a> {
    s: Schedule,
    g: &'a [Goals],
    start: u16,
    n: usize,
    mono: bool,
    base: u8,
    hot: Vec<u16>,
    pairs: Vec<u16>,
    bytes: &'a mut Vec<u8>,
    weights: [f64; 4],
}

// Extend all operations by saturation at overflow. This monotone
// extension agrees with every admissible (finite-intermediate) program.
fn mad(f: Format, u: u16, b: u16, c: u16) -> u16 {
    let y = f.fma_rn(u, b, c);
    if f.mag(y) == f.limit { y - 1 } else { y }
}
fn remember(list: &mut Vec<u16>, x: u16) {
    if let Some(i) = list.iter().position(|&v| v == x) {
        list.swap(0, i)
    } else {
        list.insert(0, x);
        list.truncate(24)
    }
}
impl Builder<'_> {
    fn raw(&self, u: u16, c: &[u16; 4]) -> u16 {
        let f = self.s.f;
        let m = |a, b| mad(f, u, a, b);
        let y = if self.s.tree == Tree::Estrin {
            let h = if self.n == 4 { m(c[3], c[2]) } else { c[2] };
            mad(f, f.mul_rn(u, u), h, m(c[1], c[0]))
        } else {
            match self.n {
                2 => m(c[1], c[0]),
                3 => m(m(c[2], c[1]), c[0]),
                4 => m(m(m(c[3], c[2]), c[1]), c[0]),
                _ => unreachable!(),
            }
        };
        match self.s.shape {
            Shape::Tanh => m(y, 0),
            Shape::Exp2 => m(y, f.one()),
            _ => y,
        }
    }
    fn fail(&self, u: u16, lo: &[u16; 4], hi: &[u16; 4]) -> Option<u16> {
        let f = self.s.f;
        let a = self.raw(u, lo);
        let b = self.raw(u, hi);
        let g = self.g[(u - self.start) as usize];
        let out = |l, h, r: Span| f.to_ord(l) > r.1 || f.to_ord(h) < r.0;
        match self.s.shape {
            Shape::Centered | Shape::Offset => {
                let x = if self.s.shape == Shape::Offset {
                    f.one()
                } else {
                    u
                };
                let wrap = |x, y| mad(f, x, y, f.half());
                if out(wrap(x | f.sign, b), wrap(x | f.sign, a), g[1]) {
                    return Some(u | f.sign);
                }
                out(wrap(x, a), wrap(x, b), g[0]).then_some(u)
            }
            Shape::Tanh => {
                let l = if a >= f.sign && b < f.sign {
                    0
                } else {
                    f.mag(a).min(f.mag(b))
                };
                out(l.min(f.one()), f.mag(a).max(f.mag(b)).min(f.one()), g[0]).then_some(u)
            }
            _ => out(a, b, g[0]).then_some(u),
        }
    }
    fn conflict(&self, u: u16, lo: &[u16; 4], hi: &[u16; 4]) -> Option<(u16, u16)> {
        let f = self.s.f;
        let a = self.raw(u - 1, lo);
        let b = self.raw(u, hi);
        let val = |x, y| f.value(self.s.finish(x, y));
        if self.s.shape != Shape::General && val(u | f.sign, b) > val((u - 1) | f.sign, a) {
            return Some((u | f.sign, (u - 1) | f.sign));
        }
        (val(u - 1, a) > val(u, b)).then_some((u - 1, u))
    }
    fn leaf(&mut self, u: u16, x: u16) {
        remember(&mut self.hot, u);
        self.bytes.push(128);
        self.bytes.extend(x.to_le_bytes());
    }
    fn inverted(&mut self, u: u16, (x, y): (u16, u16)) {
        remember(&mut self.pairs, u);
        self.bytes.push(129);
        self.bytes.extend(x.to_le_bytes());
        self.bytes.extend(y.to_le_bytes());
    }
    fn visit(&mut self, d: Box4) -> Result<(), String> {
        let f = self.s.f;
        let lo = d.map(|r| f.from_ord(r.0));
        let hi = d.map(|r| f.from_ord(r.1));
        let mut width = 0.;
        let mut k = 0;
        for j in 0..self.n {
            if d[j].width() > 0 {
                let w = (f.value(hi[j]) - f.value(lo[j])) * self.weights[j];
                if w >= width {
                    k = j;
                    width = w
                }
            }
        }
        let fine = width < 0.01;
        if self.s.shape == Shape::General
            && self.start == 0
            && let Some(x) = self.fail(0, &lo, &hi)
        {
            self.leaf(0, x);
            return Ok(());
        }
        for &u in self.hot.iter().take(if fine { 16 } else { 6 }) {
            if let Some(x) = self.fail(u, &lo, &hi) {
                self.leaf(u, x);
                return Ok(());
            }
        }
        if self.mono && fine {
            for &u in &self.pairs {
                if let Some(pair) = self.conflict(u, &lo, &hi) {
                    self.inverted(u, pair);
                    return Ok(());
                }
            }
        }
        let Span(l, h) = d[k];
        let fixed = l == h;
        if self.mono && (fixed || width < 0.0004) {
            for u in (self.start.max(f.half()) + 1..=self.s.clamp).rev() {
                if let Some(pair) = self.conflict(u, &lo, &hi) {
                    self.inverted(u, pair);
                    return Ok(());
                }
            }
        }
        if fixed || (!self.mono && width < 0.00025) {
            for u in (self.start.max(f.one().saturating_sub(5 << f.frac))..=self.s.clamp).rev() {
                if let Some(x) = self.fail(u, &lo, &hi) {
                    self.leaf(u, x);
                    return Ok(());
                }
            }
        }
        if fixed {
            for u in (self.start..=self.s.clamp).rev() {
                if let Some(x) = self.fail(u, &lo, &hi) {
                    self.leaf(u, x);
                    return Ok(());
                }
                if self.mono
                    && u > self.start
                    && let Some(p) = self.conflict(u, &lo, &hi)
                {
                    self.inverted(u, p);
                    return Ok(());
                }
            }
            return Err(format!("certificate goal is feasible at {lo:?}"));
        }
        // Peel off a factor of four when a box spans many binades.
        // Ordinal bisection alone creates very wide cancellation boxes.
        let step = 2 << f.frac;
        let mid = if l < 0 && h >= 0 {
            -1
        } else if h - l > 2 * step {
            if l < 0 { l + step } else { h - step }
        } else {
            (l + h) >> 1
        };
        self.bytes.push(self.base + k as u8);
        self.bytes.extend((mid as i16).to_le_bytes());
        let mut a = d;
        a[k].1 = mid;
        self.visit(a)?;
        let mut b = d;
        b[k].0 = mid + 1;
        self.visit(b)
    }
}

pub fn try_export(
    s: Schedule,
    start: u16,
    g: &[Goals],
    n: usize,
    mono: bool,
    cut: Option<u16>,
) -> Result<Vec<u8>, String> {
    let f = s.f;
    if !matches!(
        s.shape,
        Shape::General | Shape::Exp2 | Shape::Centered | Shape::Offset | Shape::Tanh
    ) {
        return Err(format!("unsupported certificate shape {:?}", s.shape));
    }
    if !(2..=4).contains(&n) {
        return Err(format!("certificate export supports 2..=4 coefficients (got {n})"));
    }
    if s.tree == Tree::Estrin && !(3..=4).contains(&n) {
        return Err(format!(
            "Estrin certificate export supports 3..=4 coefficients (got {n})"
        ));
    }
    if start >= f.limit || s.clamp >= f.limit || start > s.clamp {
        return Err("invalid nonnegative encoding range [start, clamp]".into());
    }
    if g.len() != (s.clamp - start) as usize + 1 {
        return Err("goals length must match clamp - start + 1".into());
    }
    if s.tree == Tree::Estrin && f.mul_rn(s.clamp, s.clamp) >= f.limit {
        return Err("Estrin certificate requires x^2 to remain finite over the domain".into());
    }
    if mono && !matches!(s.shape, Shape::Centered | Shape::Offset) {
        return Err("monotone certificate export supports Centered and Offset shapes".into());
    }
    let Span(min_o, max_o) = f.finite();
    for (i, &[gp, gn]) in g.iter().enumerate() {
        for r in [gp, gn] {
            if !r.empty() && (r.0 < min_o || r.1 > max_o) {
                return Err(format!("goal span at row {i} exceeds finite ordinal range"));
            }
        }
    }
    if let Some(m) = cut
        && (s.shape != Shape::Offset || n != 3 || s.tree != Tree::Horner || m <= start || m >= s.clamp)
    {
        return Err("cut requires Offset Horner 3-coeff schedule with start < cut < clamp".into());
    }

    let mut bytes = vec![];
    let mut prove = |s: Schedule, start: u16, g: &[Goals], base| -> Result<usize, String> {
        let f = s.f;
        let x = f.value(s.clamp) * 0.8;
        let mut b = Builder {
            s,
            start,
            g,
            n: if cut.is_some() && s.shape == Shape::General {
                4
            } else {
                n
            },
            mono,
            base,
            bytes: &mut bytes,
            hot: vec![],
            pairs: vec![],
            weights: [1., x, x * x, x * x * x],
        };
        for i in [16, 0, 8, 4, 12, 2, 14, 6, 10, 1, 15, 3, 13, 5, 11, 7, 9] {
            let target = f.value(start) + (f.value(s.clamp) - f.value(start)) * i as f64 / 16.;
            let u = crate::interval::first(Span(start as i32, s.clamp as i32), |v| {
                f.value(v as u16) >= target
            })
            .min(s.clamp as i32) as u16;
            if !b.hot.contains(&u) {
                b.hot.push(u)
            }
        }
        b.visit([f.finite(); 4])?;
        Ok(b.bytes.len())
    };
    if let Some(m) = cut {
        // Ordinal zero denotes the signed split at x=0. A refutation on
        // x>=0 alone excludes every possible choice of its negative cubic.
        let signed_len = prove(
            Schedule {
                shape: Shape::General,
                ..s
            },
            start,
            g,
            0,
        )?;
        prove(s, m, &g[(m - start) as usize..], 3)?;
        prove(
            Schedule {
                shape: Shape::Centered,
                clamp: m,
                ..s
            },
            start,
            &g[..=(m - start) as usize],
            0,
        )?;
        bytes.splice(signed_len..signed_len, [6, m as u8, (m >> 8) as u8]);
        bytes.splice(0..0, [6, 0, 0]);
    } else {
        prove(s, start, g, 0)?;
    }
    Ok(bytes)
}

pub fn export(
    s: Schedule,
    start: u16,
    g: &[Goals],
    n: usize,
    mono: bool,
    cut: Option<u16>,
) -> Vec<u8> {
    try_export(s, start, g, n, mono, cut).unwrap_or_else(|e| panic!("{e}"))
}
