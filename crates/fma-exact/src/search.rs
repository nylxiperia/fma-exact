//! Finite minimax search. Binary64 guides the search. The proof interface
//! accepts independent, inclusive output spans from the Arb driver.
use crate::float::Span;
use crate::interval::{Domain, Graph, MAX, Witness, contract};
use crate::schedule::{Schedule, Shape};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

pub struct Problem {
    pub s: Schedule,
    pub start: u16,
    /// Optional signed ordinal start for general asymmetric/negative domains
    /// (valid with `Shape::General` and `split == None`). When `Some(lo)`, row
    /// `i` corresponds to `f.from_ord(lo + i as i32)` in ascending numeric order.
    pub ord_start: Option<i32>,
    pub targets: Vec<[f64; 2]>,
    pub mono: bool,
    pub fixed_first: bool,
    /// Relative row index of the first input using the right tuple.
    pub split: Option<usize>,
}
pub type Goals = [Span; 2];
#[derive(Debug)]
pub enum Outcome {
    Sat(Vec<u16>),
    Unsat,
    Timeout,
}
impl Problem {
    // Arc consistency along both halves of a centered sigmoid schedule.
    // With u increasing, the positive output increases and the negative
    // one decreases in the same unknown H(u). Thus both lower supports
    // come from the previous lower endpoint (and conversely for upper).
    fn arcs(&self, g: &[Goals]) -> Option<Vec<Span>> {
        let f = self.s.f;
        let mut a = vec![f.finite(); g.len()];
        let start = f.half().saturating_sub(self.start) as usize;
        let end = g.len();
        for i in start..end {
            let u = self.start + i as u16;
            let mut r = self.row(i, g[i], 3).row.goals[0];
            if r.empty() {
                return None;
            }
            if i > start {
                let z = f.from_ord(a[i - 1].0);
                let v = f.value(self.s.finish(u - 1, z));
                let w = f.value(self.s.finish((u - 1) | f.sign, z));
                r.0 = crate::interval::first(r, |k| {
                    let y = f.from_ord(k);
                    f.value(self.s.finish(u, y)) >= v && f.value(self.s.finish(u | f.sign, y)) <= w
                });
            }
            if r.empty() {
                return None;
            }
            a[i] = r;
        }
        for i in (start..end - 1).rev() {
            let u = self.start + i as u16;
            let z = f.from_ord(a[i + 1].1);
            let v = f.value(self.s.finish(u + 1, z));
            let w = f.value(self.s.finish((u + 1) | f.sign, z));
            a[i].1 = crate::interval::last(a[i], |k| {
                let y = f.from_ord(k);
                f.value(self.s.finish(u, y)) <= v && f.value(self.s.finish(u | f.sign, y)) >= w
            });
            if a[i].empty() {
                return None;
            }
        }
        Some(a)
    }
    fn at(&self, i: usize) -> Schedule {
        if self.s.shape == Shape::Offset && self.split.is_some_and(|j| i < j) {
            Schedule {
                shape: Shape::Centered,
                ..self.s
            }
        } else {
            self.s
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        let f = self.s.f;
        if self.targets.is_empty() {
            return Err("domain must contain at least one encoding".into());
        }
        let both = self.both();
        for (i, &[pos, neg]) in self.targets.iter().enumerate() {
            if !pos.is_finite() || (both && !neg.is_finite()) {
                return Err(format!("non-finite target at row {i}"));
            }
        }
        if let Some(lo) = self.ord_start {
            if self.s.shape != Shape::General {
                return Err("ord_start is only supported with Shape::General".into());
            }
            if self.split.is_some() {
                return Err("split search is not supported with ord_start".into());
            }
            let len_m1 = i32::try_from(self.targets.len() - 1)
                .map_err(|_| "domain length exceeds i32".to_string())?;
            let hi = lo
                .checked_add(len_m1)
                .ok_or_else(|| "ordinal range overflow".to_string())?;
            let Span(min_o, max_o) = f.finite();
            if lo < min_o || hi > max_o {
                return Err("ordinal range exceeds finite encodings".into());
            }
            if self.s.tree == crate::schedule::Tree::Estrin {
                for o in lo..=hi {
                    let u = f.from_ord(o);
                    if f.mul_rn(u, u) >= f.limit {
                        return Err("estrin tree requires x^2 to remain finite over the domain".into());
                    }
                }
            }
        } else {
            if self.start >= f.limit || self.s.clamp >= f.limit || self.start > self.s.clamp {
                return Err("invalid nonnegative encoding range [start, clamp]".into());
            }
            let expected = (self.s.clamp - self.start) as usize + 1;
            if self.targets.len() != expected {
                return Err("targets length must match clamp - start + 1".into());
            }
            if self.s.tree == crate::schedule::Tree::Estrin
                && f.mul_rn(self.s.clamp, self.s.clamp) >= f.limit
            {
                return Err("estrin tree requires x^2 to remain finite over the domain".into());
            }
        }
        if self.mono && !matches!(self.s.shape, Shape::Centered | Shape::Offset | Shape::General) {
            return Err(
                "monotone constraint is supported for Centered, Offset, and General shapes".into(),
            );
        }
        if let Some(j) = self.split {
            if j == 0 || j >= self.targets.len() {
                return Err("split index must satisfy 0 < split < targets.len()".into());
            }
            if !self.mono || !matches!(self.s.shape, Shape::Centered | Shape::Offset) {
                return Err("split search requires monotone Centered or Offset shape".into());
            }
            if self.s.tree != crate::schedule::Tree::Horner {
                return Err("split search requires Horner tree".into());
            }
            if self.fixed_first {
                return Err("fixed_first is not supported with two-piece split search".into());
            }
        }
        Ok(())
    }
    fn both(&self) -> bool {
        !matches!(self.s.shape, Shape::General | Shape::Exp2)
    }
    #[inline]
    pub fn input_at(&self, i: usize) -> u16 {
        match self.ord_start {
            Some(lo) => self.s.f.from_ord(lo + i as i32),
            None => self.start + i as u16,
        }
    }
    #[inline]
    fn coeffs_for<'a>(&self, c: &'a [u16], i: usize) -> &'a [u16] {
        if let Some(j) = self.split {
            let k = c.len() / 2;
            if i < j { &c[..k] } else { &c[k..] }
        } else {
            c
        }
    }
    fn score_at(&self, c: &[u16], i: usize) -> f64 {
        let c = self.coeffs_for(c, i);
        let u = self.input_at(i);
        let f = self.s.f;
        let y = self.s.polynomial(u, c);
        let err = |x, j| {
            let a = f.value(self.at(i).finish(x, y));
            if a.is_finite() {
                (a - self.targets[i][j as usize]).abs()
            } else {
                f64::INFINITY
            }
        };
        let e = err(u, 0);
        if self.both() {
            e.max(err(u | f.sign, 1))
        } else {
            e
        }
    }
    fn worst(&self, c: &[u16]) -> (f64, usize) {
        let mut w = (0., 0);
        for i in (0..self.targets.len()).rev() {
            let e = self.score_at(c, i);
            if e > w.0 {
                w = (e, i)
            }
        }
        w
    }
    fn witnesses(&self) -> Vec<usize> {
        let f = self.s.f;
        let x = |i: usize| f.value(self.input_at(i));
        let end = self.targets.len() - 1;
        let mut w = vec![];
        for k in [16, 0, 8, 3, 13, 5, 11, 1, 15, 7, 9, 2, 4, 6, 10, 12, 14] {
            let t =
                x(0) + (x(end) - x(0)) * (1. - (std::f64::consts::PI * k as f64 / 16.).cos()) * 0.5;
            let mut l = 0;
            let mut h = end;
            while l < h {
                let m = (l + h) / 2;
                if x(m) < t { l = m + 1 } else { h = m }
            }
            if !w.contains(&l) {
                w.push(l)
            }
        }
        w
    }
    fn goal(&self, i: usize, eps: f64) -> Goals {
        let f = self.s.f;
        self.targets[i].map(|t| {
            let lower = |upper: bool| {
                let Span(mut l, mut h) = f.finite();
                h += 1;
                while l < h {
                    let m = (l + h) >> 1;
                    let diff = f.value(f.from_ord(m)) - t;
                    if if upper { diff < eps } else { diff <= -eps } {
                        l = m + 1
                    } else {
                        h = m
                    }
                }
                l
            };
            Span(lower(false), lower(true) - 1)
        })
    }
    fn row(&self, i: usize, g: Goals, n: usize) -> Graph {
        let f = self.s.f;
        let u = self.input_at(i);
        let mut goals = self.s.invert(u, g[0]);
        if self.both() {
            let other = self.s.invert(u | f.sign, g[1]);
            if matches!(self.s.shape, Shape::Odd | Shape::Tanh) {
                for j in 0..2 {
                    goals[j] = goals[j].intersect(other[j])
                }
            } else {
                goals[0] = goals[0].intersect(other[0])
            }
        }
        Graph::new(f, self.s.tree, n, Witness { u, goals })
    }
    fn counterexample(&self, c: &[u16], g: &[Goals]) -> Option<usize> {
        let f = self.s.f;
        let mut bad = None;
        let mut worst = 0;
        for (i, goal) in g.iter().enumerate().rev() {
            let u = self.input_at(i);
            let y = self.s.polynomial(u, c);
            for (j, r) in goal.iter().enumerate().take(1 + usize::from(self.both())) {
                let v = f.to_ord(self.s.finish(u | (j as u16 * f.sign), y));
                let d = (r.0 - v).max(v - r.1);
                if d > worst {
                    bad = Some(i);
                    worst = d
                }
            }
        }
        bad
    }
    fn monotone(&self, c: &[u16]) -> Result<(), MonoFail> {
        let f = self.s.f;
        let mut prev = [f64::INFINITY, f64::NEG_INFINITY];
        for i in (0..self.targets.len()).rev() {
            let u = self.input_at(i);
            let piece = self.coeffs_for(c, i);
            let sched = self.at(i);
            let y = sched.polynomial(u, piece);
            let v = [
                f.value(sched.finish(u, y)),
                if self.both() {
                    f.value(sched.finish(u | f.sign, y))
                } else {
                    f64::NEG_INFINITY
                },
            ];
            if !v[0].is_finite()
                || (self.both() && !v[1].is_finite())
                || v[0] > prev[0]
                || (self.both() && v[1] < prev[1])
            {
                return Err(if self.ord_start.is_some() || self.split.is_some() {
                    MonoFail::Join(u)
                } else {
                    MonoFail::Adj(u + 1)
                });
            }
            prev = v;
        }
        if self.both() && prev[1] > prev[0] {
            return Err(MonoFail::Join(self.start));
        }
        Ok(())
    }
    /// Multi-start coordinate and two-coordinate descent. Every accepted
    /// improvement is checked over the entire domain, adding worst points.
    pub fn seed(&self, seeds: &[Vec<u16>], deadline: Instant) -> Vec<u16> {
        if let Err(msg) = self.validate() {
            panic!("invalid Problem: {msg}");
        }
        let f = self.s.f;
        let mut w = self.witnesses();
        let mut best = vec![];
        let mut err = f64::INFINITY;
        for seed in seeds {
            let (e, i) = self.worst(seed);
            w.insert(0, i);
            if e < err && (!self.mono || self.monotone(seed).is_ok()) {
                err = e;
                best = seed.clone()
            }
        }
        for seed in seeds {
            let mut cur = seed.clone();
            let mut cost = self.worst(seed).0;
            if self.mono && self.monotone(seed).is_err() {
                cost = f64::INFINITY
            }
            let n = cur.len();
            for step in [16, 8, 4, 2, 1, 1] {
                for a in usize::from(self.fixed_first)..n {
                    for b in a..n {
                        if Instant::now() >= deadline {
                            return best;
                        }
                        let mut candidate = cur.clone();
                        for i in -3..=3 {
                            for j in -3..=3 {
                                if (a == b && j != 0)
                                    || (a != b && (i == 0 || j == 0))
                                    || (i == 0 && j == 0)
                                {
                                    continue;
                                }
                                let mut c = cur.clone();
                                let clamp =
                                    |v: i32| f.from_ord(v.clamp(f.finite().0, f.finite().1));
                                c[a] = clamp(f.to_ord(c[a]) + i * step);
                                c[b] = clamp(f.to_ord(c[b]) + j * step);
                                if w.iter().any(|&k| self.score_at(&c, k) >= cost) {
                                    continue;
                                }
                                if self.mono && self.monotone(&c).is_err() {
                                    continue;
                                }
                                let (e, k) = self.worst(&c);
                                if !w.contains(&k) {
                                    w.insert(0, k)
                                }
                                if e < cost {
                                    cost = e;
                                    candidate = c
                                }
                            }
                        }
                        cur = candidate;
                        if cost < err {
                            err = cost;
                            best = cur.clone()
                        }
                    }
                }
            }
        }
        best
    }
    pub fn optimize(
        &self,
        seed: &[u16],
        radius: i32,
        threads: usize,
        deadline: Instant,
    ) -> (Vec<u16>, bool, u64) {
        if let Err(msg) = self.validate() {
            panic!("invalid Problem: {msg}");
        }
        let (seed_err, index) = self.worst(seed);
        let seed_ok = seed_err.is_finite() && (!self.mono || self.monotone(seed).is_ok());
        let mut best = if seed_ok { seed.to_vec() } else { Vec::new() };
        let mut nodes = 0;
        let mut w = self.witnesses();
        let mut hi = if seed_ok { seed_err } else { f64::INFINITY };
        if !w.contains(&index) {
            w.insert(0, index)
        }
        let mut lo = 0.;
        // Feasibility bisection avoids walking down one output ULP at a time.
        loop {
            if Instant::now() >= deadline {
                return (best, false, nodes);
            }
            let eps = if hi.is_finite() && hi - lo > hi * 0.015 && self.mono {
                (lo + hi) * 0.5
            } else {
                hi
            };
            let mut g = Vec::new();
            if self.mono || !eps.is_finite() {
                g = (0..self.targets.len()).map(|i| self.goal(i, eps)).collect()
            }
            match self.decide(seed, radius, threads, deadline, &mut w, &mut nodes, &g, eps) {
                Outcome::Timeout => return (best, false, nodes),
                Outcome::Unsat => {
                    if eps == hi {
                        return (best, true, nodes);
                    } else {
                        lo = eps
                    }
                }
                Outcome::Sat(c) => {
                    hi = self.worst(&c).0;
                    best = c
                }
            }
        }
    }
    pub fn prove(
        &self,
        center: &[u16],
        radius: i32,
        threads: usize,
        deadline: Instant,
        g: &[Goals],
    ) -> (Outcome, u64) {
        if let Err(msg) = self.validate() {
            panic!("invalid Problem: {msg}");
        }
        let mut nodes = 0;
        let mut w = self.witnesses();
        // Start with the incumbent's failing point. Omitting this
        // witness can leave entire nearly-flat coefficient ranges open.
        if !self.mono && center.len() >= 4 {
            // In each band add the points grazing the lower and upper
            // boundaries. This is only a scheduling heuristic.
            let f = self.s.f;
            let x0 = f.value(self.input_at(0));
            let x1 = f.value(self.input_at(g.len() - 1));
            let scale = if x1 > x0 { 8. / (x1 - x0) } else { 0. };
            let mut bands = [(f64::INFINITY, 0usize); 16];
            for (i, goal) in g.iter().enumerate() {
                if goal[0].empty() {
                    return (Outcome::Unsat, 0);
                }
                let u = self.input_at(i);
                let b = 2 * (((f.value(u) - x0) * scale) as usize).min(7);
                let y = f.value(self.s.eval(u, center));
                let margins = [
                    y - f.value(f.from_ord(goal[0].0)),
                    f.value(f.from_ord(goal[0].1)) - y,
                ];
                for j in 0..2 {
                    if margins[j] < bands[b + j].0 {
                        bands[b + j] = (margins[j], i)
                    }
                }
            }
            for (_, i) in bands {
                if !w.contains(&i) {
                    w.push(i)
                }
            }
        }
        if self.split.is_none()
            && let Some(i) = self.counterexample(center, g)
            && !w.contains(&i)
        {
            w.insert(0, i);
        }
        let out = self.decide(center, radius, threads, deadline, &mut w, &mut nodes, g, 0.);
        (out, nodes)
    }
    /// Feasibility is monotone in the permitted junction value on
    /// each side, in opposite directions. Search the ord of H(s-).
    /// A left SAT witness allows the right problem to use its actual
    /// (potentially lower) threshold. A right UNSAT then rules out
    /// this threshold and all higher ones, even across rounding ties.
    #[allow(clippy::too_many_arguments)]
    fn junction(
        &self,
        j: usize,
        center: &[u16],
        radius: i32,
        threads: usize,
        end: Instant,
        nodes: &mut u64,
        g: &[Goals],
    ) -> Outcome {
        let f = self.s.f;
        let u = self.start + j as u16 - 1;
        let left = Problem {
            s: Schedule {
                clamp: u,
                ..self.at(0)
            },
            start: self.start,
            ord_start: None,
            targets: self.targets[..j].to_vec(),
            mono: true,
            fixed_first: false,
            split: None,
        };
        let right = Problem {
            s: self.s,
            start: u + 1,
            ord_start: None,
            targets: self.targets[j..].to_vec(),
            mono: true,
            fixed_first: false,
            split: None,
        };
        let mut a = left.witnesses();
        let mut b = right.witnesses();
        let arc = if self.s.shape == Shape::Offset {
            let Some(mut ranges) = left.arcs(&g[..j]) else {
                return Outcome::Unsat;
            };
            ranges.resize(g.len(), f.finite());
            ranges
        } else {
            let Some(ranges) = self.arcs(g) else {
                return Outcome::Unsat;
            };
            ranges
        };
        let k = center.len() / 2;
        let mut goals = g.to_vec();
        // Globally necessary ranges, including the arc crossing the split.
        for (i, r) in arc.iter().enumerate() {
            if *r == f.finite() {
                continue;
            }
            let x = self.start + i as u16;
            let y = |v, x| f.to_ord(self.at(i).finish(x, f.from_ord(v)));
            goals[i][0] = goals[i][0].intersect(Span(y(r.0, x), y(r.1, x)));
            goals[i][1] = goals[i][1].intersect(Span(y(r.1, x | f.sign), y(r.0, x | f.sign)));
        }
        let mut l = arc[j - 1].0;
        let mut h = arc[j - 1].1;
        let bounds = [goals[j - 1], goals[j]];
        while l <= h {
            let mid = (l + h) >> 1;
            let v = |x, z| f.to_ord(left.s.finish(x, f.from_ord(z)));
            goals[j - 1] = bounds[0];
            goals[j - 1][0].1 = goals[j - 1][0]
                .1
                .min(if v(u, mid) == -1 { 0 } else { v(u, mid) });
            goals[j - 1][1].0 = goals[j - 1][1].0.max(if v(u | f.sign, mid) == 0 {
                -1
            } else {
                v(u | f.sign, mid)
            });
            let mut c = match left.decide(
                &center[..k],
                radius,
                threads,
                end,
                &mut a,
                nodes,
                &goals[..j],
                0.,
            ) {
                Outcome::Timeout => return Outcome::Timeout,
                Outcome::Unsat => {
                    l = mid + 1;
                    continue;
                }
                Outcome::Sat(c) => c,
            };
            let actual = f.to_ord(self.s.polynomial(u, &c));
            let z = actual.min(mid);
            goals[j] = bounds[1];
            let low = v(u, z);
            let high = v(u | f.sign, z);
            goals[j][0].0 = goals[j][0].0.max(if low == 0 { -1 } else { low });
            goals[j][1].1 = goals[j][1].1.min(if high == -1 { 0 } else { high });
            match right.decide(
                &center[k..],
                radius,
                threads,
                end,
                &mut b,
                nodes,
                &goals[j..],
                0.,
            ) {
                Outcome::Timeout => return Outcome::Timeout,
                Outcome::Unsat => h = z - 1,
                Outcome::Sat(d) => {
                    c.extend(d);
                    return Outcome::Sat(c);
                }
            }
        }
        Outcome::Unsat
    }
    #[allow(clippy::too_many_arguments)]
    fn decide(
        &self,
        center: &[u16],
        radius: i32,
        threads: usize,
        end: Instant,
        w: &mut Vec<usize>,
        nodes: &mut u64,
        g: &[Goals],
        eps: f64,
    ) -> Outcome {
        if let Some(j) = self.split {
            return self.junction(j, center, radius, threads, end, nodes, g);
        }
        let n = center.len();
        let f = self.s.f;
        let mut d = [f.finite(); MAX];
        for (j, &v) in center.iter().enumerate() {
            let a = f.to_ord(v);
            let r = if self.fixed_first && j == 0 {
                0
            } else {
                radius
            };
            d[j] = d[j].intersect(Span(a - r, a + r));
        }
        let arc = if self.mono && self.both() {
            let Some(a) = self.arcs(g) else {
                return Outcome::Unsat;
            };
            Some(a)
        } else {
            None
        };
        let mut rows: Vec<_> = w
            .iter()
            .map(|&i| {
                self.row(
                    i,
                    if g.is_empty() {
                        self.goal(i, eps)
                    } else {
                        g[i]
                    },
                    n,
                )
            })
            .collect();
        loop {
            if let Some(a) = &arc {
                for (row, &i) in rows.iter_mut().zip(w.iter()) {
                    row.row.goals[0] = row.row.goals[0].intersect(a[i]);
                }
            }
            let stop = AtomicBool::new(false);
            if !contract(f, &rows, &mut d, 2)
                || !crate::linear::tighten(f, self.s.tree, n, &rows, &mut d)
            {
                return Outcome::Unsat;
            }
            let context = Context {
                p: self,
                rows: &rows,
                n,
                end,
                stop: &stop,
                center,
            };
            let mut queue = std::collections::VecDeque::from([d]);
            let mut tasks = vec![];
            let chunks = if n >= 5 && radius > 256 { 16 } else { 4 };
            while queue.len() + tasks.len() < threads * chunks {
                let Some(mut a) = queue.pop_front() else {
                    break;
                };
                if Instant::now() >= end {
                    return Outcome::Timeout;
                }
                *nodes += 1;
                if !contract(f, &rows, &mut a, 2) {
                    continue;
                }
                if let Some(children) = context.split(a) {
                    queue.extend(children)
                } else {
                    tasks.push(a)
                }
            }
            tasks.extend(queue);
            tasks.sort_unstable_by_key(|a| {
                center
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        let x = f.to_ord(v);
                        (x - x.clamp(a[i].0, a[i].1)).unsigned_abs()
                    })
                    .sum::<u32>()
            });
            if tasks.is_empty() {
                return Outcome::Unsat;
            }
            let idx = AtomicUsize::new(0);
            let result = std::thread::scope(|scope| {
                let mut handles = vec![];
                for _ in 0..threads.min(tasks.len()) {
                    handles.push(scope.spawn(|| {
                        let mut worker = Worker {
                            ctx: &context,
                            nodes: 0,
                            cuts: vec![],
                        };
                        while let Some(&a) = tasks.get(idx.fetch_add(1, Relaxed)) {
                            if let Some(c) = worker.dfs(a) {
                                stop.store(true, Relaxed);
                                return (Some(c), worker.nodes);
                            }
                            if stop.load(Relaxed) || Instant::now() >= end {
                                break;
                            }
                        }
                        (None, worker.nodes)
                    }))
                }
                let mut result = None;
                for h in handles {
                    let (c, count) = h.join().unwrap();
                    *nodes += count;
                    result = result.or(c)
                }
                result
            });
            let Some(c) = result else {
                return if Instant::now() >= end {
                    Outcome::Timeout
                } else {
                    Outcome::Unsat
                };
            };
            let bad = if g.is_empty() {
                let (e, i) = self.worst(&c);
                (e >= eps).then_some(i)
            } else {
                self.counterexample(&c, g)
            };
            if let Some(i) = bad {
                assert!(!w.contains(&i), "active witness failed");
                w.insert(0, i);
                rows.insert(
                    0,
                    self.row(
                        i,
                        if g.is_empty() {
                            self.goal(i, eps)
                        } else {
                            g[i]
                        },
                        n,
                    ),
                );
            } else {
                return Outcome::Sat(c);
            }
        }
    }
}

struct Context<'a> {
    p: &'a Problem,
    rows: &'a [Graph],
    n: usize,
    end: Instant,
    stop: &'a AtomicBool,
    center: &'a [u16],
}
impl Context<'_> {
    fn split(&self, d: Domain) -> Option<[Domain; 2]> {
        let f = self.p.s.f;
        // Peel the outer coefficients first. The last one is solved by
        // intersected inverse images, never by splitting its encoding space.
        // An interval spanning thousands of subnormal encodings can be
        // negligible numerically. Defer it while a larger term remains.
        let free = 0..self.n - 1;
        let tiny = |i: usize| {
            let r = d[i];
            r.width() > 24
                && f.value(f.from_ord(r.0))
                    .abs()
                    .max(f.value(f.from_ord(r.1)).abs())
                    < 0.003
        };
        let j = free
            .clone()
            .find(|&i| d[i].width() > 0 && !tiny(i))
            .or_else(|| free.rev().find(|&i| d[i].width() > 0))?;
        let Span(l, h) = d[j];
        let m = (l + h) >> 1;
        let mut halves = [d, d];
        halves[0][j].1 = m;
        halves[1][j].0 = m + 1;
        if f.to_ord(self.center[j]) > m {
            halves.swap(0, 1)
        }
        Some(halves)
    }
}
struct Worker<'a> {
    ctx: &'a Context<'a>,
    nodes: u64,
    cuts: Vec<u16>,
}
impl Worker<'_> {
    fn dfs(&mut self, mut d: Domain) -> Option<Vec<u16>> {
        self.nodes += 1;
        if self.ctx.stop.load(Relaxed) || Instant::now() >= self.ctx.end {
            return None;
        }
        let f = self.ctx.p.s.f;
        if !contract(f, self.ctx.rows, &mut d, 2) {
            return None;
        }
        if let Some([a, b]) = self.ctx.split(d) {
            if self.ctx.p.mono
                && d[0].width() == 0
                && d[1].width() > 64
                && d[2].width() < 1500
                && [d[1].0, d[1].1]
                    .iter()
                    .all(|&o| f.value(f.from_ord(o)).abs() < 1e-5)
                && !self.relaxed_pairs(d)
            {
                return None;
            }
            return self.dfs(a).or_else(|| self.dfs(b));
        }
        if !contract(f, self.ctx.rows, &mut d, 1) {
            return None;
        }
        self.leaf(d)
    }
    // Relax a whole near-zero range of the middle coefficient at
    // adjacent inputs independently. Both branches of the wrapper
    // improve in the same direction with respect to this coefficient.
    fn relaxed_pairs(&self, d: Domain) -> bool {
        let s = self.ctx.p.s;
        let f = s.f;
        if self.ctx.n != 3 || s.tree != crate::schedule::Tree::Horner || !self.ctx.p.both() {
            return true;
        }
        'next: for i in d[2].0..=d[2].1 {
            let a = [f.from_ord(d[0].0), f.from_ord(d[1].0), f.from_ord(i)];
            let b = [a[0], f.from_ord(d[1].1), a[2]];
            for u in (self.ctx.p.start.max(f.half()) + 1..=s.clamp).rev() {
                if f.value(s.eval(u - 1, &a)) > f.value(s.eval(u, &b))
                    || f.value(s.eval((u - 1) | f.sign, &a)) < f.value(s.eval(u | f.sign, &b))
                {
                    continue 'next;
                }
            }
            return true;
        }
        false
    }
    fn leaf(&mut self, d: Domain) -> Option<Vec<u16>> {
        let s = self.ctx.p.s;
        let f = s.f;
        let k = self.ctx.n - 1;
        let mut buf = d.map(|r| f.from_ord(r.0));
        let c = &mut buf[..=k];
        let mut t = d[k].0;
        // With other coefficients fixed all intermediate results along the
        // leading-coefficient path increase with t (nonnegative inputs).
        'candidate: while t <= d[k].1 {
            if self.ctx.stop.load(Relaxed) || Instant::now() >= self.ctx.end {
                return None;
            }
            c[k] = f.from_ord(t);
            if matches!(s.shape, Shape::Odd | Shape::Tanh) {
                for row in self.ctx.rows {
                    let y = f.to_ord(s.polynomial(row.row.u, c));
                    let [pos, neg] = row.row.goals;
                    if !pos.contains(y) && !neg.contains(y) {
                        if pos.empty() || y > pos.1 {
                            return None;
                        }
                        t = f
                            .preimage(pos, |v| {
                                let mut b = buf_copy(c);
                                b[k] = v;
                                s.polynomial(row.row.u, &b[..=k])
                            })
                            .0
                            .max(t + 1);
                        continue 'candidate;
                    }
                }
            }
            if self.ctx.p.mono {
                let fail = self
                    .cuts
                    .iter()
                    .copied()
                    .find(|&u| inverted(s, c, u))
                    .map(MonoFail::Adj)
                    .or_else(|| self.ctx.p.monotone(c).err());
                if let Some(reason) = fail {
                    match reason {
                        MonoFail::Join(_) => {
                            t += 1;
                            continue;
                        }
                        MonoFail::Adj(u) => {
                            if !self.cuts.contains(&u) {
                                self.cuts.push(u)
                            }
                            // The lower input can only move farther in the offending direction.
                            // Jump over the whole plateau at the higher input.
                            let y = s.polynomial(u, c);
                            let mut l = t;
                            let mut h = d[k].1;
                            while l < h {
                                let m = (l + h + 1) >> 1;
                                c[k] = f.from_ord(m);
                                if s.polynomial(u, c) == y {
                                    l = m
                                } else {
                                    h = m - 1
                                }
                            }
                            t = l + 1;
                            continue;
                        }
                    }
                }
            }
            return Some(c.to_vec());
        }
        None
    }
}
#[derive(Clone, Copy, PartialEq)]
enum MonoFail {
    Adj(u16),
    Join(u16),
}
fn buf_copy(c: &[u16]) -> [u16; MAX] {
    let mut b = [0; MAX];
    b[..c.len()].copy_from_slice(c);
    b
}
fn inverted(s: Schedule, c: &[u16], u: u16) -> bool {
    let f = s.f;
    f.value(s.eval(u - 1, c)) > f.value(s.eval(u, c))
        || (s.shape != Shape::General
            && f.value(s.eval((u - 1) | f.sign, c)) < f.value(s.eval(u | f.sign, c)))
}
