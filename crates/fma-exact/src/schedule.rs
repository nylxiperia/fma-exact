//! Coefficients are ordered from constant to leading term. The fixed
//! addition in centered and exp2 programs is implicit (except in the
//! full Estrin exp2 tree, where the caller pins c0 to one).
use crate::float::{Format, Span};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Centered,
    /// Centered quadratic in |x| with a free inner offset.
    Offset,
    Odd,
    Tanh,
    Even,
    TimesCentered,
    Exp2,
    General,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tree {
    Horner,
    Estrin,
}
#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    pub f: Format,
    pub shape: Shape,
    pub tree: Tree,
    pub clamp: u16,
}

impl Schedule {
    pub fn input(self, x: u16) -> u16 {
        match self.shape {
            Shape::General | Shape::Exp2 => x,
            _ => self.f.mag(x).min(self.clamp),
        }
    }
    pub fn polynomial(self, u: u16, c: &[u16]) -> u16 {
        let f = self.f;
        match self.tree {
            Tree::Horner => {
                let (&last, rest) = c.split_last().unwrap();
                rest.iter().rev().fold(last, |y, &a| f.fma_rn(u, y, a))
            }
            Tree::Estrin => {
                assert!((3..=5).contains(&c.len()));
                let u2 = f.mul_rn(u, u);
                let low = f.fma_rn(u, c[1], c[0]);
                let mut high = if c.len() == 3 {
                    c[2]
                } else {
                    f.fma_rn(u, c[3], c[2])
                };
                if c.len() == 5 {
                    high = f.fma_rn(u2, c[4], high)
                }
                f.fma_rn(u2, high, low)
            }
        }
    }
    pub fn finish(self, x: u16, y: u16) -> u16 {
        let f = self.f;
        let u = self.input(x);
        let sign = x & f.sign;
        match self.shape {
            Shape::General | Shape::Even => y,
            Shape::Exp2 => f.fma_rn(u, y, f.one()),
            Shape::Odd => f.mag(f.mul_rn(u, y)) | sign,
            Shape::Tanh => {
                let a = f.mag(f.mul_rn(u, y));
                sign | if a < f.limit { a.min(f.one()) } else { a }
            }
            Shape::Centered => f.fma_rn(u | sign, y, f.half()),
            Shape::Offset => f.fma_rn(f.one() | sign, y, f.half()),
            Shape::TimesCentered => {
                if f.mag(x) > self.clamp {
                    if sign == 0 { x } else { 0 }
                } else {
                    f.mul_rn(x, f.fma_rn(x, y, f.half()))
                }
            }
        }
    }
    pub fn eval(self, x: u16, c: &[u16]) -> u16 {
        self.finish(x, self.polynomial(self.input(x), c))
    }
    /// Select coefficients with a single shared mask, before the FMA chain.
    pub fn lop3(self, x: u16, split: u16, left: &[u16], right: &[u16]) -> u16 {
        assert_eq!(left.len(), right.len());
        let key = self.input(x);
        let choose = self.f.to_ord(key) >= self.f.to_ord(split)
            || (self.f.mag(key) == 0 && self.f.mag(split) == 0);
        let mask = 0u16.wrapping_sub(choose as u16);
        let mut c = [0; 7];
        for (i, (&a, &b)) in left.iter().zip(right).enumerate() {
            c[i] = a ^ ((a ^ b) & mask)
        }
        if self.shape == Shape::Offset {
            let xs = key | (x & self.f.sign);
            let scale = xs ^ ((xs ^ (self.f.one() | (x & self.f.sign))) & mask);
            self.f.fma_rn(
                scale,
                self.polynomial(key, &c[..left.len()]),
                self.f.half(),
            )
        } else {
            self.eval(x, &c[..left.len()])
        }
    }
    /// Invert the wrapper. copysign has two disconnected preimages.
    pub fn invert(self, x: u16, out: Span) -> [Span; 2] {
        let f = self.f;
        let u = self.input(x);
        let empty = Span(1, 0);
        if out.empty() {
            return [empty; 2];
        }
        let goal = match self.shape {
            Shape::General | Shape::Even => out,
            Shape::Exp2 => f.inverse_fma(u, f.one(), out),
            Shape::Centered => f.inverse_fma(u | (x & f.sign), f.half(), out),
            Shape::Offset => f.inverse_fma(f.one() | (x & f.sign), f.half(), out),
            Shape::TimesCentered => {
                if f.mag(x) > self.clamp {
                    if out.contains(f.to_ord(self.finish(x, 0))) {
                        f.finite()
                    } else {
                        empty
                    }
                } else {
                    f.preimage(out, |y| self.finish(x, y))
                }
            }
            Shape::Odd | Shape::Tanh => {
                let mut pos = (if x >= f.sign { out.reflected() } else { out })
                    .intersect(Span(0, f.finite().1));
                if self.shape == Shape::Tanh {
                    if pos.0 > f.one() as i32 {
                        return [empty; 2];
                    }
                    if pos.1 >= f.one() as i32 {
                        pos.1 = f.finite().1
                    }
                }
                if pos.empty() {
                    return [empty; 2];
                }
                let a = f
                    .preimage(pos, |y| f.mul_rn(u, y))
                    .intersect(Span(0, f.finite().1));
                return [a, a.reflected()];
            }
        };
        [goal, empty]
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::float::BF16;
    #[test]
    fn mixed_scale_and_signed_selection() {
        let s = Schedule {
            f: BF16,
            shape: Shape::Offset,
            tree: Tree::Horner,
            clamp: 0x40c0,
        };
        let l = [0x3e91, 0xbd62, 0x3b63];
        let r = [0x3e7c, 0x3dbb, 0xbc06];
        for u in [0, 1, 0x400f, 0x4010, 0x40c0] {
            for sign in [0, BF16.sign] {
                let x = u | sign;
                let (scale, c) = if u < 0x4010 {
                    (x, &l)
                } else {
                    (BF16.one() | sign, &r)
                };
                assert_eq!(
                    s.lop3(x, 0x4010, &l, &r),
                    BF16.fma_rn(scale, s.polynomial(u, c), BF16.half())
                );
            }
        }
        let a = Schedule {
            shape: Shape::General,
            ..s
        };
        for x in [0, 0x8000, 1, 0x8001] {
            assert_eq!(a.lop3(x, 0, &[1], &[2]), if x == 0x8001 { 1 } else { 2 });
        }
    }

    #[test]
    fn split_and_tail() {
        let s = Schedule {
            f: BF16,
            shape: Shape::TimesCentered,
            tree: Tree::Horner,
            clamp: 0x4040,
        };
        for x in [0x3f7f, 0x3f80, 0xbf80, 0x4080, 0xc080] {
            assert_eq!(
                s.lop3(x, 0x3f80, &[0], &[0x3f00]),
                s.eval(x, &[if x == 0x3f7f { 0 } else { 0x3f00 }])
            )
        }
        assert_eq!(s.eval(0xc080, &[0]), 0);
        assert_eq!(s.eval(0x4080, &[0]), 0x4080);
    }
}
