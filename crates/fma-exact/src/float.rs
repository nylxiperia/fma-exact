//! Integer FMA with gradual underflow. E4M3 uses finite saturation.
//! Native encodings occupy the low 8 or 16 bits. -0 immediately precedes +0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    pub frac: i32,
    pub sign: u16,
    pub limit: u16,
    bias: i32,
}
pub const BF16: Format = Format {
    frac: 7,
    sign: 32768,
    limit: 0x7f80,
    bias: 127,
};
pub const FP16: Format = Format {
    frac: 10,
    sign: 32768,
    limit: 0x7c00,
    bias: 15,
};
pub const E4M3: Format = Format {
    frac: 3,
    sign: 128,
    limit: 127,
    bias: 7,
};
pub const E5M2: Format = Format {
    frac: 2,
    sign: 128,
    limit: 124,
    bias: 15,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span(pub i32, pub i32);
impl Span {
    pub fn empty(self) -> bool {
        self.0 > self.1
    }
    pub fn width(self) -> i32 {
        self.1 - self.0
    }
    pub fn intersect(self, b: Self) -> Self {
        Self(self.0.max(b.0), self.1.min(b.1))
    }
    pub fn reflected(self) -> Self {
        Self(-1 - self.1, -1 - self.0)
    }
    pub fn contains(self, v: i32) -> bool {
        (self.0..=self.1).contains(&v)
    }
}
impl Format {
    #[inline]
    pub fn to_ord(self, b: u16) -> i32 {
        if b < self.sign {
            b as i32
        } else {
            (self.sign as i32) - 1 - b as i32
        }
    }
    #[inline]
    pub fn from_ord(self, o: i32) -> u16 {
        if o >= 0 {
            o as u16
        } else {
            (self.sign as i32 - 1 - o) as u16
        }
    }
    pub fn one(self) -> u16 {
        (self.bias << self.frac) as u16
    }
    pub fn half(self) -> u16 {
        self.one() - (1 << self.frac)
    }
    pub fn finite(self) -> Span {
        Span(-(self.limit as i32), self.limit as i32 - 1)
    }
    #[inline]
    pub fn mag(self, a: u16) -> u16 {
        a & (self.sign - 1)
    }
    #[inline]
    fn parts(self, a: u16) -> (i64, i32) {
        let e = (self.mag(a) >> self.frac) as i32;
        let unit = 1 << self.frac;
        let m = (a & (unit - 1)) | if e == 0 { 0 } else { unit };
        (m as i64, e.max(1) - self.bias - self.frac)
    }
    pub fn value(self, a: u16) -> f64 {
        let (m, e) = self.parts(a);
        let v = if self.mag(a) < self.limit {
            (m as f64) * f64::from_bits(((1023 + e) as u64) << 52)
        } else if self.mag(a) == self.limit && self != E4M3 {
            f64::INFINITY
        } else {
            f64::NAN
        };
        if a < self.sign { v } else { -v }
    }
    #[inline]
    fn pack(self, v: i64, e: i32) -> u16 {
        if v == 0 {
            return 0;
        }
        let a = v.unsigned_abs();
        let exp = (63 - a.leading_zeros() as i32 + e + self.bias).max(1);
        let shift = exp - self.bias - self.frac - e;
        let q = if shift <= 0 {
            a << -shift
        } else if shift >= 64 {
            0
        } else {
            let h = a >> shift;
            let rem = a - (h << shift);
            let mid = 1 << (shift - 1);
            h + u64::from(rem > mid || (rem == mid && h & 1 != 0))
        };
        let cap = self.limit - u16::from(self == E4M3);
        let mag = ((((exp - 1) as u64) << self.frac) + q).min(cap as u64) as u16;
        if v < 0 { self.sign | mag } else { mag }
    }
    #[inline]
    pub fn fma_rn(self, a: u16, b: u16, c: u16) -> u16 {
        let (aa, bb, cc) = (self.mag(a), self.mag(b), self.mag(c));
        let s = (a ^ b) & self.sign;
        let inf = self.limit;
        if aa.max(bb).max(cc) >= inf {
            let nan = inf | (1 << (self.frac - 1));
            if self == E4M3 || aa.max(bb).max(cc) > inf {
                return nan;
            }
            if aa.max(bb) == inf {
                if aa.min(bb) == 0 || (cc == inf && s != c & self.sign) {
                    return nan;
                }
                return s | inf;
            }
            return c;
        }
        if aa == 0 || bb == 0 {
            return if cc == 0 { s & c } else { c };
        }
        let (ma, ea) = self.parts(a);
        let (mb, eb) = self.parts(b);
        let p = if s == 0 { ma * mb } else { -ma * mb };
        let ep = ea + eb;
        if cc == 0 {
            return self.pack(p, ep);
        }
        let (mc, ec) = self.parts(c);
        let z = if c < self.sign { mc } else { -mc };
        // At most 22 significant bits per term. Beyond 38 positions the
        // smaller term is < 2^-16 of a unit of the dominant integer. Every
        // distinct rounding boundary is >= 2^-12 units away, even at a
        // binade edge. Retain its sign at offset 38 to break exact ties.
        let gap = (ep - ec).abs().min(38);
        if ep >= ec {
            self.pack((p << gap) + z, ep - gap)
        } else {
            self.pack((z << gap) + p, ec - gap)
        }
    }
    pub fn mul_rn(self, a: u16, b: u16) -> u16 {
        self.fma_rn(a, b, (a ^ b) & self.sign)
    }
    pub fn add_rn(self, a: u16, b: u16) -> u16 {
        self.fma_rn(self.one(), a, b)
    }
    /// Exact preimage over finite y of RN(u*y+c), for finite u and c.
    pub fn inverse_fma(self, u: u16, c: u16, target: Span) -> Span {
        if target.empty() {
            return target;
        }
        if u >= self.sign {
            return self.inverse_fma(self.mag(u), c, target).reflected();
        }
        self.preimage(target, |y| self.fma_rn(u, y, c))
    }
    pub fn preimage(self, out: Span, f: impl Fn(u16) -> u16) -> Span {
        let lower = |v| {
            let Span(mut l, mut h) = self.finite();
            h += 1;
            while l < h {
                let m = (l + h) >> 1;
                if self.to_ord(f(self.from_ord(m))) < v {
                    l = m + 1
                } else {
                    h = m
                }
            }
            l
        };
        Span(lower(out.0), lower(out.1 + 1) - 1)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn order_and_inverse() {
        for f in [BF16, FP16, E4M3, E5M2] {
            let Span(l, h) = f.finite();
            for i in l..=h {
                let b = f.from_ord(i);
                assert_eq!(f.to_ord(b), i);
                if i > l {
                    assert!(f.value(b) >= f.value(f.from_ord(i - 1)))
                }
            }
            for u in [0, f.sign, 1, f.half(), f.one() | f.sign, h as u16] {
                for c in [0, f.sign, 1, f.one() | f.sign] {
                    for g in [
                        Span(-1, 0),
                        Span(0, 0),
                        Span(-50, 60),
                        Span(23, h),
                        f.finite(),
                    ] {
                        let pre = f.inverse_fma(u, c, g);
                        for i in l..=h {
                            assert_eq!(
                                pre.contains(i),
                                g.contains(f.to_ord(f.fma_rn(u, f.from_ord(i), c)))
                            )
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn specials() {
        for f in [BF16, FP16, E4M3, E5M2] {
            assert_eq!(f.fma_rn(1, f.half(), 0), 0);
            assert_eq!(f.fma_rn(3, f.half(), 0), 2);
            assert_eq!(f.mul_rn(f.sign, f.one()), f.sign);
            assert_eq!(f.add_rn(f.one(), f.one() | f.sign), 0);
            assert!(f.value(f.fma_rn(f.limit, 0, 0)).is_nan());
        }
        assert_eq!(E4M3.value(E4M3.mul_rn(126, 126)), 448.);
        assert_eq!(BF16.fma_rn(0x3fc0, 0x3f81, 1), 0x3fc2);
        assert_eq!(BF16.fma_rn(0x3fc0, 0x3f81, 0x8001), 0x3fc1);
    }
}
