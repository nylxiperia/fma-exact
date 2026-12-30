"""Independent Fraction arithmetic and Arb reference functions."""
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from flint import arb, ctx

ctx.dps = 80
F = Fraction


@dataclass(frozen=True)
class Format:
    name: str
    fraction: int
    bias: int
    sign: int
    limit: int

    def mag(self, a):
        return a & (self.sign - 1)

    @property
    def one(self):
        return self.bias << self.fraction

    @property
    def half(self):
        return self.one - (1 << self.fraction)

    @cache
    def value(self, a):
        m = self.mag(a)
        if m >= self.limit:
            raise ValueError("nonfinite")
        unit = 1 << self.fraction
        e, b = divmod(m, unit)
        mant = b + (unit if e else 0)
        power = max(e, 1) - self.bias - self.fraction
        return F((-mant if a & self.sign else mant) << max(power, 0),
                 1 << max(-power, 0))

    def rn(self, x, negative_zero=False):
        if not x:
            return self.sign if negative_zero else 0
        n, d = abs(x.numerator), x.denominator
        # Exact floor(log2(n/d)) including non-dyadic decimal seeds.
        e = n.bit_length() - d.bit_length()
        if n << max(-e, 0) < d << max(e, 0):
            e -= 1
        e = max(e, 1 - self.bias)
        shift = self.fraction - e
        den = d << max(-shift, 0)
        q, rem = divmod(n << max(shift, 0), den)
        q += 2 * rem > den or (2 * rem == den and q % 2)
        bits = ((e + self.bias - 1) << self.fraction) + q
        cap = self.limit - (self.name == "e4m3")
        return (self.sign if x < 0 else 0) | min(cap, bits)

    def fma(self, a, b, c):
        aa, bb, cc = map(self.mag, (a, b, c))
        sign = (a ^ b) & self.sign
        if max(aa, bb, cc) >= self.limit:
            nan = self.limit | (1 << (self.fraction - 1))
            if self.name == "e4m3" or max(aa, bb, cc) > self.limit:
                return nan
            if max(aa, bb) == self.limit:
                if min(aa, bb) == 0 or (cc == self.limit and (c & self.sign) != sign):
                    return nan
                return self.limit | sign
            return c
        p = self.value(a) * self.value(b)
        return self.rn(p + self.value(c), not p and sign and c == self.sign)

    def mul(self, a, b):
        return self.fma(a, b, (a ^ b) & self.sign)

    def pair(self, shape, tree, u, c):
        """Replay the shared magnitude polynomial once, then both wrappers."""
        if shape == "signed_cubic":
            def cubic(x, a):
                return self.fma(x, self.fma(x, self.fma(x, a[3], a[2]), a[1]), a[0])
            return cubic(u, c[4:]), cubic(u | self.sign, c[:4] if u else c[4:])
        if tree == "horner":
            h = c[-1]
            for a in reversed(c[:-1]):
                h = self.fma(u, h, a)
        else:
            assert tree == "estrin" and 3 <= len(c) <= 5
            u2 = self.mul(u, u)
            low = self.fma(u, c[1], c[0])
            high = c[2] if len(c) == 3 else self.fma(u, c[3], c[2])
            if len(c) == 5:
                high = self.fma(u2, c[4], high)
            h = self.fma(u2, high, low)
        if shape == "exp2_unit":
            return (self.fma(u, h, self.one),)
        if shape == "general_horner":
            return (h,)
        if shape == "even":
            return h, h
        if shape in ("odd_factorized", "tanh_capped"):
            y = self.mag(self.mul(u, h))
            if shape == "tanh_capped" and y < self.limit:
                y = min(y, self.one)
            return y, y | self.sign
        if shape == "free_offset":
            return tuple(self.fma(x, h, self.half) for x in (self.one, self.one | self.sign))
        assert shape in ("centered_odd", "x_times_centered_odd")
        out = []
        for x in (u, u | self.sign):
            y = self.fma(x, h, self.half)
            out.append(y if shape == "centered_odd" else self.mul(x, y))
        return tuple(out)


FORMATS = {f.name: f for f in (
    Format("bf16", 7, 127, 32768, 32640),
    Format("fp16", 10, 15, 32768, 31744),
    Format("e4m3", 3, 7, 128, 127),
    Format("e5m2", 2, 15, 128, 124))}


@cache
def truth(name, x):
    """x is an exact binary64 representation of a low-precision input."""
    a = arb(x)
    if name.startswith(("sigmoid", "swish")):
        s = 1 / (1 + (-a).exp())
        if name == "sigmoid_fwd":
            return s
        if name == "sigmoid_bwd":
            return s * (1 - s)
        if name == "swish_fwd":
            return a * s
        if name == "swish_bwd":
            return s + a * s * (1 - s)
    if name == "tanh_fwd":
        return a.tanh()
    if name == "tanh_bwd":
        return 1 - a.tanh() ** 2
    if name.startswith("gelu"):
        phi = (1 + (a / arb(2).sqrt()).erf()) / 2
        if name == "gelu_fwd":
            return a * phi
        if name == "gelu_bwd":
            return phi + a * (-a * a / 2).exp() / (2 * arb.pi()).sqrt()
    if name == "exp2":
        return (a * arb(2).log()).exp()
    if name == "rsqrt":
        return 1 / a.sqrt()
    if name == "cos":
        return a.cos()
    if name == "sin":
        return a.sin()
    raise ValueError(name)

