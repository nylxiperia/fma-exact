"""Built-in elementary functions, rigorous interval enclosures, and safe expression parser.

Uses `python-flint` (Arb 80-digit ball arithmetic with exact binary `man_exp()`
rational conversion) when installed, and falls back to pure-Python 60-digit
outward-rounded `decimal.Decimal` interval arithmetic so `fma-exact` works with
zero mandatory runtime dependencies on Python >= 3.9.
"""

from __future__ import annotations

import ast
import decimal
import math
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction

try:
    from flint import arb as _arb
    from flint import ctx as _flint_ctx

    HAS_FLINT = True
except ImportError:  # pragma: no cover - tested explicitly via fallback path
    _arb = None
    _flint_ctx = None
    HAS_FLINT = False

_PREC = 60
_FLINT_DPS = 80
_TINY_EXP_UPPER = Decimal("1e-60")  # Strictly exceeds exp(-140) < 1.58e-61

# 65-digit verified bounds for pi, ln(2), sqrt(2), and sqrt(pi)
_PI_LO = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923")
_PI_HI = Decimal("3.1415926535897932384626433832795028841971693993751058209749445924")
_LN2_LO = Decimal("0.6931471805599453094172321214581765680755001343602552541206800094")
_LN2_HI = Decimal("0.6931471805599453094172321214581765680755001343602552541206800095")
_SQRT2_LO = Decimal("1.4142135623730950488016887242096980785696718753769480731766797379")
_SQRT2_HI = Decimal("1.4142135623730950488016887242096980785696718753769480731766797380")
_SQRT_PI_LO = Decimal("1.7724538509055160272981674833411451827975494561223871282138077898")
_SQRT_PI_HI = Decimal("1.7724538509055160272981674833411451827975494561223871282138077899")

# Mathematically proven target identities (used by certificate verifier tie rules)
COMPLEMENT_SYMMETRIC_FUNCTIONS: frozenset[str] = frozenset({"sigmoid", "sigmoid_fwd"})
ODD_SYMMETRIC_FUNCTIONS: frozenset[str] = frozenset({"tanh", "tanh_fwd", "sin", "erf"})


def _pow2(x: float) -> float:
    """Python >= 3.9 compatible 2**x (math.exp2 was added in Python 3.11)."""
    return math.pow(2.0, x)


class Interval:
    """Closed real interval [lo, hi] backed by 60-digit Decimal with outward rounding."""

    __slots__ = ("hi", "lo")

    def __init__(self, lo: Decimal, hi: Decimal) -> None:
        if lo > hi:
            raise ValueError(f"inverted interval [{lo}, {hi}]")
        self.lo = lo
        self.hi = hi

    @classmethod
    def exact(cls, v: Decimal | int | Fraction) -> Interval:
        if isinstance(v, Fraction):
            if v.denominator == 1:
                d = Decimal(v.numerator)
                return cls(d, d)
            with decimal.localcontext() as ctx:
                ctx.prec = _PREC
                ctx.rounding = decimal.ROUND_FLOOR
                lo = Decimal(v.numerator) / Decimal(v.denominator)
                ctx.rounding = decimal.ROUND_CEILING
                hi = Decimal(v.numerator) / Decimal(v.denominator)
            return cls(lo, hi)
        d = Decimal(v)
        return cls(d, d)

    def __neg__(self) -> Interval:
        return Interval(self.hi.copy_negate(), self.lo.copy_negate())

    def __add__(self, other: Interval) -> Interval:
        with decimal.localcontext() as ctx:
            ctx.prec = _PREC
            ctx.rounding = decimal.ROUND_FLOOR
            lo = self.lo + other.lo
            ctx.rounding = decimal.ROUND_CEILING
            hi = self.hi + other.hi
        return Interval(lo, hi)

    def __sub__(self, other: Interval) -> Interval:
        return self + (-other)

    def __mul__(self, other: Interval) -> Interval:
        with decimal.localcontext() as ctx:
            ctx.prec = _PREC
            ctx.rounding = decimal.ROUND_FLOOR
            lo = min(
                self.lo * other.lo,
                self.lo * other.hi,
                self.hi * other.lo,
                self.hi * other.hi,
            )
            ctx.rounding = decimal.ROUND_CEILING
            hi = max(
                self.lo * other.lo,
                self.lo * other.hi,
                self.hi * other.lo,
                self.hi * other.hi,
            )
        return Interval(lo, hi)

    def __truediv__(self, other: Interval) -> Interval:
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError("interval division straddling zero")
        with decimal.localcontext() as ctx:
            ctx.prec = _PREC
            ctx.rounding = decimal.ROUND_FLOOR
            lo = min(
                self.lo / other.lo,
                self.lo / other.hi,
                self.hi / other.lo,
                self.hi / other.hi,
            )
            ctx.rounding = decimal.ROUND_CEILING
            hi = max(
                self.lo / other.lo,
                self.lo / other.hi,
                self.hi / other.lo,
                self.hi / other.hi,
            )
        return Interval(lo, hi)

    def to_fractions(self) -> tuple[Fraction, Fraction]:
        return Fraction(self.lo), Fraction(self.hi)


def _widen(v: Decimal, ulps: int = 2) -> tuple[Decimal, Decimal]:
    if v == 0:
        return Decimal(0), Decimal(0)
    with decimal.localcontext() as ctx:
        ctx.prec = _PREC
        lo = v
        hi = v
        for _ in range(ulps):
            lo = ctx.next_minus(lo)
            hi = ctx.next_plus(hi)
    return lo, hi


def _iv_exp(x: Interval) -> Interval:
    if x.lo == 0 and x.hi == 0:
        return Interval.exact(1)
    if x.hi < Decimal(-140):
        # 0 < exp(x) < exp(-140) < 1e-60; avoids Decimal underflow to 0.
        return Interval(Decimal(0), _TINY_EXP_UPPER)
    with decimal.localcontext() as ctx:
        ctx.prec = _PREC
        lo = Decimal(0) if x.lo < Decimal(-140) else max(Decimal(0), _widen(x.lo.exp())[0])
        hi = _TINY_EXP_UPPER if x.hi < Decimal(-140) else _widen(x.hi.exp())[1]
    return Interval(lo, hi)


def _iv_exp_neg(a: Interval) -> Interval:
    """Overflow/underflow-safe enclosure of exp(-a) for nonnegative interval `a`."""
    if a.lo < 0:
        raise ValueError("_iv_exp_neg expects nonnegative interval")
    return _iv_exp(-a)


def _iv_ln(x: Interval) -> Interval:
    if x.lo <= 0:
        raise ValueError("log domain requires x > 0")
    if x.lo == 1 and x.hi == 1:
        return Interval.exact(0)
    with decimal.localcontext() as ctx:
        ctx.prec = _PREC
        lo = Decimal(0) if x.lo == 1 else _widen(x.lo.ln())[0]
        hi = Decimal(0) if x.hi == 1 else _widen(x.hi.ln())[1]
    return Interval(lo, hi)


def _iv_ln1p_nonneg(u: Interval) -> Interval:
    """Sound enclosure of ln(1 + u) for u >= 0, accurate even when u < 1e-50."""
    if u.lo < 0:
        raise ValueError("_iv_ln1p_nonneg expects u >= 0")
    if u.hi == 0:
        return Interval.exact(0)
    if u.hi <= Decimal("1e-45"):
        # For u >= 0: u - u^2/2 <= ln(1 + u) <= u.
        with decimal.localcontext() as ctx:
            ctx.prec = _PREC
            ctx.rounding = decimal.ROUND_FLOOR
            lo = max(Decimal(0), u.lo - (u.lo * u.lo) / Decimal(2))
        return Interval(lo, u.hi)
    return _iv_ln(Interval.exact(1) + u)


def _iv_sqrt(x: Interval) -> Interval:
    if x.lo < 0:
        raise ValueError("sqrt domain requires x >= 0")
    if x.lo == 0 and x.hi == 0:
        return Interval.exact(0)
    if x.lo == 1 and x.hi == 1:
        return Interval.exact(1)
    with decimal.localcontext() as ctx:
        ctx.prec = _PREC
        ctx.rounding = decimal.ROUND_FLOOR
        lo = Decimal(0) if x.lo == 0 else ctx.next_minus(x.lo.sqrt())
        ctx.rounding = decimal.ROUND_CEILING
        hi = Decimal(0) if x.hi == 0 else ctx.next_plus(x.hi.sqrt())
    return Interval(max(Decimal(0), lo), hi)


def _iv_sin_cos(x: Interval, is_cos: bool) -> Interval:
    if x.lo == 0 and x.hi == 0:
        return Interval.exact(1 if is_cos else 0)
    # Range reduce by 2*pi using nearest integer multiple k to keep |r| <= pi.
    two_pi = Interval(_PI_LO, _PI_HI) * Interval.exact(2)
    with decimal.localcontext() as ctx:
        ctx.prec = _PREC
        mid = (x.lo + x.hi) / Decimal(2)
        k = int((mid / (Decimal(2) * _PI_LO)).to_integral_value())
    r = x - two_pi * Interval.exact(k)
    r2 = r * r
    abs_r = max(r.lo.copy_abs(), r.hi.copy_abs())
    n_terms = 8 if abs_r <= Decimal("1e-4") else (22 if abs_r <= Decimal(1) else 34)
    if is_cos:
        acc = Interval.exact(1)
        term = Interval.exact(1)
        for j in range(1, n_terms):
            denom = Interval.exact((2 * j - 1) * (2 * j))
            term = -(term * r2) / denom
            acc = acc + term
        with decimal.localcontext() as ctx:
            ctx.prec = _PREC
            ctx.rounding = decimal.ROUND_CEILING
            rem = (abs_r ** (2 * n_terms)) / Decimal(math.factorial(2 * n_terms))
    else:
        acc = r
        term = r
        for j in range(1, n_terms):
            denom = Interval.exact((2 * j) * (2 * j + 1))
            term = -(term * r2) / denom
            acc = acc + term
        with decimal.localcontext() as ctx:
            ctx.prec = _PREC
            ctx.rounding = decimal.ROUND_CEILING
            rem = (abs_r ** (2 * n_terms + 1)) / Decimal(math.factorial(2 * n_terms + 1))
    out = acc + Interval(rem.copy_negate(), rem)
    return Interval(max(Decimal(-1), out.lo), min(Decimal(1), out.hi))


def _iv_erf(x: Interval) -> Interval:
    """Strictly sound enclosure of erf(x), preserving 0 < erfc(a) even for large |x|."""

    def _erf_point(v: Decimal) -> Interval:
        if v == 0:
            return Interval.exact(0)
        sign = -1 if v < 0 else 1
        a = v.copy_abs()
        if a > Decimal(9):
            # Strictly: 0 < erfc(a) < exp(-a^2) / (a * sqrt(pi)).
            # Keep tail strictly positive inside local 60-digit ROUND_FLOOR context
            # so erf(a) NEVER collapses to the false singleton [1, 1].
            with decimal.localcontext() as ctx:
                ctx.prec = _PREC
                ctx.rounding = decimal.ROUND_FLOOR
                a2_lo = a * a
                denom_lo = a * _SQRT_PI_LO
            if a2_lo > Decimal(140):
                tail_hi = _TINY_EXP_UPPER
            else:
                num_hi = _iv_exp(Interval(a2_lo.copy_negate(), a2_lo.copy_negate())).hi
                with decimal.localcontext() as ctx:
                    ctx.prec = _PREC
                    ctx.rounding = decimal.ROUND_CEILING
                    tail_hi = max(_TINY_EXP_UPPER, num_hi / denom_lo)
            with decimal.localcontext() as ctx:
                ctx.prec = _PREC
                ctx.rounding = decimal.ROUND_FLOOR
                lo = Decimal(1) - tail_hi
                if lo >= Decimal(1):
                    lo = ctx.next_minus(Decimal(1))
            res = Interval(lo, Decimal(1))
            return res if sign > 0 else -res
        av = Interval.exact(a)
        a2 = av * av
        if a <= Decimal("1e-4"):
            n_terms = 8
        elif a <= Decimal(1):
            n_terms = 36
        else:
            with decimal.localcontext() as ctx:
                ctx.prec = _PREC
                n_terms = max(80, int(a * a * Decimal(5)) + 60)
        acc = av
        power = av
        fact = 1
        for k in range(1, n_terms):
            fact *= k
            power = power * a2
            term = power / Interval.exact(fact * (2 * k + 1))
            acc = acc - term if (k % 2 == 1) else acc + term
        fact *= n_terms
        with decimal.localcontext() as ctx:
            ctx.prec = _PREC
            ctx.rounding = decimal.ROUND_CEILING
            rem = (a ** (2 * n_terms + 1)) / Decimal(fact * (2 * n_terms + 1))
        scale = Interval.exact(2) / Interval(_SQRT_PI_LO, _SQRT_PI_HI)
        res = (acc + Interval(rem.copy_negate(), rem)) * scale
        res = Interval(max(Decimal(-1), res.lo), min(Decimal(1), res.hi))
        return res if sign > 0 else -res

    lo_iv = _erf_point(x.lo)
    hi_iv = _erf_point(x.hi)
    return Interval(lo_iv.lo, hi_iv.hi)


def _iv_sigmoid_point(x: Fraction) -> Interval:
    if x == 0:
        return Interval.exact(Fraction(1, 2))
    one = Interval.exact(1)
    if x > 0:
        return one / (one + _iv_exp_neg(Interval.exact(x)))
    e = _iv_exp_neg(Interval.exact(-x))
    return e / (one + e)


def _iv_tanh_point(x: Fraction) -> Interval:
    if x == 0:
        return Interval.exact(0)
    one = Interval.exact(1)
    two = Interval.exact(2)
    e = _iv_exp_neg(Interval.exact(abs(x) * 2))
    # tanh(|x|) = (1 - e) / (1 + e) = 1 - 2e / (1 + e)
    pos = one - (two * e) / (one + e)
    pos = Interval(max(Decimal(0), pos.lo), min(Decimal(1), pos.hi))
    return pos if x > 0 else -pos


def _iv_softplus_point(x: Fraction) -> Interval:
    if x >= 0:
        return Interval.exact(x) + _iv_ln1p_nonneg(_iv_exp_neg(Interval.exact(x)))
    return _iv_ln1p_nonneg(_iv_exp_neg(Interval.exact(-x)))


def _eval_decimal_interval(name: str, x: Fraction) -> tuple[Fraction, Fraction]:
    v = Interval.exact(x)
    one = Interval.exact(1)
    half = Interval.exact(Fraction(1, 2))
    ln2 = Interval(_LN2_LO, _LN2_HI)
    if name == "exp2":
        iv = Interval.exact(1) if x == 0 else _iv_exp(v * ln2)
    elif name == "exp":
        iv = _iv_exp(v)
    elif name == "log2":
        iv = Interval.exact(0) if x == 1 else _iv_ln(v) / ln2
    elif name == "log":
        iv = _iv_ln(v)
    elif name in ("sigmoid", "sigmoid_fwd"):
        iv = _iv_sigmoid_point(x)
    elif name == "sigmoid_bwd":
        e = _iv_exp_neg(Interval.exact(abs(x)))
        denom = one + e
        iv = e / (denom * denom)
    elif name in ("tanh", "tanh_fwd"):
        iv = _iv_tanh_point(x)
    elif name == "tanh_bwd":
        e = _iv_exp_neg(Interval.exact(abs(x) * 2))
        denom = one + e
        iv = (Interval.exact(4) * e) / (denom * denom)
    elif name in ("silu", "swish", "swish_fwd"):
        iv = Interval.exact(0) if x == 0 else v * _iv_sigmoid_point(x)
    elif name in ("silu_bwd", "swish_bwd"):
        s = _iv_sigmoid_point(x)
        iv = s * (one + v * (one - s))
    elif name in ("gelu", "gelu_fwd"):
        if x == 0:
            iv = Interval.exact(0)
        else:
            sqrt2 = Interval(_SQRT2_LO, _SQRT2_HI)
            iv = half * v * (one + _iv_erf(v / sqrt2))
    elif name == "gelu_bwd":
        sqrt2 = Interval(_SQRT2_LO, _SQRT2_HI)
        sqrt_2pi = sqrt2 * Interval(_SQRT_PI_LO, _SQRT_PI_HI)
        phi = half * (one + _iv_erf(v / sqrt2))
        pdf = _iv_exp_neg(half * v * v) / sqrt_2pi
        iv = phi + v * pdf
    elif name == "rsqrt":
        iv = Interval.exact(1) if x == 1 else one / _iv_sqrt(v)
    elif name == "sqrt":
        iv = _iv_sqrt(v)
    elif name == "sin":
        iv = _iv_sin_cos(v, is_cos=False)
    elif name == "cos":
        iv = _iv_sin_cos(v, is_cos=True)
    elif name == "erf":
        iv = _iv_erf(v)
    elif name == "softplus":
        iv = _iv_softplus_point(x)
    elif name == "mish":
        if x == 0:
            iv = Interval.exact(0)
        else:
            sp = _iv_softplus_point(x)
            e = _iv_exp_neg(Interval.exact(2) * sp)
            th = one - (Interval.exact(2) * e) / (one + e)
            th = Interval(max(Decimal(0), th.lo), min(Decimal(1), th.hi))
            iv = v * th
    elif name == "elu":
        iv = v if x >= 0 else (_iv_exp_neg(Interval.exact(-x)) - one)
    else:
        raise ValueError(f"unknown built-in function {name!r}")
    return iv.to_fractions()


def _arb_scalar_to_fraction(val) -> Fraction:
    """Exact binary conversion of a finite Arb midpoint/radius via `man_exp()`."""
    if not val.is_finite():
        raise ValueError(f"non-finite Arb scalar: {val}")
    if val.is_zero():
        return Fraction(0)
    man, exp = val.man_exp()
    m, e = int(man), int(exp)
    return Fraction(m << e) if e >= 0 else Fraction(m, 1 << (-e))


def _arb_to_fractions(ball) -> tuple[Fraction, Fraction]:
    """Convert a finite `flint.arb` ball into an exact closed Fraction interval `[lo, hi]`."""
    if not ball.is_finite():
        raise ValueError(f"non-finite Arb enclosure: {ball}")
    mid = _arb_scalar_to_fraction(ball.mid())
    rad = _arb_scalar_to_fraction(ball.rad())
    return mid - rad, mid + rad


def _eval_arb_interval(name: str, x: Fraction) -> tuple[Fraction, Fraction]:
    old_dps = _flint_ctx.dps
    _flint_ctx.dps = _FLINT_DPS
    try:
        v = _arb(x.numerator) / _arb(x.denominator)
        if name == "exp2":
            ball = (v * _arb(2).log()).exp()
        elif name == "exp":
            ball = v.exp()
        elif name == "log2":
            ball = v.log() / _arb(2).log()
        elif name == "log":
            ball = v.log()
        elif name in ("sigmoid", "sigmoid_fwd"):
            ball = 1 / (1 + (-v).exp()) if x >= 0 else v.exp() / (1 + v.exp())
        elif name == "sigmoid_bwd":
            e = (-abs(v)).exp()
            ball = e / ((1 + e) * (1 + e))
        elif name in ("tanh", "tanh_fwd"):
            ball = v.tanh()
        elif name == "tanh_bwd":
            e = (-2 * abs(v)).exp()
            ball = (4 * e) / ((1 + e) * (1 + e))
        elif name in ("silu", "swish", "swish_fwd"):
            s = 1 / (1 + (-v).exp()) if x >= 0 else v.exp() / (1 + v.exp())
            ball = v * s
        elif name in ("silu_bwd", "swish_bwd"):
            s = 1 / (1 + (-v).exp()) if x >= 0 else v.exp() / (1 + v.exp())
            ball = s * (1 + v * (1 - s))
        elif name in ("gelu", "gelu_fwd"):
            if x >= 0:
                ball = v * (1 + (v / _arb(2).sqrt()).erf()) / 2
            else:
                ball = v * (-v / _arb(2).sqrt()).erfc() / 2
        elif name == "gelu_bwd":
            if x >= 0:
                phi = (1 + (v / _arb(2).sqrt()).erf()) / 2
            else:
                phi = (-v / _arb(2).sqrt()).erfc() / 2
            pdf = (-(v * v) / 2).exp() / (2 * _arb.pi()).sqrt()
            ball = phi + v * pdf
        elif name == "rsqrt":
            ball = 1 / v.sqrt()
        elif name == "sqrt":
            ball = v.sqrt()
        elif name == "sin":
            ball = v.sin()
        elif name == "cos":
            ball = v.cos()
        elif name == "erf":
            ball = v.erf()
        elif name == "softplus":
            ball = v + (-v).exp().log1p() if x >= 0 else v.exp().log1p()
        elif name == "mish":
            sp = v + (-v).exp().log1p() if x >= 0 else v.exp().log1p()
            ball = v * sp.tanh()
        elif name == "elu":
            ball = v if x >= 0 else v.expm1()
        else:
            raise ValueError(f"unknown built-in function {name!r}")
        return _arb_to_fractions(ball)
    finally:
        _flint_ctx.dps = old_dps


BUILTIN_FUNCTIONS: tuple[str, ...] = (
    "exp2",
    "exp",
    "log2",
    "log",
    "sigmoid",
    "sigmoid_fwd",
    "sigmoid_bwd",
    "tanh",
    "tanh_fwd",
    "tanh_bwd",
    "silu",
    "swish",
    "swish_fwd",
    "silu_bwd",
    "swish_bwd",
    "gelu",
    "gelu_fwd",
    "gelu_bwd",
    "rsqrt",
    "sqrt",
    "sin",
    "cos",
    "erf",
    "softplus",
    "mish",
    "elu",
)


def list_functions() -> list[str]:
    """Return canonical built-in function names."""
    return [
        "exp2",
        "exp",
        "log2",
        "log",
        "sigmoid",
        "sigmoid_bwd",
        "tanh",
        "tanh_bwd",
        "silu",
        "silu_bwd",
        "gelu",
        "gelu_bwd",
        "rsqrt",
        "sqrt",
        "sin",
        "cos",
        "erf",
        "softplus",
        "mish",
        "elu",
    ]


def eval_builtin_f64(name: str, x: float) -> float:
    """Fast overflow-safe float64 evaluation of a built-in function (Python >= 3.9)."""
    if name == "exp2":
        return _pow2(x)
    if name == "exp":
        return math.exp(x)
    if name == "log2":
        return math.log2(x)
    if name == "log":
        return math.log(x)
    if name in ("sigmoid", "sigmoid_fwd"):
        return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))
    if name == "sigmoid_bwd":
        e = math.exp(-abs(x))
        return e / ((1.0 + e) * (1.0 + e))
    if name in ("tanh", "tanh_fwd"):
        return math.tanh(x)
    if name == "tanh_bwd":
        e = math.exp(-2.0 * abs(x))
        return (4.0 * e) / ((1.0 + e) * (1.0 + e))
    if name in ("silu", "swish", "swish_fwd"):
        return x * eval_builtin_f64("sigmoid", x)
    if name in ("silu_bwd", "swish_bwd"):
        s = eval_builtin_f64("sigmoid", x)
        return s * (1.0 + x * (1.0 - s))
    if name in ("gelu", "gelu_fwd"):
        if x >= 0.0:
            return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))
        return 0.5 * x * math.erfc(-x / math.sqrt(2.0))
    if name == "gelu_bwd":
        phi = (
            0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
            if x >= 0.0
            else 0.5 * math.erfc(-x / math.sqrt(2.0))
        )
        pdf = math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
        return phi + x * pdf
    if name == "rsqrt":
        return 1.0 / math.sqrt(x)
    if name == "sqrt":
        return math.sqrt(x)
    if name == "sin":
        return math.sin(x)
    if name == "cos":
        return math.cos(x)
    if name == "erf":
        return math.erf(x)
    if name == "softplus":
        return x + math.log1p(math.exp(-x)) if x >= 0.0 else math.log1p(math.exp(x))
    if name == "mish":
        return x * math.tanh(eval_builtin_f64("softplus", x))
    if name == "elu":
        return x if x >= 0.0 else math.expm1(x)
    raise ValueError(f"unknown built-in function {name!r}")


def eval_builtin_interval(
    name: str, x: Fraction, *, use_flint: bool | None = None
) -> tuple[Fraction, Fraction]:
    """Return a rigorous closed Fraction interval [lo, hi] enclosing f(x)."""
    if use_flint is None:
        use_flint = HAS_FLINT
    if use_flint and HAS_FLINT:
        return _eval_arb_interval(name, x)
    return _eval_decimal_interval(name, x)


def default_shape(name: str | None, domain: tuple[float, float]) -> str:
    """Choose a natural schedule shape for `shape='auto'`."""
    lo, hi = domain
    symmetric = lo < 0.0 and hi > 0.0 and math.isclose(-lo, hi, rel_tol=1e-9, abs_tol=1e-12)
    if name == "exp2" and lo >= 0.0:
        return "exp2_unit"
    if symmetric:
        if name in ("sigmoid", "sigmoid_fwd"):
            return "centered_odd"
        if name in ("tanh", "tanh_fwd"):
            return "tanh_capped"
        if name in ("silu", "swish", "swish_fwd", "gelu", "gelu_fwd"):
            return "x_times_centered_odd"
        if name in ("cos", "sigmoid_bwd", "tanh_bwd"):
            return "even"
        if name in ("sin", "erf"):
            return "odd_factorized"
    return "general_horner"


_SAFE_FUNCS: dict[str, Callable[[float], float]] = {
    "exp": math.exp,
    "exp2": _pow2,
    "expm1": math.expm1,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "log1p": math.log1p,
    "sqrt": math.sqrt,
    "rsqrt": lambda x: 1.0 / math.sqrt(x),
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "erf": math.erf,
    "erfc": math.erfc,
    "abs": abs,
    "sigmoid": lambda x: eval_builtin_f64("sigmoid", x),
    "silu": lambda x: eval_builtin_f64("silu", x),
    "swish": lambda x: eval_builtin_f64("swish", x),
    "gelu": lambda x: eval_builtin_f64("gelu", x),
    "softplus": lambda x: eval_builtin_f64("softplus", x),
    "mish": lambda x: eval_builtin_f64("mish", x),
    "elu": lambda x: eval_builtin_f64("elu", x),
}
_SAFE_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _safe_pow(a: float, b: float) -> float:
    af, bf = float(a), float(b)
    if not (math.isfinite(af) and math.isfinite(bf)) or abs(bf) > 64.0:
        raise ValueError("exponent must be finite with |exp| <= 64")
    res = math.pow(af, bf)
    if not math.isfinite(res):
        raise ValueError("non-finite power result")
    return res


def compile_math_expr(expr: str) -> Callable[[float], float]:
    """Compile a restricted mathematical expression in variable `x` safely via AST."""
    if len(expr) > 512:
        raise ValueError("expression exceeds maximum length of 512 characters")
    tree = ast.parse(expr, mode="eval")
    node_count = 0

    def _rewrite_and_check(node: ast.AST, depth: int = 0) -> ast.AST:
        nonlocal node_count
        node_count += 1
        if node_count > 128 or depth > 16:
            raise ValueError("expression exceeds maximum complexity")
        if isinstance(node, ast.Expression):
            node.body = _rewrite_and_check(node.body, depth + 1)  # type: ignore[assignment]
            return node
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float) or not math.isfinite(float(node.value)):
                raise ValueError("only finite numeric constants are allowed in expressions")
            return ast.Constant(value=float(node.value))
        if isinstance(node, ast.Name):
            if node.id != "x" and node.id not in _SAFE_CONSTS:
                raise ValueError(f"unsupported identifier {node.id!r} in expression")
            return node
        if isinstance(node, ast.UnaryOp):
            if type(node.op) not in (ast.UAdd, ast.USub):
                raise ValueError("unsupported unary operator")
            node.operand = _rewrite_and_check(node.operand, depth + 1)  # type: ignore[assignment]
            return node
        if isinstance(node, ast.BinOp):
            if type(node.op) not in (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow):
                raise ValueError("unsupported binary operator")
            left = _rewrite_and_check(node.left, depth + 1)
            right = _rewrite_and_check(node.right, depth + 1)
            if isinstance(node.op, ast.Pow):
                return ast.Call(
                    func=ast.Name(id="_safe_pow", ctx=ast.Load()),
                    args=[left, right],  # type: ignore[list-item]
                    keywords=[],
                )
            node.left = left  # type: ignore[assignment]
            node.right = right  # type: ignore[assignment]
            return node
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise ValueError("unsupported function call in expression")
            if node.keywords or len(node.args) != 1:
                raise ValueError("built-in math functions take exactly one positional argument")
            node.args[0] = _rewrite_and_check(node.args[0], depth + 1)  # type: ignore[assignment]
            return node
        if isinstance(node, ast.IfExp):
            node.test = _rewrite_and_check(node.test, depth + 1)  # type: ignore[assignment]
            node.body = _rewrite_and_check(node.body, depth + 1)  # type: ignore[assignment]
            node.orelse = _rewrite_and_check(node.orelse, depth + 1)  # type: ignore[assignment]
            return node
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or type(node.ops[0]) not in (
                ast.Lt,
                ast.LtE,
                ast.Gt,
                ast.GtE,
                ast.Eq,
                ast.NotEq,
            ):
                raise ValueError("unsupported comparison in expression")
            node.left = _rewrite_and_check(node.left, depth + 1)  # type: ignore[assignment]
            node.comparators[0] = _rewrite_and_check(node.comparators[0], depth + 1)  # type: ignore[assignment]
            return node
        raise ValueError(f"disallowed syntax node {type(node).__name__} in expression")

    rewritten = _rewrite_and_check(tree)
    ast.fix_missing_locations(rewritten)
    code = compile(rewritten, "<fma-exact-expr>", "eval")
    env = {**_SAFE_FUNCS, **_SAFE_CONSTS, "_safe_pow": _safe_pow}

    def _fn(x: float) -> float:
        try:
            out = float(eval(code, {"__builtins__": {}}, {**env, "x": float(x)}))
        except (ZeroDivisionError, OverflowError) as exc:
            raise ValueError(f"expression arithmetic error at x={x}: {exc}") from exc
        if not math.isfinite(out):
            raise ValueError(f"expression evaluated to non-finite value {out} at x={x}")
        return out

    return _fn
