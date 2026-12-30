"""Built-in elementary functions, rigorous interval enclosures, and safe expression parser.

Uses `python-flint` (Arb 80-digit ball arithmetic) when installed, and falls back
to pure-Python 60-digit outward-rounded `decimal.Decimal` interval arithmetic so
`fma-exact` works with zero mandatory runtime dependencies.
"""

from __future__ import annotations

import ast
import decimal
import math
from decimal import Decimal
from fractions import Fraction
from typing import Callable

try:
    from flint import arb as _arb
    from flint import ctx as _flint_ctx

    _flint_ctx.dps = 80
    HAS_FLINT = True
except ImportError:  # pragma: no cover - tested explicitly via fallback path
    _arb = None
    _flint_ctx = None
    HAS_FLINT = False

_PREC = 60

# 65-digit bounds for pi and sqrt(pi) and ln(2)
_PI_LO = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923")
_PI_HI = Decimal("3.1415926535897932384626433832795028841971693993751058209749445924")
_LN2_LO = Decimal("0.6931471805599453094172321214581765680755001343602552541206800094")
_LN2_HI = Decimal("0.6931471805599453094172321214581765680755001343602552541206800095")
_SQRT2_LO = Decimal("1.4142135623730950488016887242096980785696718753769480731766797379")
_SQRT2_HI = Decimal("1.4142135623730950488016887242096980785696718753769480731766797380")
_SQRT_PI_LO = Decimal("1.7724538509055160272981674833411451827975494561223871282138077898")
_SQRT_PI_HI = Decimal("1.7724538509055160272981674833411451827975494561223871282138077899")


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
    with decimal.localcontext() as ctx:
        ctx.prec = _PREC
        lo = v
        hi = v
        for _ in range(ulps):
            lo = ctx.next_minus(lo)
            hi = ctx.next_plus(hi)
    return lo, hi


def _iv_exp(x: Interval) -> Interval:
    with decimal.localcontext() as ctx:
        ctx.prec = _PREC
        lo = _widen(x.lo.exp())[0]
        hi = _widen(x.hi.exp())[1]
    return Interval(max(Decimal(0), lo), hi)


def _iv_ln(x: Interval) -> Interval:
    if x.lo <= 0:
        raise ValueError("log domain requires x > 0")
    with decimal.localcontext() as ctx:
        ctx.prec = _PREC
        lo = _widen(x.lo.ln())[0]
        hi = _widen(x.hi.ln())[1]
    return Interval(lo, hi)


def _iv_sqrt(x: Interval) -> Interval:
    if x.lo < 0:
        raise ValueError("sqrt domain requires x >= 0")
    with decimal.localcontext() as ctx:
        ctx.prec = _PREC
        ctx.rounding = decimal.ROUND_FLOOR
        lo = Decimal(0) if x.lo == 0 else ctx.next_minus(x.lo.sqrt())
        ctx.rounding = decimal.ROUND_CEILING
        hi = Decimal(0) if x.hi == 0 else ctx.next_plus(x.hi.sqrt())
    return Interval(max(Decimal(0), lo), hi)


def _iv_sin_cos(x: Interval, is_cos: bool) -> Interval:
    # Range reduce by 2*pi using nearest integer multiple k to keep |r| <= pi.
    two_pi = Interval(_PI_LO, _PI_HI) * Interval.exact(2)
    with decimal.localcontext() as ctx:
        ctx.prec = _PREC
        mid = (x.lo + x.hi) / Decimal(2)
        k = int((mid / (Decimal(2) * _PI_LO)).to_integral_value())
    r = x - two_pi * Interval.exact(k)
    r2 = r * r
    n_terms = 40
    if is_cos:
        acc = Interval.exact(1)
        term = Interval.exact(1)
        for j in range(1, n_terms):
            denom = Interval.exact((2 * j - 1) * (2 * j))
            term = -(term * r2) / denom
            acc = acc + term
        abs_r = max(r.lo.copy_abs(), r.hi.copy_abs())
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
        abs_r = max(r.lo.copy_abs(), r.hi.copy_abs())
        with decimal.localcontext() as ctx:
            ctx.prec = _PREC
            ctx.rounding = decimal.ROUND_CEILING
            rem = (abs_r ** (2 * n_terms + 1)) / Decimal(math.factorial(2 * n_terms + 1))
    out = acc + Interval(rem.copy_negate(), rem)
    return Interval(max(Decimal(-1), out.lo), min(Decimal(1), out.hi))


def _iv_erf(x: Interval) -> Interval:
    # erf is strictly increasing; evaluate endpoints via Taylor series with strict tail bound.
    def _erf_point(v: Decimal) -> Interval:
        if v == 0:
            return Interval.exact(0)
        sign = -1 if v < 0 else 1
        a = v.copy_abs()
        if a > Decimal(9):
            # 1 - erfc(a), erfc(a) < exp(-a^2) / (a * sqrt(pi))
            with decimal.localcontext() as ctx:
                ctx.prec = _PREC
                ctx.rounding = decimal.ROUND_CEILING
                tail = (-(a * a)).exp() / (a * _SQRT_PI_LO)
            res = Interval(Decimal(1) - tail, Decimal(1))
            return res if sign > 0 else -res
        av = Interval.exact(a)
        a2 = av * av
        # Need k! > (e * a^2)^k => k >= ceil(5 * a^2) + 60 guarantees tail < 1e-55.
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
        # For alternating series once a^2 < n_terms, remainder is strictly bounded by first omitted term.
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


def _eval_decimal_interval(name: str, x: Fraction) -> tuple[Fraction, Fraction]:
    v = Interval.exact(x)
    one = Interval.exact(1)
    two = Interval.exact(2)
    half = Interval.exact(Fraction(1, 2))
    ln2 = Interval(_LN2_LO, _LN2_HI)
    if name == "exp2":
        iv = _iv_exp(v * ln2)
    elif name == "exp":
        iv = _iv_exp(v)
    elif name == "log2":
        iv = _iv_ln(v) / ln2
    elif name == "log":
        iv = _iv_ln(v)
    elif name in ("sigmoid", "sigmoid_fwd"):
        iv = one / (one + _iv_exp(-v))
    elif name == "sigmoid_bwd":
        s = one / (one + _iv_exp(-v))
        iv = s * (one - s)
    elif name in ("tanh", "tanh_fwd"):
        # 1 - 2 / (exp(2x) + 1): monotone in exp(2x)
        iv = one - two / (_iv_exp(two * v) + one)
    elif name == "tanh_bwd":
        t = one - two / (_iv_exp(two * v) + one)
        iv = one - t * t
    elif name in ("silu", "swish", "swish_fwd"):
        iv = v / (one + _iv_exp(-v))
    elif name in ("silu_bwd", "swish_bwd"):
        s = one / (one + _iv_exp(-v))
        iv = s * (one + v * (one - s))
    elif name in ("gelu", "gelu_fwd"):
        sqrt2 = Interval(_SQRT2_LO, _SQRT2_HI)
        iv = half * v * (one + _iv_erf(v / sqrt2))
    elif name == "gelu_bwd":
        sqrt2 = Interval(_SQRT2_LO, _SQRT2_HI)
        sqrt_2pi = sqrt2 * Interval(_SQRT_PI_LO, _SQRT_PI_HI)
        phi = half * (one + _iv_erf(v / sqrt2))
        pdf = _iv_exp(-(half * v * v)) / sqrt_2pi
        iv = phi + v * pdf
    elif name == "rsqrt":
        iv = one / _iv_sqrt(v)
    elif name == "sqrt":
        iv = _iv_sqrt(v)
    elif name == "sin":
        iv = _iv_sin_cos(v, is_cos=False)
    elif name == "cos":
        iv = _iv_sin_cos(v, is_cos=True)
    elif name == "erf":
        iv = _iv_erf(v)
    elif name == "softplus":
        iv = _iv_ln(one + _iv_exp(v))
    elif name == "mish":
        sp = _iv_ln(one + _iv_exp(v))
        iv = v * (one - two / (_iv_exp(two * sp) + one))
    elif name == "elu":
        iv = v if x >= 0 else (_iv_exp(v) - one)
    else:
        raise ValueError(f"unknown built-in function {name!r}")
    return iv.to_fractions()


def _eval_arb(name: str, x: Fraction):
    v = _arb(x.numerator) / _arb(x.denominator)
    if name == "exp2":
        return (v * _arb(2).log()).exp()
    if name == "exp":
        return v.exp()
    if name == "log2":
        return v.log() / _arb(2).log()
    if name == "log":
        return v.log()
    if name in ("sigmoid", "sigmoid_fwd"):
        return 1 / (1 + (-v).exp())
    if name == "sigmoid_bwd":
        s = 1 / (1 + (-v).exp())
        return s * (1 - s)
    if name in ("tanh", "tanh_fwd"):
        return v.tanh()
    if name == "tanh_bwd":
        t = v.tanh()
        return 1 - t * t
    if name in ("silu", "swish", "swish_fwd"):
        return v / (1 + (-v).exp())
    if name in ("silu_bwd", "swish_bwd"):
        s = 1 / (1 + (-v).exp())
        return s * (1 + v * (1 - s))
    if name in ("gelu", "gelu_fwd"):
        return v * (1 + (v / _arb(2).sqrt()).erf()) / 2
    if name == "gelu_bwd":
        phi = (1 + (v / _arb(2).sqrt()).erf()) / 2
        pdf = (-(v * v) / 2).exp() / (2 * _arb.pi()).sqrt()
        return phi + v * pdf
    if name == "rsqrt":
        return 1 / v.sqrt()
    if name == "sqrt":
        return v.sqrt()
    if name == "sin":
        return v.sin()
    if name == "cos":
        return v.cos()
    if name == "erf":
        return v.erf()
    if name == "softplus":
        return (1 + v.exp()).log()
    if name == "mish":
        return v * (1 + v.exp()).log().tanh()
    if name == "elu":
        return v if x >= 0 else v.exp() - 1
    raise ValueError(f"unknown built-in function {name!r}")


def _arb_to_fractions(ball) -> tuple[Fraction, Fraction]:
    """Convert a flint.arb ball to a sound closed Fraction interval [lo, hi]."""
    mid = Fraction(ball.mid().str(45, radius=False))
    rad_val = float(ball.rad())
    pad = Fraction.from_float(rad_val * 1.05) + Fraction(1, 10**40)
    return mid - pad, mid + pad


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
    """Fast float64 evaluation of a built-in function (for search guidance)."""
    if name == "exp2":
        return math.exp2(x)
    if name == "exp":
        return math.exp(x)
    if name == "log2":
        return math.log2(x)
    if name == "log":
        return math.log(x)
    if name in ("sigmoid", "sigmoid_fwd"):
        return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))
    if name == "sigmoid_bwd":
        s = eval_builtin_f64("sigmoid", x)
        return s * (1.0 - s)
    if name in ("tanh", "tanh_fwd"):
        return math.tanh(x)
    if name == "tanh_bwd":
        t = math.tanh(x)
        return 1.0 - t * t
    if name in ("silu", "swish", "swish_fwd"):
        return x * eval_builtin_f64("sigmoid", x)
    if name in ("silu_bwd", "swish_bwd"):
        s = eval_builtin_f64("sigmoid", x)
        return s * (1.0 + x * (1.0 - s))
    if name in ("gelu", "gelu_fwd"):
        return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))
    if name == "gelu_bwd":
        phi = 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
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
        return math.log1p(math.exp(x)) if x < 30.0 else x + math.log1p(math.exp(-x))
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
        return _arb_to_fractions(_eval_arb(name, x))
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
    "exp2": math.exp2,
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


def compile_math_expr(expr: str) -> Callable[[float], float]:
    """Compile a restricted mathematical expression in variable `x` safely via AST."""
    tree = ast.parse(expr, mode="eval")

    def _check(node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            _check(node.body)
        elif isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise ValueError("only numeric constants are allowed in expressions")
        elif isinstance(node, ast.Name):
            if node.id != "x" and node.id not in _SAFE_CONSTS:
                raise ValueError(f"unsupported identifier {node.id!r} in expression")
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in (ast.UAdd, ast.USub):
                raise ValueError("unsupported unary operator")
            _check(node.operand)
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow):
                raise ValueError("unsupported binary operator")
            _check(node.left)
            _check(node.right)
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise ValueError("unsupported function call in expression")
            if node.keywords or len(node.args) != 1:
                raise ValueError("built-in math functions take exactly one positional argument")
            _check(node.args[0])
        elif isinstance(node, ast.IfExp):
            _check(node.test)
            _check(node.body)
            _check(node.orelse)
        elif isinstance(node, ast.Compare):
            if len(node.ops) != 1 or type(node.ops[0]) not in (
                ast.Lt,
                ast.LtE,
                ast.Gt,
                ast.GtE,
                ast.Eq,
                ast.NotEq,
            ):
                raise ValueError("unsupported comparison in expression")
            _check(node.left)
            _check(node.comparators[0])
        else:
            raise ValueError(f"disallowed syntax node {type(node).__name__} in expression")  # noqa: TRY004

    _check(tree)
    code = compile(tree, "<fma-exact-expr>", "eval")
    env = {**_SAFE_FUNCS, **_SAFE_CONSTS}

    def _fn(x: float) -> float:
        return float(eval(code, {"__builtins__": {}}, {**env, "x": float(x)}))

    return _fn
