"""High-level user-facing Python API for FMA-Exact."""

from __future__ import annotations

import math
import os
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from . import _core
from .builtins import (
    BUILTIN_FUNCTIONS,
    COMPLEMENT_SYMMETRIC_FUNCTIONS,
    ODD_SYMMETRIC_FUNCTIONS,
    default_shape,
    eval_builtin_f64,
    eval_builtin_interval,
)
from .verify import (
    EXACT_FORMATS,
    frac_to_float_down,
    frac_to_float_up,
    verify_cert,
)

FORMATS: tuple[str, ...] = ("bf16", "fp16", "e4m3", "e5m2")
SHAPES: tuple[str, ...] = (
    "general_horner",
    "exp2_unit",
    "even",
    "odd_factorized",
    "tanh_capped",
    "centered_odd",
    "free_offset",
    "x_times_centered_odd",
)
TREES: tuple[str, ...] = ("horner", "estrin")
_SYMMETRIC_SHAPES: frozenset[str] = frozenset(
    {"centered_odd", "free_offset", "odd_factorized", "tanh_capped", "even", "x_times_centered_odd"}
)


def list_formats() -> list[str]:
    return list(FORMATS)


def _hex_width(fmt: str) -> int:
    return 2 if fmt in ("e4m3", "e5m2") else 4


def _format_hex(fmt: str, bits: int) -> str:
    return f"0x{bits:0{_hex_width(fmt)}x}"


def _num_coeffs_for_degree(shape: str, degree: int) -> int:
    """Map the user `degree` parameter to the inner coefficient count `n`.

    Convention per shape:
    - `general_horner`, `even`: inner polynomial of degree `d` -> `d + 1` coeffs (`d` FMAs).
    - `exp2_unit`, `centered_odd`, `odd_factorized`, `tanh_capped`, `x_times_centered_odd`:
      outer multiplication by `x` or `|x|` + `d` inner coeffs (`d` FMAs for `exp2`/`centered`/`odd`).
    - `free_offset`: `d` inner coeffs (`d` FMAs total).
    Use `num_coeffs=` to specify the exact coefficient count directly.
    """
    if shape in ("general_horner", "even"):
        return degree + 1
    return degree


def _chebyshev_seed(
    fn_f64: Callable[[float], float],
    shape: str,
    input_xs: list[int],
    n_coeffs: int,
    fmt: str,
    pin_first: bool,
) -> list[int]:
    """Build a pure-Python Chebyshev polynomial seed strictly inside the discrete domain."""
    vals = [_core.decode_u16(fmt, x) for x in input_xs]
    if shape not in ("general_horner", "exp2_unit"):
        u_vals = sorted({abs(v) for v in vals})
    else:
        u_vals = sorted(set(vals))

    a, b = u_vals[0], u_vals[-1]
    if a == b:
        # Singleton domain: never evaluate fn outside [a, b].
        fx = float(fn_f64(a))
        if shape in ("general_horner", "even"):
            c0 = fx
        elif shape == "exp2_unit":
            c0 = (fx - 1.0) / a if abs(a) > 1e-12 else 0.0
        elif shape in ("odd_factorized", "tanh_capped"):
            c0 = fx / a if abs(a) > 1e-12 else 0.0
        elif shape == "centered_odd":
            c0 = (fx - 0.5) / a if abs(a) > 1e-12 else 0.0
        elif shape == "free_offset":
            c0 = fx - 0.5
        elif shape == "x_times_centered_odd":
            c0 = (fx / a - 0.5) / a if abs(a) > 1e-12 else 0.0
        else:
            c0 = fx
        if not math.isfinite(c0):
            c0 = 0.0
        seed = [0] * n_coeffs
        seed[0] = _core.encode_f64(fmt, 1.0 if pin_first else c0)
        return seed

    # Pick Chebyshev-spaced nodes from the actual discrete encodings (never outside domain).
    m = max(n_coeffs + 12, 24)
    chosen: list[float] = []
    for k in range(m):
        target_u = 0.5 * (a + b) + 0.5 * (b - a) * math.cos(math.pi * (k + 0.5) / m)
        nearest = min(u_vals, key=lambda v: abs(v - target_u))
        if nearest not in chosen:
            chosen.append(nearest)

    xs: list[float] = []
    ys: list[float] = []
    for u in chosen:
        if (
            shape in ("exp2_unit", "centered_odd", "odd_factorized", "tanh_capped", "x_times_centered_odd")
            and abs(u) < 1e-9
        ):
            continue
        fx = float(fn_f64(u))
        if shape in ("general_horner", "even"):
            y = fx
        elif shape == "exp2_unit":
            y = (fx - 1.0) / u
        elif shape in ("odd_factorized", "tanh_capped"):
            y = fx / u
        elif shape == "centered_odd":
            y = (fx - 0.5) / u
        elif shape == "free_offset":
            y = fx - 0.5
        elif shape == "x_times_centered_odd":
            y = (fx / u - 0.5) / u
        else:
            y = fx
        if math.isfinite(y):
            xs.append(u)
            ys.append(y)

    if len(xs) < n_coeffs:
        return [
            _core.encode_f64(fmt, 1.0 if (pin_first and i == 0) else 0.0)
            for i in range(n_coeffs)
        ]

    n = n_coeffs
    ata = [[0.0] * n for _ in range(n)]
    aty = [0.0] * n
    for x, y in zip(xs, ys):
        pows = [1.0] * n
        for j in range(1, n):
            pows[j] = pows[j - 1] * x
        for i in range(n):
            aty[i] += pows[i] * y
            pi = pows[i]
            row = ata[i]
            for j in range(i, n):
                row[j] += pi * pows[j]
    for i in range(n):
        for j in range(i):
            ata[i][j] = ata[j][i]
        ata[i][i] += 1e-12

    aug = [ata[i] + [aty[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-18:
            continue
        inv = 1.0 / diag
        for j in range(col, n + 1):
            aug[col][j] *= inv
        for r in range(n):
            if r != col:
                f_val = aug[r][col]
                if f_val != 0.0:
                    for j in range(col, n + 1):
                        aug[r][j] -= f_val * aug[col][j]
    real_c = [aug[i][n] for i in range(n)]
    if pin_first:
        real_c[0] = 1.0
    return [_core.encode_f64(fmt, v if math.isfinite(v) else 0.0) for v in real_c]


@dataclass(frozen=True)
class SynthesisResult:
    """Immutable result of discrete native FMA synthesis (with optional Level-3 certificate)."""

    format: str
    shape: str
    tree: str
    domain: tuple[float, float]
    coeffs: tuple[int, ...]
    max_error: float
    status: str
    monotone: bool
    nodes: int
    elapsed_s: float
    clamp: int
    start: int = 0
    count: int = 0
    pin_first: bool = False
    error_bounds: tuple[float, float] | None = None
    function_name: str | None = None
    right_coeffs: tuple[int, ...] | None = None
    split: int | None = None
    cert_bytes: bytes | None = None
    _input_encodings: tuple[int, ...] = ()

    @property
    def hex_coeffs(self) -> list[str]:
        return [_format_hex(self.format, c) for c in self.coeffs]

    @property
    def hex_right_coeffs(self) -> list[str] | None:
        if self.right_coeffs is None:
            return None
        return [_format_hex(self.format, c) for c in self.right_coeffs]

    @property
    def float_coeffs(self) -> list[float]:
        return [_core.decode_u16(self.format, c) for c in self.coeffs]

    def eval_bits(self, inputs: Sequence[int]) -> list[int]:
        """Evaluate the synthesized schedule on raw native bit encodings."""
        return _core.eval_schedule(
            self.format,
            self.shape,
            self.tree,
            self.clamp,
            list(self.coeffs),
            list(inputs),
            split=self.split,
            right_coeffs=list(self.right_coeffs) if self.right_coeffs is not None else None,
        )

    def eval(self, x: float | Sequence[float]) -> float | list[float]:
        """Evaluate the synthesized schedule on float(s) via exact native FMA semantics."""
        if isinstance(x, (int, float)):
            bx = _core.encode_f64(self.format, float(x))
            out = self.eval_bits([bx])[0]
            return _core.decode_u16(self.format, out)
        enc = [_core.encode_f64(self.format, float(v)) for v in x]
        outs = self.eval_bits(enc)
        return [_core.decode_u16(self.format, b) for b in outs]

    def verify(
        self,
        fn: str | Callable[[float], float] | None = None,
    ) -> dict[str, object]:
        """Bit-exact independent Python Fraction replay over every encoding in the domain."""
        if not self._input_encodings:
            raise ValueError("cannot verify result with empty discrete domain")
        ef = EXACT_FORMATS[self.format]
        target_fn: Callable[[float], float] | None = None
        if isinstance(fn, str):
            target_fn = lambda v, n=fn: eval_builtin_f64(n, v)
        elif callable(fn):
            target_fn = fn
        elif self.function_name in BUILTIN_FUNCTIONS:
            n = self.function_name
            target_fn = lambda v, name=n: eval_builtin_f64(name, v)

        xs = self._input_encodings
        rust_outs = self.eval_bits(xs)
        worst_err: float | None = 0.0 if target_fn is not None else None
        worst_x = xs[0]
        decreases = 0
        prev_val: Fraction | None = None
        for x, r_out in zip(xs, rust_outs):
            py_out = ef.eval_schedule(
                self.shape,
                self.tree,
                self.clamp,
                self.coeffs,
                x,
                split=self.split,
                right_coeffs=self.right_coeffs,
            )
            if py_out != r_out:
                raise AssertionError(
                    f"Rust/Python mismatch at x=0x{x:x}: rust=0x{r_out:x}, python=0x{py_out:x}"
                )
            y_frac = ef.value(py_out)
            if prev_val is not None and y_frac < prev_val:
                decreases += 1
            prev_val = y_frac
            if target_fn is not None:
                # Decode with _core.decode_u16 to preserve signed -0.0 semantics.
                t_val = float(target_fn(_core.decode_u16(self.format, x)))
                if not math.isfinite(t_val):
                    raise ValueError(f"target function returned non-finite value {t_val} at x=0x{x:x}")
                e = abs(float(y_frac) - t_val)
                if not math.isfinite(e):
                    raise ValueError(f"non-finite error at x=0x{x:x}")
                assert worst_err is not None
                if e > worst_err:
                    worst_err = e
                    worst_x = x
        if self.monotone and decreases > 0:
            raise AssertionError(f"monotone contract violated ({decreases} decreases)")
        return {
            "ok": True,
            "checked_inputs": len(xs),
            "bit_exact_oracle_match": True,
            "replay_only": target_fn is None,
            "decreases": decreases,
            "max_error": worst_err,
            "worst_input_hex": _format_hex(self.format, worst_x) if target_fn is not None else None,
        }

    def verify_cert(
        self,
        *,
        interval_fn: Callable[[Fraction], tuple[Fraction, Fraction]] | None = None,
        use_flint: bool | None = None,
    ) -> dict[str, object]:
        """Independently verify the attached Level-3 `FMA1` certificate and bind it to `self`."""
        if self.cert_bytes is None:
            raise ValueError("no certificate attached; re-run synthesize(..., certify=True)")
        info = verify_cert(self.cert_bytes, interval_fn=interval_fn, use_flint=use_flint)
        expected_coeffs = (
            self.coeffs + self.right_coeffs if self.right_coeffs is not None else self.coeffs
        )
        expected_split = self.split or 0
        if (
            info["format"] != self.format
            or info["shape"] != self.shape
            or info["tree"] != self.tree
            or info["coeffs"] != expected_coeffs
            or info["monotone"] != self.monotone
            or info["start"] != self.start
            or info["count"] != self.count
            or info["split"] != expected_split
        ):
            raise ValueError("certificate proposition does not match SynthesisResult metadata")
        return info

    def save_cert(self, path: str | Path) -> Path:
        if self.cert_bytes is None:
            raise ValueError("no certificate attached; re-run synthesize(..., certify=True)")
        p = Path(path)
        p.write_bytes(self.cert_bytes)
        return p

    def _default_kernel_name(self, name: str | None) -> str:
        if name is not None:
            return name
        base = self.function_name or "fma_poly"
        return f"{base}_{self.format}_{self.tree}"

    def _effective_clamp(self, include_clamp: bool) -> int | None:
        if self.shape in ("general_horner", "exp2_unit"):
            return None
        if include_clamp or self.shape == "x_times_centered_odd":
            return self.clamp
        return None

    def to_ptx(
        self,
        target: str = "sm_80",
        *,
        name: str | None = None,
        include_clamp: bool = True,
    ) -> str:
        """Emit a standalone packed 2-lane PTX kernel (BF16 / FP16).

        `include_clamp=True` (default) preserves exact native schedule clamping for
        symmetric shapes across all finite inputs; pass `include_clamp=False` for
        strictly in-domain-only kernels with slightly fewer instructions.
        """
        return _core.emit_ptx(
            self._default_kernel_name(name),
            self.format,
            self.shape,
            self.tree,
            list(self.coeffs),
            target=target,
            right_coeffs=list(self.right_coeffs) if self.right_coeffs is not None else None,
            split=self.split,
            clamp=self._effective_clamp(include_clamp),
        )

    def to_triton(
        self,
        *,
        name: str | None = None,
        include_clamp: bool = True,
    ) -> str:
        """Emit a Triton `@triton.jit` inline-PTX kernel (BF16 / FP16)."""
        return _core.emit_triton(
            self._default_kernel_name(name),
            self.format,
            self.shape,
            self.tree,
            list(self.coeffs),
            right_coeffs=list(self.right_coeffs) if self.right_coeffs is not None else None,
            split=self.split,
            clamp=self._effective_clamp(include_clamp),
        )

    def to_c(
        self,
        *,
        name: str | None = None,
        include_clamp: bool = True,
    ) -> str:
        """Emit a portable C/CUDA header snippet with exact native hex bit encodings."""
        return _core.emit_c(
            self._default_kernel_name(name),
            self.format,
            self.shape,
            self.tree,
            list(self.coeffs),
            right_coeffs=list(self.right_coeffs) if self.right_coeffs is not None else None,
            split=self.split,
            clamp=self._effective_clamp(include_clamp),
        )

    def summary(self) -> str:
        parts = [
            f"status={self.status}",
            f"fmt={self.format}",
            f"shape={self.shape}",
            f"tree={self.tree}",
            f"domain=[{self.domain[0]:g}, {self.domain[1]:g}]",
            f"max_err={self.max_error:.6g}",
            f"coeffs=[{', '.join(self.hex_coeffs)}]",
        ]
        if self.hex_right_coeffs is not None and self.split is not None:
            parts.append(f"split={_format_hex(self.format, self.split)}")
            parts.append(f"right=[{', '.join(self.hex_right_coeffs)}]")
        if self.monotone:
            parts.append("monotone=True")
        if self.pin_first:
            parts.append("pin_first=True")
        if self.cert_bytes is not None:
            parts.append(f"cert={len(self.cert_bytes)}B")
        parts.append(f"time={self.elapsed_s:.3f}s")
        return " ".join(parts)


def _domain_range(
    fmt: str, domain: tuple[float, float], shape: str
) -> tuple[int, int, int | None, list[int]]:
    """Map real [lo, hi] to discrete native encodings matching `Problem` invariants."""
    lo, hi = float(domain[0]), float(domain[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError(f"invalid domain {domain!r} (need finite lo <= hi)")
    _, sign, limit, _, _, min_ord, max_ord = _core.format_info(fmt)

    def first_ge(val: float) -> int:
        l_i, r_i = min_ord, max_ord + 1
        while l_i < r_i:
            m = (l_i + r_i) >> 1
            if _core.decode_u16(fmt, _core.from_ord(fmt, m)) < val:
                l_i = m + 1
            else:
                r_i = m
        return l_i

    def last_le(val: float) -> int:
        l_i, r_i = min_ord - 1, max_ord
        while l_i < r_i:
            m = (l_i + r_i + 1) >> 1
            if _core.decode_u16(fmt, _core.from_ord(fmt, m)) <= val:
                l_i = m
            else:
                r_i = m - 1
        return l_i

    if shape == "general_horner" and lo < 0.0:
        o_lo = first_ge(lo)
        o_hi = last_le(hi)
        if o_lo > o_hi:
            raise ValueError(f"no finite {fmt} encodings lie inside [{lo}, {hi}]")
        xs = [_core.from_ord(fmt, o) for o in range(o_lo, o_hi + 1)]
        clamp = max(x & (sign - 1) for x in xs)
        return 0, clamp, o_lo, xs

    if shape in ("general_horner", "exp2_unit"):
        if lo < 0.0:
            raise ValueError(f"shape {shape!r} requires lo >= 0")
        o_lo = max(0, first_ge(lo))
        o_hi = last_le(hi)
        if o_lo > o_hi or o_hi >= limit:
            raise ValueError(f"no finite nonnegative {fmt} encodings lie inside [{lo}, {hi}]")
        xs = list(range(o_lo, o_hi + 1))
        return o_lo, o_hi, None, xs

    # Symmetric shapes require an explicitly symmetric domain [-b, b] (or [0, 0]).
    if not math.isclose(-lo, hi, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"symmetric shape {shape!r} requires a symmetric domain (-b, b) "
            f"(got {domain!r}; use shape='general_horner' for asymmetric domains)"
        )
    hi_mag = abs(hi)
    o_lo = 0
    o_hi = last_le(hi_mag)
    if o_lo > o_hi or o_hi >= limit:
        raise ValueError(f"no finite {fmt} magnitudes lie inside [0, {hi_mag}]")
    xs = list(range(sign + o_hi, sign + o_lo - 1, -1)) + list(range(o_lo, o_hi + 1))
    return o_lo, o_hi, None, xs


def _checked_interval(
    interval_fn: Callable[[Fraction], tuple[Fraction, Fraction]], x: Fraction
) -> tuple[Fraction, Fraction]:
    res = interval_fn(x)
    if not (isinstance(res, tuple) and len(res) == 2):
        raise ValueError("interval_fn must return a (Fraction, Fraction) tuple")
    lo, hi = res
    if not (isinstance(lo, Fraction) and isinstance(hi, Fraction)) or lo > hi:
        raise ValueError(f"invalid interval ({lo!r}, {hi!r}) returned by interval_fn")
    return lo, hi


def _evaluate_interval_error(
    fmt: str,
    shape: str,
    tree: str,
    clamp: int,
    coeffs: Sequence[int],
    input_xs: list[int],
    interval_fn: Callable[[Fraction], tuple[Fraction, Fraction]],
    *,
    allow_complement_tie: bool,
    allow_odd_tie: bool,
) -> tuple[int, int, Fraction, Fraction, bool]:
    """Compute exact (worst_x, worst_y, err_lo, err_hi, strict_witness) under interval_fn."""
    ef = EXACT_FORMATS[fmt]
    _, sign, _, _, _, _, _ = _core.format_info(fmt)
    outs = _core.eval_schedule(fmt, shape, tree, clamp, list(coeffs), input_xs)

    rows: list[tuple[int, int, Fraction, Fraction]] = []
    worst_idx = 0
    worst_hi = Fraction(-1)
    for idx, (x, y) in enumerate(zip(input_xs, outs)):
        t_lo, t_hi = _checked_interval(interval_fn, ef.value(x))
        yf = ef.value(y)
        if yf >= t_hi:
            e_lo, e_hi = yf - t_hi, yf - t_lo
        elif yf <= t_lo:
            e_lo, e_hi = t_lo - yf, t_hi - yf
        else:
            e_lo, e_hi = Fraction(0), max(yf - t_lo, t_hi - yf)
        rows.append((x, y, e_lo, e_hi))
        if e_hi > worst_hi:
            worst_hi = e_hi
            worst_idx = idx

    worst_x, worst_y, err_lo, err_hi = rows[worst_idx]
    best_f = ef.value(worst_y)
    strict_witness = True
    for x, y, _, e_hi in rows:
        if x == worst_x and y == worst_y:
            continue
        if x == (worst_x ^ sign):
            yf = ef.value(y)
            if (allow_complement_tie and yf + best_f == Fraction(1)) or (
                allow_odd_tie and yf == -best_f
            ):
                continue
        if e_hi > err_lo:
            strict_witness = False
            break
    return worst_x, worst_y, err_lo, err_hi, strict_witness


def _build_certified_goals(
    fmt: str,
    shape: str,
    start: int,
    clamp: int,
    ord_start: int | None,
    input_xs: list[int],
    worst_x: int,
    worst_y: int,
    worst_err_hi: Fraction,
    interval_fn: Callable[[Fraction], tuple[Fraction, Fraction]],
    *,
    strict_witness: bool,
    allow_complement_tie: bool,
    allow_odd_tie: bool,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Construct strict-improvement ordinal goal spans matching `verify_cert` exactly."""
    ef = EXACT_FORMATS[fmt]
    _, sign, _, _, _, min_ord, max_ord = _core.format_info(fmt)
    both = shape not in ("general_horner", "exp2_unit")
    best_f = ef.value(worst_y)

    def is_tie(x: int, y_enc: int) -> bool:
        if not strict_witness:
            return False
        if x == worst_x and y_enc == worst_y:
            return True
        if x == (worst_x ^ sign):
            yf = ef.value(y_enc)
            if allow_complement_tie and yf + best_f == Fraction(1):
                return True
            if allow_odd_tie and yf == -best_f:
                return True
        return False

    def span_for(x: int) -> tuple[int, int]:
        t_lo, t_hi = _checked_interval(interval_fn, ef.value(x))
        l_i, r_i = min_ord, max_ord + 1
        while l_i < r_i:
            m = (l_i + r_i) >> 1
            y_enc = _core.from_ord(fmt, m)
            yf = ef.value(y_enc)
            if (t_lo - yf >= worst_err_hi) or (t_lo > yf and is_tie(x, y_enc)):
                l_i = m + 1
            else:
                r_i = m
        g_lo = l_i
        l_i, r_i = min_ord - 1, max_ord
        while l_i < r_i:
            m = (l_i + r_i + 1) >> 1
            y_enc = _core.from_ord(fmt, m)
            yf = ef.value(y_enc)
            if (yf - t_hi >= worst_err_hi) or (yf > t_hi and is_tie(x, y_enc)):
                r_i = m - 1
            else:
                l_i = m
        g_hi = l_i
        return (g_lo, g_hi)

    goals: list[tuple[tuple[int, int], tuple[int, int]]] = []
    if ord_start is not None:
        for x in input_xs:
            goals.append((span_for(x), (min_ord, max_ord)))
    else:
        for u in range(start, clamp + 1):
            g_pos = span_for(u)
            g_neg = span_for(u | sign) if both else (min_ord, max_ord)
            goals.append((g_pos, g_neg))
    return goals


def synthesize(
    fn: str | Callable[[float], float],
    domain: tuple[float, float],
    fmt: str = "bf16",
    degree: int = 3,
    *,
    shape: str = "auto",
    tree: str = "horner",
    monotone: bool = False,
    certify: bool = False,
    num_coeffs: int | None = None,
    radius: int | None = None,
    timeout: float = 30.0,
    threads: int | None = None,
    pin_first: bool = False,
    seeds: Sequence[Sequence[int]] | None = None,
    interval_fn: Callable[[Fraction], tuple[Fraction, Fraction]] | None = None,
    compress_cert: bool = True,
    use_flint: bool | None = None,
) -> SynthesisResult:
    """Synthesize a discrete minimax optimal native low-precision FMA polynomial program.

    Parameters
    ----------
    fn : str or callable
        Built-in function name (e.g. ``"exp2"``, ``"sigmoid"``, ``"tanh"``, ``"gelu"``,
        ``"silu"``, ``"rsqrt"``, ``"sin"``, ``"cos"``, ``"softplus"``) or any Python
        ``Callable[[float], float]``.
    domain : (float, float)
        Closed real approximation interval ``(lo, hi)``. Symmetric shapes require ``lo == -hi``.
    fmt : str
        Native target format: ``"bf16"``, ``"fp16"``, ``"e4m3"``, or ``"e5m2"``.
    degree : int
        Coefficient-count parameter: ``general_horner`` and ``even`` use ``degree + 1``
        coefficients; outer-wrapped shapes use ``degree`` inner coefficients. Pass
        ``num_coeffs=`` to specify the exact coefficient count directly.
    shape : str
        Schedule wrapper shape, or ``"auto"`` to pick a natural schedule for ``fn``.
    tree : str
        Polynomial evaluation tree: ``"horner"`` or ``"estrin"``.
    monotone : bool
        Enforce global nondecreasing monotonicity across every discrete input in the domain.
    certify : bool
        If True and optimality is rigorously proven over a supported schedule, export and
        self-verify an independent Level-3 ``FMA1`` certificate into ``result.cert_bytes``.
    radius : int or None
        Ordinal search radius around the refined seed. ``None`` (default) searches the
        entire finite encoding space (``radius = 65536``).
    timeout : float
        Wall-clock budget in seconds for the Rust search/proof stages.
    threads : int or None
        Worker thread count (defaults to ``min(os.cpu_count() or 1, 8)``).
    """
    t0 = time.perf_counter()
    fmt = fmt.lower()
    if fmt not in FORMATS:
        raise ValueError(f"unsupported format {fmt!r} (choose from {FORMATS})")
    if tree not in TREES:
        raise ValueError(f"unsupported tree {tree!r} (choose from {TREES})")
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError(f"timeout must be finite and positive (got {timeout!r})")

    fn_name: str | None = None
    custom_interval = interval_fn is not None
    if isinstance(fn, str):
        if fn not in BUILTIN_FUNCTIONS:
            raise ValueError(f"unknown built-in function {fn!r}")
        fn_name = fn
        fn_f64: Callable[[float], float] = lambda x, n=fn: eval_builtin_f64(n, x)
        if interval_fn is None:
            interval_fn = lambda xf, n=fn, uf=use_flint: eval_builtin_interval(
                n, xf, use_flint=uf
            )
    elif callable(fn):
        fn_f64 = fn
    else:
        raise TypeError("fn must be a built-in function name or a callable")

    resolved_shape = default_shape(fn_name, domain) if shape == "auto" else shape
    if resolved_shape not in SHAPES:
        raise ValueError(f"unsupported shape {resolved_shape!r} (choose from {SHAPES})")

    n_coeffs = (
        num_coeffs if num_coeffs is not None else _num_coeffs_for_degree(resolved_shape, degree)
    )
    if not (2 <= n_coeffs <= 7):
        raise ValueError(f"resolved coefficient count {n_coeffs} outside supported range 2..7")
    if tree == "estrin" and not (3 <= n_coeffs <= 5):
        raise ValueError(f"estrin tree requires 3..5 coefficients (got {n_coeffs})")

    # Upfront certification contract validation so unsupported requests fail fast.
    if certify:
        if pin_first:
            raise ValueError("certify=True is not supported with pin_first=True")
        if interval_fn is None:
            raise ValueError(
                "certify=True requires a built-in function name or an explicit interval_fn(x_frac) -> (lo, hi)"
            )
        if resolved_shape not in ("general_horner", "exp2_unit", "centered_odd", "tanh_capped"):
            raise ValueError(
                f"single-piece Level-3 FMA1 certification supports general_horner, exp2_unit, "
                f"centered_odd, and tanh_capped (got {resolved_shape!r})"
            )
        if not (2 <= n_coeffs <= 4) or (tree == "estrin" and n_coeffs not in (3, 4)):
            raise ValueError(
                f"Level-3 FMA1 certificate export supports 2..4 Horner (or 3..4 Estrin) coeffs (got {n_coeffs})"
            )
        if monotone and resolved_shape != "centered_odd":
            raise ValueError("monotone single-piece FMA1 certificate export supports centered_odd")

    start, clamp, ord_start, input_xs = _domain_range(fmt, domain, resolved_shape)
    if certify and ord_start is not None:
        raise ValueError(
            "Level-3 FMA1 certificate export currently supports nonnegative or symmetric domains"
        )

    _, sign, limit, _, _, _, _ = _core.format_info(fmt)
    both = resolved_shape not in ("general_horner", "exp2_unit")

    targets: list[tuple[float, float]] = []
    if ord_start is not None:
        for x in input_xs:
            tv = float(fn_f64(_core.decode_u16(fmt, x)))
            if not math.isfinite(tv):
                raise ValueError(f"target function returned non-finite value {tv} at x=0x{x:x}")
            targets.append((tv, 0.0))
    else:
        for u in range(start, clamp + 1):
            t_pos = float(fn_f64(_core.decode_u16(fmt, u)))
            if not math.isfinite(t_pos):
                raise ValueError(f"target function returned non-finite value {t_pos} at x=0x{u:x}")
            if both:
                t_neg = float(fn_f64(_core.decode_u16(fmt, u | sign)))
                if not math.isfinite(t_neg):
                    raise ValueError(
                        f"target function returned non-finite value {t_neg} at x=0x{u | sign:x}"
                    )
            else:
                t_neg = 0.0
            targets.append((t_pos, t_neg))

    seed_list: list[list[int]]
    if seeds is not None:
        if not seeds:
            raise ValueError("seeds cannot be empty when explicitly provided")
        seed_list = []
        first_c0: int | None = None
        for s_vec in seeds:
            sv = [int(v) for v in s_vec]
            if len(sv) != n_coeffs:
                raise ValueError(
                    f"each seed must have length {n_coeffs} matching the requested schedule (got {len(sv)})"
                )
            for v in sv:
                if v < 0 or v >= 2 * sign or (v & (sign - 1)) >= limit:
                    raise ValueError(f"seed coefficient 0x{v:x} is not a finite {fmt} encoding")
            if pin_first:
                if first_c0 is None:
                    first_c0 = sv[0]
                elif sv[0] != first_c0:
                    raise ValueError("all seeds must share identical c[0] when pin_first=True")
            seed_list.append(sv)
    else:
        cheb = _chebyshev_seed(fn_f64, resolved_shape, input_xs, n_coeffs, fmt, pin_first)
        zero_seed = [
            _core.encode_f64(fmt, 1.0 if (pin_first and i == 0) else 0.0)
            for i in range(n_coeffs)
        ]
        seed_list = [cheb, zero_seed] if cheb != zero_seed else [cheb]

    total_ms = max(50, int(timeout * 1000))
    seed_ms = max(25, min(total_ms // 5, 2500))
    refined = _core.seed_search(
        fmt,
        resolved_shape,
        tree,
        start,
        clamp,
        targets,
        seed_list,
        seed_ms,
        mono=monotone,
        fixed_first=pin_first,
        ord_start=ord_start,
    )
    if not refined:
        refined = seed_list[0]

    rem_ms = max(25, total_ms - int((time.perf_counter() - t0) * 1000))
    search_radius = 65536 if radius is None else int(radius)
    n_threads = threads if threads is not None else min(os.cpu_count() or 1, 8)
    best, f64_done, nodes = _core.optimize_search(
        fmt,
        resolved_shape,
        tree,
        start,
        clamp,
        targets,
        refined,
        search_radius,
        n_threads,
        rem_ms,
        mono=monotone,
        fixed_first=pin_first,
        split=None,
        ord_start=ord_start,
    )

    if not best:
        status = "INFEASIBLE" if f64_done else "HEURISTIC_TIMEOUT"
        if certify:
            raise ValueError(f"certify=True failed because synthesis ended with status={status}")
        return SynthesisResult(
            format=fmt,
            shape=resolved_shape,
            tree=tree,
            domain=(float(domain[0]), float(domain[1])),
            coeffs=(),
            max_error=float("inf"),
            status=status,
            monotone=monotone,
            nodes=nodes,
            elapsed_s=round(time.perf_counter() - t0, 4),
            clamp=clamp,
            start=start,
            count=len(targets),
            pin_first=pin_first,
            function_name=fn_name,
            _input_encodings=tuple(input_xs),
        )

    allow_complement_tie = (
        not custom_interval and fn_name in COMPLEMENT_SYMMETRIC_FUNCTIONS
    )
    allow_odd_tie = (
        not custom_interval and fn_name in ODD_SYMMETRIC_FUNCTIONS
    )

    # Rigorous interval certification loop (separating binary64 guidance from mathematical proof).
    error_bounds: tuple[float, float] | None = None
    cert_bytes: bytes | None = None
    if interval_fn is not None and f64_done:
        iv_cache: dict[Fraction, tuple[Fraction, Fraction]] = {}

        def cached_iv(xf: Fraction) -> tuple[Fraction, Fraction]:
            hit = iv_cache.get(xf)
            if hit is None:
                hit = _checked_interval(interval_fn, xf)
                iv_cache[xf] = hit
            return hit

        proved_unsat = False
        seen: set[tuple[int, ...]] = {tuple(best)}
        proof_iters = 0
        while True:
            worst_x, worst_y, err_lo, err_hi, strict_witness = _evaluate_interval_error(
                fmt,
                resolved_shape,
                tree,
                clamp,
                best,
                input_xs,
                cached_iv,
                allow_complement_tie=allow_complement_tie,
                allow_odd_tie=allow_odd_tie,
            )
            rem_proof_ms = total_ms - int((time.perf_counter() - t0) * 1000)
            if rem_proof_ms <= 0:
                if proof_iters == 0:
                    rem_proof_ms = 250  # single grace call after fast search
                else:
                    break
            proof_iters += 1
            goals = _build_certified_goals(
                fmt,
                resolved_shape,
                start,
                clamp,
                ord_start,
                input_xs,
                worst_x,
                worst_y,
                err_hi,
                cached_iv,
                strict_witness=strict_witness,
                allow_complement_tie=allow_complement_tie,
                allow_odd_tie=allow_odd_tie,
            )
            tag, witness, p_nodes = _core.prove_search(
                fmt,
                resolved_shape,
                tree,
                start,
                clamp,
                goals,
                best,
                search_radius,
                n_threads,
                rem_proof_ms,
                mono=monotone,
                fixed_first=pin_first,
                split=None,
                ord_start=ord_start,
            )
            nodes += p_nodes
            if tag == "UNSAT":
                proved_unsat = True
                break
            if tag == "SAT" and witness:
                w_key = tuple(witness)
                if w_key in seen or proof_iters >= 256:
                    break
                seen.add(w_key)
                best = witness
                continue
            break

        worst_err = frac_to_float_up(err_hi)
        error_bounds = (frac_to_float_down(err_lo), frac_to_float_up(err_hi))
        if proved_unsat:
            status = (
                "PROVEN_GLOBAL_OPTIMAL"
                if (search_radius >= 65536 and not pin_first)
                else "PROVEN_OPTIMAL_IN_BOX"
            )
        else:
            status = "HEURISTIC_TIMEOUT"

        if certify:
            if status != "PROVEN_GLOBAL_OPTIMAL":
                raise ValueError(
                    f"certify=True requires PROVEN_GLOBAL_OPTIMAL (got {status}; "
                    f"increase timeout, remove radius bound, or check exact-tie ambiguity)"
                )
            raw_cert = _core.export_cert_bytes(
                fmt,
                resolved_shape,
                tree,
                start,
                clamp,
                goals,
                best,
                monotone,
                fn_name or "custom",
                worst_x,
                split=0,
                cut=None,
            )
            cert_bytes = zlib.compress(raw_cert, level=9) if compress_cert else raw_cert
            verify_cert(
                cert_bytes,
                interval_fn=cached_iv if custom_interval else None,
                use_flint=use_flint,
            )
    else:
        # Pure float64 user callback, or binary64 search timed out before proof phase.
        if certify:
            raise ValueError(
                "certify=True requires search completion with a certified interval oracle "
                "(search ended in HEURISTIC_TIMEOUT; increase timeout)"
            )
        outs = _core.eval_schedule(fmt, resolved_shape, tree, clamp, best, input_xs)
        worst_err = 0.0
        for x, y in zip(input_xs, outs):
            e_f = abs(_core.decode_u16(fmt, y) - float(fn_f64(_core.decode_u16(fmt, x))))
            worst_err = max(worst_err, e_f)
        if f64_done:
            status = (
                "PROVEN_F64_GLOBAL"
                if (search_radius >= 65536 and not pin_first)
                else "PROVEN_F64_IN_BOX"
            )
        else:
            status = "HEURISTIC_TIMEOUT"

    return SynthesisResult(
        format=fmt,
        shape=resolved_shape,
        tree=tree,
        domain=(float(domain[0]), float(domain[1])),
        coeffs=tuple(best),
        max_error=worst_err,
        status=status,
        monotone=monotone,
        nodes=nodes,
        elapsed_s=round(time.perf_counter() - t0, 4),
        clamp=clamp,
        start=start,
        count=len(targets),
        pin_first=pin_first,
        error_bounds=error_bounds,
        function_name=fn_name,
        cert_bytes=cert_bytes,
        _input_encodings=tuple(input_xs),
    )
