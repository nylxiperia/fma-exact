"""High-level user-facing Python API for FMA-Exact."""

from __future__ import annotations

import math
import os
import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

from . import _core
from .builtins import (
    BUILTIN_FUNCTIONS,
    default_shape,
    eval_builtin_f64,
    eval_builtin_interval,
)
from .verify import EXACT_FORMATS, verify_cert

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


def list_formats() -> list[str]:
    return list(FORMATS)


def _hex_width(fmt: str) -> int:
    return 2 if fmt in ("e4m3", "e5m2") else 4


def _format_hex(fmt: str, bits: int) -> str:
    return f"0x{bits:0{_hex_width(fmt)}x}"


def _num_coeffs_for_degree(shape: str, degree: int) -> int:
    if shape in ("general_horner", "even"):
        return degree + 1
    return degree


def _chebyshev_seed(
    fn_f64: Callable[[float], float],
    shape: str,
    lo: float,
    hi: float,
    n_coeffs: int,
    fmt: str,
    pin_first: bool,
) -> list[int]:
    """Build a pure-Python Chebyshev polynomial seed without requiring NumPy."""
    m = max(n_coeffs + 12, 24)
    # Sample nodes on [a, b] in the inner polynomial variable u.
    a = lo if shape in ("general_horner", "exp2_unit") else max(0.0, lo)
    b = hi
    if b <= a:
        b = a + 1e-3

    xs: list[float] = []
    ys: list[float] = []
    for k in range(m):
        u = 0.5 * (a + b) + 0.5 * (b - a) * math.cos(math.pi * (k + 0.5) / m)
        if shape in ("exp2_unit", "centered_odd", "odd_factorized", "tanh_capped", "x_times_centered_odd") and abs(u) < 1e-6:
            continue
        fx = fn_f64(u)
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
        return [_core.encode_f64(fmt, 1.0 if (pin_first and i == 0) else 0.0) for i in range(n_coeffs)]

    # Solve normal equations (A^T A) c = A^T y via Gaussian elimination with partial pivoting.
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
    return [_core.encode_f64(fmt, v) for v in real_c]


@dataclass
class SynthesisResult:
    """Result of discrete native FMA synthesis (with optional Level-3 certificate)."""

    format: str
    shape: str
    tree: str
    domain: tuple[float, float]
    coeffs: list[int]
    max_error: float
    status: str
    monotone: bool
    nodes: int
    elapsed_s: float
    clamp: int
    function_name: str | None = None
    right_coeffs: list[int] | None = None
    split: int | None = None
    cert_bytes: bytes | None = None
    _input_encodings: list[int] | None = None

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
            self.coeffs,
            list(inputs),
            split=self.split,
            right_coeffs=self.right_coeffs,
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
        ef = EXACT_FORMATS[self.format]
        target_fn: Callable[[float], float] | None = None
        if isinstance(fn, str):
            target_fn = lambda v, n=fn: eval_builtin_f64(n, v)
        elif callable(fn):
            target_fn = fn
        elif self.function_name in BUILTIN_FUNCTIONS:
            n = self.function_name
            target_fn = lambda v, name=n: eval_builtin_f64(name, v)

        xs = self._input_encodings or []
        rust_outs = self.eval_bits(xs)
        worst_err = 0.0
        worst_x = xs[0] if xs else 0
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
                e = abs(float(y_frac) - target_fn(float(ef.value(x))))
                if e > worst_err:
                    worst_err = e
                    worst_x = x
        if self.monotone and decreases > 0:
            raise AssertionError(f"monotone contract violated ({decreases} decreases)")
        return {
            "ok": True,
            "checked_inputs": len(xs),
            "bit_exact_oracle_match": True,
            "decreases": decreases,
            "max_error": worst_err,
            "worst_input_hex": _format_hex(self.format, worst_x),
        }

    def verify_cert(
        self,
        *,
        interval_fn: Callable[[Fraction], tuple[Fraction, Fraction]] | None = None,
        use_flint: bool | None = None,
    ) -> dict[str, object]:
        """Independently verify the attached Level-3 `FMA1` certificate."""
        if self.cert_bytes is None:
            raise ValueError("no certificate attached; re-run synthesize(..., certify=True)")
        return verify_cert(self.cert_bytes, interval_fn=interval_fn, use_flint=use_flint)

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

    def to_ptx(
        self,
        target: str = "sm_80",
        *,
        name: str | None = None,
        include_clamp: bool = False,
    ) -> str:
        """Emit a standalone packed 2-lane PTX kernel (BF16 / FP16)."""
        cap = self.clamp if (include_clamp or self.shape == "x_times_centered_odd") else None
        return _core.emit_ptx(
            self._default_kernel_name(name),
            self.format,
            self.shape,
            self.tree,
            self.coeffs,
            target=target,
            right_coeffs=self.right_coeffs,
            split=self.split,
            clamp=cap,
        )

    def to_triton(
        self,
        *,
        name: str | None = None,
        include_clamp: bool = False,
    ) -> str:
        """Emit a Triton `@triton.jit` inline-PTX kernel (BF16 / FP16)."""
        cap = self.clamp if (include_clamp or self.shape == "x_times_centered_odd") else None
        return _core.emit_triton(
            self._default_kernel_name(name),
            self.format,
            self.shape,
            self.tree,
            self.coeffs,
            right_coeffs=self.right_coeffs,
            split=self.split,
            clamp=cap,
        )

    def to_c(
        self,
        *,
        name: str | None = None,
        include_clamp: bool = False,
    ) -> str:
        """Emit a portable C/CUDA header snippet with exact native hex bit encodings."""
        cap = self.clamp if (include_clamp or self.shape == "x_times_centered_odd") else None
        return _core.emit_c(
            self._default_kernel_name(name),
            self.format,
            self.shape,
            self.tree,
            self.coeffs,
            right_coeffs=self.right_coeffs,
            split=self.split,
            clamp=cap,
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

    # Nonnegative / symmetric shapes iterate nonnegative magnitudes start..=clamp.
    if shape in ("general_horner", "exp2_unit"):
        if lo < 0.0:
            raise ValueError(f"shape {shape!r} requires lo >= 0")
        o_lo = max(0, first_ge(lo))
        o_hi = last_le(hi)
        if o_lo > o_hi or o_hi >= limit:
            raise ValueError(f"no finite nonnegative {fmt} encodings lie inside [{lo}, {hi}]")
        xs = list(range(o_lo, o_hi + 1))
        return o_lo, o_hi, None, xs

    # Symmetric shapes (centered_odd, free_offset, odd_factorized, tanh_capped, even, x_times_centered_odd)
    hi_mag = max(abs(lo), abs(hi))
    lo_mag = 0.0 if (lo <= 0.0 <= hi) else min(abs(lo), abs(hi))
    o_lo = max(0, first_ge(lo_mag))
    o_hi = last_le(hi_mag)
    if o_lo > o_hi or o_hi >= limit:
        raise ValueError(f"no finite {fmt} magnitudes lie inside [{lo_mag}, {hi_mag}]")
    xs = list(range(sign + o_hi, sign + o_lo - 1, -1)) + list(range(o_lo, o_hi + 1))
    return o_lo, o_hi, None, xs


def _build_certified_goals(
    fmt: str,
    shape: str,
    start: int,
    clamp: int,
    worst_x: int,
    worst_y: int,
    worst_err_hi: Fraction,
    interval_fn: Callable[[Fraction], tuple[Fraction, Fraction]],
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Construct strict-improvement ordinal goal spans matching `verify_cert` exactly."""
    ef = EXACT_FORMATS[fmt]
    _, sign, _, _, _, min_ord, max_ord = _core.format_info(fmt)
    both = shape not in ("general_horner", "exp2_unit")
    centered = shape in ("centered_odd", "free_offset")
    tanh = shape == "tanh_capped"
    best_f = ef.value(worst_y)

    def is_tie(x: int, y_enc: int) -> bool:
        if x == worst_x and y_enc == worst_y:
            return True
        if x == (worst_x ^ sign):
            yf = ef.value(y_enc)
            if centered and yf + best_f == Fraction(1):
                return True
            if tanh and yf == -best_f:
                return True
        return False

    def span_for(x: int) -> tuple[int, int]:
        t_lo, t_hi = interval_fn(ef.value(x))
        # First ordinal NOT excluded on the lower side (t_lo - yf < worst_err_hi and not tie).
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
        # Last ordinal NOT excluded on the upper side (yf - t_hi < worst_err_hi and not tie).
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
        Closed real approximation interval ``(lo, hi)``.
    fmt : str
        Native target format: ``"bf16"``, ``"fp16"``, ``"e4m3"``, or ``"e5m2"``.
    degree : int
        Effective polynomial degree (for ``general_horner`` and ``even``, uses
        ``degree + 1`` coefficients; for outer-multiplied shapes such as ``exp2_unit``,
        ``centered_odd``, ``tanh_capped``, ``odd_factorized``, ``x_times_centered_odd``,
        and ``free_offset``, uses ``degree`` inner coefficients).
    shape : str
        Schedule wrapper shape, or ``"auto"`` to pick a natural schedule for ``fn``.
    tree : str
        Polynomial evaluation tree: ``"horner"`` or ``"estrin"``.
    monotone : bool
        Enforce global nondecreasing monotonicity across every discrete input in the domain.
    certify : bool
        If True and optimality is proven globally over a supported schedule, export an
        independently replayable Level-3 ``FMA1`` certificate into ``result.cert_bytes``.
    radius : int or None
        Ordinal search radius around the refined seed. ``None`` (default) searches the
        entire finite encoding space (``radius = 65536``).
    timeout : float
        Wall-clock budget in seconds.
    threads : int or None
        Worker thread count (defaults to ``min(os.cpu_count() or 1, 8)``).
    """
    t0 = time.perf_counter()
    fmt = fmt.lower()
    if fmt not in FORMATS:
        raise ValueError(f"unsupported format {fmt!r} (choose from {FORMATS})")
    if tree not in TREES:
        raise ValueError(f"unsupported tree {tree!r} (choose from {TREES})")

    fn_name: str | None = None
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

    n_coeffs = num_coeffs if num_coeffs is not None else _num_coeffs_for_degree(resolved_shape, degree)
    if not (2 <= n_coeffs <= 7):
        raise ValueError(f"resolved coefficient count {n_coeffs} outside supported range 2..7")
    if tree == "estrin" and not (3 <= n_coeffs <= 5):
        raise ValueError(f"estrin tree requires 3..5 coefficients (got {n_coeffs})")

    start, clamp, ord_start, input_xs = _domain_range(fmt, domain, resolved_shape)
    _, sign, _, _, _, _, _ = _core.format_info(fmt)
    both = resolved_shape not in ("general_horner", "exp2_unit")

    targets: list[tuple[float, float]] = []
    if ord_start is not None:
        for x in input_xs:
            targets.append((float(fn_f64(_core.decode_u16(fmt, x))), 0.0))
    else:
        for u in range(start, clamp + 1):
            t_pos = float(fn_f64(_core.decode_u16(fmt, u)))
            t_neg = float(fn_f64(_core.decode_u16(fmt, u | sign))) if both else 0.0
            targets.append((t_pos, t_neg))

    seed_list: list[list[int]]
    if seeds is not None:
        seed_list = [list(s) for s in seeds]
    else:
        cheb = _chebyshev_seed(fn_f64, resolved_shape, domain[0], domain[1], n_coeffs, fmt, pin_first)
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
    best, done, nodes = _core.optimize_search(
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
        status = "INFEASIBLE" if done else "HEURISTIC_TIMEOUT"
        return SynthesisResult(
            format=fmt,
            shape=resolved_shape,
            tree=tree,
            domain=(float(domain[0]), float(domain[1])),
            coeffs=[],
            max_error=float("inf"),
            status=status,
            monotone=monotone,
            nodes=nodes,
            elapsed_s=round(time.perf_counter() - t0, 4),
            clamp=clamp,
            function_name=fn_name,
            _input_encodings=input_xs,
        )

    # Compute exact bit-level worst error & worst input encoding.
    outs = _core.eval_schedule(fmt, resolved_shape, tree, clamp, best, input_xs)
    worst_err = 0.0
    worst_x = input_xs[0]
    worst_y = outs[0]
    ef = EXACT_FORMATS[fmt]
    worst_err_hi_frac = Fraction(0)
    for x, y in zip(input_xs, outs):
        if interval_fn is not None:
            t_lo, t_hi = interval_fn(ef.value(x))
            yf = ef.value(y)
            e_hi = max(abs(yf - t_lo), abs(yf - t_hi))
            e_f = float(e_hi)
            if e_hi > worst_err_hi_frac:
                worst_err_hi_frac = e_hi
                worst_err = e_f
                worst_x = x
                worst_y = y
        else:
            e_f = abs(_core.decode_u16(fmt, y) - float(fn_f64(_core.decode_u16(fmt, x))))
            if e_f > worst_err:
                worst_err = e_f
                worst_x = x
                worst_y = y

    if done:
        status = "PROVEN_GLOBAL_OPTIMAL" if search_radius >= 65536 else "PROVEN_BOX_OPTIMAL"
    else:
        status = "HEURISTIC_TIMEOUT"

    cert_bytes: bytes | None = None
    if certify:
        if status != "PROVEN_GLOBAL_OPTIMAL":
            raise ValueError(
                f"certify=True requires PROVEN_GLOBAL_OPTIMAL (got {status}; increase timeout or set radius=None)"
            )
        if interval_fn is None:
            raise ValueError(
                "certify=True requires a built-in function name or an explicit interval_fn(x_frac) -> (lo, hi)"
            )
        if ord_start is not None:
            raise ValueError(
                "Level-3 FMA1 certificate export currently supports nonnegative/symmetric domains (lo >= 0 or symmetric [-b, b])"
            )
        if resolved_shape not in (
            "general_horner",
            "exp2_unit",
            "centered_odd",
            "free_offset",
            "tanh_capped",
        ):
            raise ValueError(
                f"Level-3 FMA1 certificate export supports shapes general_horner, exp2_unit, "
                f"centered_odd, free_offset, and tanh_capped (got {resolved_shape!r})"
            )
        if not (2 <= len(best) <= 4):
            raise ValueError(
                f"Level-3 FMA1 certificate export supports 2..4 coefficients (got {len(best)})"
            )
        if monotone and resolved_shape not in ("centered_odd", "free_offset"):
            raise ValueError(
                "monotone Level-3 FMA1 certificate export supports centered_odd and free_offset"
            )
        goals = _build_certified_goals(
            fmt, resolved_shape, start, clamp, worst_x, worst_y, worst_err_hi_frac, interval_fn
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

    return SynthesisResult(
        format=fmt,
        shape=resolved_shape,
        tree=tree,
        domain=(float(domain[0]), float(domain[1])),
        coeffs=best,
        max_error=worst_err,
        status=status,
        monotone=monotone,
        nodes=nodes,
        elapsed_s=round(time.perf_counter() - t0, 4),
        clamp=clamp,
        function_name=fn_name,
        cert_bytes=cert_bytes,
        _input_encodings=input_xs,
    )
