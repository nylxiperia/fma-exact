"""Standalone zero-dependency verifier for FMA1 Level-3 certificates and exact replay."""

from __future__ import annotations

import math
import struct
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, lru_cache
from pathlib import Path

from .builtins import (
    BUILTIN_FUNCTIONS,
    COMPLEMENT_SYMMETRIC_FUNCTIONS,
    ODD_SYMMETRIC_FUNCTIONS,
    eval_builtin_interval,
)

_FORMATS = {
    "bf16": (7, 127, 32640),
    "fp16": (10, 15, 31744),
    "e4m3": (3, 7, 127),
    "e5m2": (2, 15, 124),
}
CERT_SUPPORTED_SHAPES: frozenset[str] = frozenset(
    {"general_horner", "exp2_unit", "centered_odd", "free_offset", "tanh_capped"}
)
_MAX_DECOMPRESSED_BYTES = 256 * 1024 * 1024  # 256 MiB decompression cap


def frac_to_float_down(q: Fraction) -> float:
    """Round an exact Fraction downward toward -inf into a binary64 float."""
    f = float(q)
    if not math.isfinite(f):
        return f
    if Fraction.from_float(f) > q:
        return math.nextafter(f, -math.inf)
    return f


def frac_to_float_up(q: Fraction) -> float:
    """Round an exact Fraction upward toward +inf into a binary64 float."""
    f = float(q)
    if not math.isfinite(f):
        return f
    if Fraction.from_float(f) < q:
        return math.nextafter(f, math.inf)
    return f


@cache
def _exact_value(fraction: int, bias: int, sign: int, limit: int, a: int) -> Fraction:
    if a < 0 or a >= 2 * sign:
        raise ValueError(f"encoding 0x{a:x} exceeds format bit width")
    m = a & (sign - 1)
    if m >= limit:
        raise ValueError(f"non-finite encoding 0x{a:x}")
    unit = 1 << fraction
    e, b = divmod(m, unit)
    mant = b + (unit if e else 0)
    power = max(e, 1) - bias - fraction
    return Fraction(
        (-mant if a & sign else mant) << max(power, 0),
        1 << max(-power, 0),
    )


@dataclass(frozen=True)
class ExactFormat:
    """Pure-Python exact rational arithmetic model of a low-precision float format."""

    name: str
    fraction: int
    bias: int
    sign: int
    limit: int

    def mag(self, a: int) -> int:
        return a & (self.sign - 1)

    @property
    def one(self) -> int:
        return self.bias << self.fraction

    @property
    def half(self) -> int:
        return self.one - (1 << self.fraction)

    def value(self, a: int) -> Fraction:
        return _exact_value(self.fraction, self.bias, self.sign, self.limit, a)

    def rn(self, x: Fraction, negative_zero: bool = False) -> int:
        if not x:
            return self.sign if negative_zero else 0
        n, d = abs(x.numerator), x.denominator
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

    def fma(self, a: int, b: int, c: int) -> int:
        aa, bb, cc = self.mag(a), self.mag(b), self.mag(c)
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
        return self.rn(p + self.value(c), not p and bool(sign) and c == self.sign)

    def mul(self, a: int, b: int) -> int:
        return self.fma(a, b, (a ^ b) & self.sign)

    def eval_schedule(
        self,
        shape: str,
        tree: str,
        clamp: int,
        coeffs: tuple[int, ...] | list[int],
        x: int,
        *,
        split: int | None = None,
        right_coeffs: tuple[int, ...] | list[int] | None = None,
    ) -> int:
        sign = x & self.sign
        u = x if shape in ("general_horner", "exp2_unit") else min(self.mag(x), clamp)
        use_right = False
        if split is not None and right_coeffs is not None:
            key = u
            ord_key = key if key < self.sign else self.sign - 1 - key
            ord_split = split if split < self.sign else self.sign - 1 - split
            use_right = ord_key >= ord_split or (self.mag(key) == 0 and self.mag(split) == 0)
            c = right_coeffs if use_right else coeffs
        else:
            c = coeffs
        if tree == "horner":
            h = c[-1]
            for a in reversed(c[:-1]):
                h = self.fma(u, h, a)
        else:
            u2 = self.mul(u, u)
            low = self.fma(u, c[1], c[0])
            high = c[2] if len(c) == 3 else self.fma(u, c[3], c[2])
            if len(c) == 5:
                high = self.fma(u2, c[4], high)
            h = self.fma(u2, high, low)
        if shape in ("general_horner", "even"):
            return h
        if shape == "exp2_unit":
            return self.fma(u, h, self.one)
        if shape == "odd_factorized":
            return self.mag(self.mul(u, h)) | sign
        if shape == "tanh_capped":
            a = self.mag(self.mul(u, h))
            return sign | (min(a, self.one) if a < self.limit else a)
        if shape == "centered_odd":
            return self.fma(u | sign, h, self.half)
        if shape == "free_offset":
            if split is not None and right_coeffs is not None and not use_right:
                return self.fma(u | sign, h, self.half)
            return self.fma(self.one | sign, h, self.half)
        if shape == "x_times_centered_odd":
            if self.mag(x) > clamp:
                return x if sign == 0 else 0
            return self.mul(x, self.fma(x, h, self.half))
        raise ValueError(f"unsupported shape {shape!r}")


EXACT_FORMATS: dict[str, ExactFormat] = {
    f.name: f
    for f in (
        ExactFormat("bf16", 7, 127, 32768, 32640),
        ExactFormat("fp16", 10, 15, 32768, 31744),
        ExactFormat("e4m3", 3, 7, 128, 127),
        ExactFormat("e5m2", 2, 15, 128, 124),
    )
}


def _check(ok: bool, msg: str = "invalid certificate") -> None:
    if not ok:
        raise ValueError(msg)


def verify_cert(
    cert: bytes | str | Path,
    *,
    interval_fn: Callable[[Fraction], tuple[Fraction, Fraction]] | None = None,
    use_flint: bool | None = None,
) -> dict[str, object]:
    """Independently verify a Level-3 `FMA1` certificate (raw or zlib-compressed).

    Requires zero third-party packages; uses `python-flint` when installed (unless
    `use_flint=False`) and falls back to 60-digit outward-rounded Decimal intervals.
    """
    start_t = time.perf_counter()
    if isinstance(cert, (str, Path)):
        p_obj = Path(cert)
        raw_input = p_obj.read_bytes()
        label = p_obj.name
    else:
        raw_input = bytes(cert)
        label = "<memory>"

    data = raw_input
    if not data.startswith(b"FMA1 "):
        decoder = zlib.decompressobj()
        data = decoder.decompress(data, _MAX_DECOMPRESSED_BYTES)
        _check(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail, "corrupt or oversized zlib stream")

    _check(b"\n" in data, "missing FMA1 header newline")
    header, tree = data.split(b"\n", 1)
    parts = header.decode("ascii").split()
    _check(len(parts) == 11, "malformed FMA1 header")
    magic, fmt, shape, order, a_s, count_s, coeffs_s, mono_s, name, worst_s, split_s = parts
    a, count, mono, worst, split = map(int, (a_s, count_s, mono_s, worst_s, split_s))
    _check(magic == "FMA1", "invalid FMA1 magic")
    _check(fmt in _FORMATS, f"unsupported format {fmt!r}")
    _check(shape in CERT_SUPPORTED_SHAPES, f"unsupported FMA1 shape {shape!r}")
    _check(order in ("horner", "estrin"), f"unsupported tree {order!r}")
    _check(mono in (0, 1), "invalid mono flag")
    _check(count > 0, "empty certificate domain")

    p, bias, limit = _FORMATS[fmt]
    ef = EXACT_FORMATS[fmt]
    sign = 128 if limit < 128 else 32768
    shift = bias + p - 1
    one = 1 << shift
    pos = [
        ((i % (1 << p)) + ((1 << p) if i >> p else 0)) << max(0, (i >> p) - 1)
        for i in range(limit)
    ]
    cap = pos[-1]
    values = pos + [-v for v in reversed(pos)]

    def decode(x: int) -> int:
        u = x & (sign - 1)
        _check(0 <= x < 2 * sign and u < limit, "non-finite encoding in certificate")
        return -pos[u] if x >= sign else pos[u]

    raw_coeffs = tuple(int(v) for v in coeffs_s.split(","))
    c = [decode(v) for v in raw_coeffs]
    n = len(c)
    b = a + count - 1
    two = shape == "free_offset"
    centered = shape in ("centered_odd", "free_offset")
    tanh = shape == "tanh_capped"
    exp2 = shape == "exp2_unit"

    _check(0 <= a <= b < limit, "invalid domain bounds")
    _check((a < split <= b) if two else (split == 0), "invalid split")
    _check(not mono or centered, "monotone FMA1 certs require centered_odd or free_offset")
    if two:
        _check(n == 6 and order == "horner" and mono == 1, "free_offset requires 6 Horner coeffs with mono=1")
    else:
        _check(2 <= n <= 4, f"unsupported coefficient count {n}")
        if order == "estrin":
            _check(n in (3, 4), f"Estrin certificate requires 3 or 4 coefficients (got {n})")
            _check(ef.mul(b, b) < limit, "Estrin domain x^2 overflows format")

    # Validate defining worst witness encoding BEFORE calling output(worst).
    w_mag = worst & (sign - 1)
    _check(0 <= worst < 2 * sign and a <= w_mag <= b, "worst encoding outside certificate domain")
    _check(centered or tanh or worst < sign, "signed worst encoding invalid for nonnegative shape")

    if interval_fn is None:
        _check(name in BUILTIN_FUNCTIONS, f"unknown target function {name!r}; pass interval_fn")

    # Opposite-sign symmetry ties are ONLY mathematically sound for proven built-in identities.
    allow_complement_tie = interval_fn is None and centered and name in COMPLEMENT_SYMMETRIC_FUNCTIONS
    allow_odd_tie = interval_fn is None and tanh and name in ODD_SYMMETRIC_FUNCTIONS

    checking_winner = True

    @lru_cache(65536)
    def fma(x: int, y: int, z: int) -> int:
        v = x * y + (z << shift)
        k = max(shift, abs(v).bit_length() - p - 1)
        q, r = divmod(abs(v), 1 << k)
        half = 1 << (k - 1)
        if r > half or (r == half and q % 2):
            q += 1
        rounded = q << (k - shift)
        if rounded > cap:
            _check(not checking_winner or fmt == "e4m3", "winner overflowed")
            rounded = cap
        return -rounded if v < 0 else rounded

    def evaluate(
        u: int,
        cs: list[int],
        offset: bool = False,
        negative: bool = False,
        signed: bool = False,
    ) -> int:
        x = pos[u]
        if order == "horner":
            h = cs[-1]
            for j in range(len(cs) - 2, -1, -1):
                h = fma(x, h, cs[j])
        else:
            high = cs[2] if len(cs) == 3 else fma(x, cs[3], cs[2])
            h = fma(fma(x, x, 0), high, fma(x, cs[1], cs[0]))
        if centered and not signed:
            scale = one if offset else x
            return fma(-scale if negative else scale, h, one // 2)
        if tanh:
            return fma(x, h, 0)
        return fma(x, h, one) if exp2 else h

    @cache
    def target_iv(x: int) -> tuple[Fraction, Fraction]:
        u = x & (sign - 1)
        _check(0 <= x < 2 * sign and a <= u <= b and (centered or tanh or x < sign), "input out of certificate domain")
        xf = Fraction(decode(x), one)
        if interval_fn is not None:
            res = interval_fn(xf)
            _check(isinstance(res, tuple) and len(res) == 2, "interval_fn must return (Fraction, Fraction)")
            lo, hi = res
            _check(isinstance(lo, Fraction) and isinstance(hi, Fraction) and lo <= hi, "invalid target interval")
            return lo, hi
        return eval_builtin_interval(name, xf, use_flint=use_flint)

    def output(x: int) -> int:
        u = x & (sign - 1)
        right = two and u >= split
        y = evaluate(u, c[3:] if right else c[:3] if two else c, right, x >= sign)
        if tanh:
            return min(abs(y), one) * (-1 if x >= sign else 1)
        return y

    best = output(worst)
    best_f = Fraction(best, one)
    w_lo, w_hi = target_iv(worst)
    if best_f >= w_hi:
        err_lo = best_f - w_hi
        err_hi = best_f - w_lo
    elif best_f <= w_lo:
        err_lo = w_lo - best_f
        err_hi = w_hi - best_f
    else:
        err_lo = Fraction(0)
        err_hi = max(best_f - w_lo, w_hi - best_f)

    def symmetric_tie(x: int, y: int) -> bool:
        if x == worst and y == best:
            return True
        if x == (worst ^ sign):
            if allow_complement_tie and y + best == one:
                return True
            if allow_odd_tie and y == -best:
                return True
        return False

    previous = -cap
    domain_xs = (
        list(range(sign + b, sign + a - 1, -1)) if (centered or tanh) else []
    ) + list(range(a, b + 1))

    # Establish whether `worst` is mathematically proven to attain the maximum error
    # across all non-tied points (required for sound witness-tie elimination).
    strict_witness = True
    for x in domain_xs:
        y = output(x)
        _check(not mono or y >= previous, "winner violates monotonicity")
        previous = y
        if symmetric_tie(x, y):
            continue
        yf = Fraction(y, one)
        t_lo, t_hi = target_iv(x)
        max_dist = max(abs(yf - t_lo), abs(yf - t_hi))
        _check(max_dist <= err_hi, "winner exceeds claimed worst error")
        if max_dist > err_lo:
            strict_witness = False

    checking_winner = False

    @lru_cache(65536)
    def excluded(x: int, y: int, lower: bool) -> bool:
        yf = Fraction(y, one)
        t_lo, t_hi = target_iv(x)
        gap_lo = (yf - t_hi) if lower else (t_lo - yf)
        if gap_lo >= err_hi:
            return True
        return strict_witness and gap_lo > 0 and symmetric_tie(x, y)

    low, high = [-limit] * n, [limit - 1] * n
    left, right = [-cap] * n, [cap] * n
    if two:
        low.append(0)
        high.append(b)
        left.append(0)
        right.append(b)

    def corner(x: int, upper: bool) -> int:
        u = x & (sign - 1)
        _check(a <= u <= b and 0 <= x < 2 * sign and (centered or x < sign), "invalid leaf input")
        cs = right if upper != (x >= sign) else left
        if two and low[n] == 0:
            _check(high[n] == 0 and x < sign, "invalid signed split box")
            return evaluate(u, cs[:4], signed=True)
        offset = two and u >= high[n]
        if two:
            _check(offset or u < low[n], "split straddles input")
            cs = cs[3:6] if offset else cs[:3]
        return evaluate(u, cs, offset, x >= sign)

    def assign(index: int, ords: list[int], corner_values: list[int], v: int) -> None:
        ords[index] = v
        corner_values[index] = v if index == n else values[v]

    # Iterative preorder DFS avoids Python recursion-depth exhaustion on deep trees.
    forward = 0
    conflicts = 0
    pos_idx = 0
    tree_len = len(tree)
    # Stack frames: (phase, tag, old_l, old_h, mid)
    # phase 0: descend left child, then switch to right child; phase 1: restore after right child
    stack: list[tuple[int, int, int, int, int]] = []
    while True:
        _check(pos_idx + 3 <= tree_len, "truncated certificate tree")
        tag, x = struct.unpack_from("<BH", tree, pos_idx)
        if tag == 128:
            a_val, b_val = corner(x, False), corner(x, True)
            if tanh:
                l_val = 0 if a_val <= 0 <= b_val else min(abs(a_val), abs(b_val), one)
                h_val = min(one, max(abs(a_val), abs(b_val)))
            else:
                l_val, h_val = a_val, b_val
            _check(excluded(x, l_val, True) or excluded(x, h_val, False), "forward leaf not excluded")
            forward += 1
            pos_idx += 3
        elif tag == 129:
            _check(pos_idx + 5 <= tree_len, "truncated monotone conflict leaf")
            (y,) = struct.unpack_from("<H", tree, pos_idx + 3)
            _check(
                mono and decode(x) < decode(y) and corner(x, False) > corner(y, True),
                "monotone conflict leaf invalid",
            )
            conflicts += 1
            pos_idx += 5
        else:
            _check(tag < len(low), f"unknown split tag {tag}")
            mid = x if x < 32768 else x - 65536
            l_ord, h_ord = low[tag], high[tag]
            _check(l_ord <= mid < h_ord, "invalid split midpoint")
            assign(tag, high, right, mid)
            stack.append((0, tag, l_ord, h_ord, mid))
            pos_idx += 3
            continue

        # Finished a subtree; unwind stack until we enter a pending right child or finish.
        while stack:
            phase, tag, l_ord, h_ord, mid = stack.pop()
            if phase == 0:
                assign(tag, high, right, h_ord)
                assign(tag, low, left, mid + 1)
                stack.append((1, tag, l_ord, h_ord, mid))
                break
            assign(tag, low, left, l_ord)
        else:
            break

    _check(pos_idx == tree_len, "trailing bytes in certificate tree")
    return {
        "ok": True,
        "file": label,
        "format": fmt,
        "shape": shape,
        "tree": order,
        "function": name if interval_fn is None else "<custom_interval>",
        "header_name": name,
        "oracle_mode": "builtin" if interval_fn is None else "custom_interval",
        "start": a,
        "count": count,
        "coeffs": raw_coeffs,
        "split": split,
        "worst": worst,
        "monotone": bool(mono),
        "bytes": len(raw_input),
        "leaves": forward + conflicts,
        "forward": forward,
        "conflicts": conflicts,
        "error": frac_to_float_up(err_hi),
        "error_bounds": (frac_to_float_down(err_lo), frac_to_float_up(err_hi)),
        "error_bounds_exact": (err_lo, err_hi),
        "seconds": round(time.perf_counter() - start_t, 4),
    }
