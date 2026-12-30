"""Independent FMA1 checker. Requires only python-flint and the standard library."""
from concurrent.futures import ProcessPoolExecutor
from functools import cache, lru_cache
from pathlib import Path
import json
import struct
import sys
import time
import zlib
from flint import arb, ctx

ROOT = Path(__file__).resolve().parents[1]
FORMATS = {"bf16": (7, 127, 32640), "fp16": (10, 15, 31744),
           "e4m3": (3, 7, 127), "e5m2": (2, 15, 124)}


def check(ok):
    if not ok:
        raise ValueError("invalid certificate")


def verify(path):
    start = time.perf_counter()
    ctx.dps = 80
    data = path.read_bytes()
    if not data.startswith(b"FMA1 "):
        decoder = zlib.decompressobj()
        data = decoder.decompress(data)
        check(decoder.eof and not decoder.unused_data)
    header, tree = data.split(b"\n", 1)
    magic, fmt, shape, order, a, count, coeffs, mono, name, worst, split = header.decode().split()
    a, count, mono, worst, split = map(int, (a, count, mono, worst, split))
    p, bias, limit = FORMATS[fmt]
    sign = 128 if limit < 128 else 32768
    # All numbers are signed integers in units of one minimum subnormal.
    shift = bias + p - 1
    one = 1 << shift
    pos = [((i % (1 << p)) + ((1 << p) if i >> p else 0)) << max(0, (i >> p) - 1)
           for i in range(limit)]
    cap = pos[-1]
    values = pos + [-v for v in reversed(pos)]  # Python negative indices are ordinals -limit..-1

    def decode(x):
        u = x & (sign - 1)
        check(0 <= x < 2 * sign and u < limit)
        return -pos[u] if x >= sign else pos[u]

    c = list(map(decode, map(int, coeffs.split(","))))
    n = len(c)
    b = a + count - 1
    two = shape == "free_offset"
    centered = name == "sigmoid_fwd"
    tanh = name == "tanh_fwd"
    check(magic == "FMA1" and order in ("horner", "estrin") and mono in (0, 1))
    check(not mono or centered)
    check(0 <= a <= b < limit and (0 < split <= b if two else split == 0))
    if name == "exp2":
        check(shape == "exp2_unit" and order == "horner" and n in (2, 3))
        check(a == 0 and b + 1 == bias << p)
    elif centered:
        check(fmt == "bf16" and a == 0 and pos[b] == 6 * one and order == "horner")
        check((two and mono and n == 6) or (shape == "centered_odd" and n == 3))
    elif tanh:
        check(fmt == "bf16" and shape == "tanh_capped" and order == "horner")
        check(n in (3, 4) and a == 0 and pos[b] * 4 == 11 * one)
    else:
        check(shape == "general_horner" and fmt == "bf16" and n in (3, 4))
        if name == "rsqrt":
            check(pos[a] == one and pos[b + 1] == 4 * one)
        else:
            check(name in ("sin", "cos") and a == 0 and pos[b]/one < arb.pi()/2 < pos[b+1]/one)

    checking_winner = True

    @lru_cache(65536)
    def fma(x, y, z):
        v = x * y + (z << shift)
        k = max(shift, abs(v).bit_length() - p - 1)
        q, r = divmod(abs(v), 1 << k)
        half = 1 << (k - 1)
        if r > half or (r == half and q % 2):
            q += 1
        rounded = q << (k - shift)
        # Saturation extends the finite-intermediate problem monotonically.
        if rounded > cap:
            check(not checking_winner or fmt == "e4m3")
            rounded = cap
        return -rounded if v < 0 else rounded

    def evaluate(u, cs, offset=False, negative=False, signed=False):
        x = pos[u]
        if order == "horner":
            h = cs[-1]
            for j in range(len(cs)-2, -1, -1):
                h = fma(x, h, cs[j])
        else:
            high = cs[2] if n == 3 else fma(x, cs[3], cs[2])
            h = fma(fma(x, x, 0), high, fma(x, cs[1], cs[0]))
        if centered and not signed:
            scale = one if offset else x
            return fma(-scale if negative else scale, h, one//2)
        if tanh:
            return fma(x, h, 0)  # signed value before abs and cap
        return fma(x, h, one) if name == "exp2" else h

    @cache
    def target(x):
        u = x & (sign-1)
        check(a <= u <= b and (centered or tanh or x < sign))
        v = arb(decode(x) / one)
        if centered:
            return 1 / (1 + (-v).exp())
        if name == "rsqrt":
            return 1 / v.sqrt()
        if name == "exp2":
            return (v * arb(2).log()).exp()
        return {"sin": v.sin, "cos": v.cos, "tanh_fwd": v.tanh}[name]()

    def output(x):
        u = x & (sign-1)
        right = two and u >= split
        y = evaluate(u, c[3:] if right else c[:3] if two else c, right, x >= sign)
        if tanh:
            return min(abs(y), one) * (-1 if x >= sign else 1)
        return y

    best = output(worst)
    error = abs(target(worst) - best / one)

    def tie(x, y):
        return (x == worst and y == best) or (x == (worst ^ sign) and
                ((centered and y + best == one) or (tanh and y == -best)))

    previous = -cap
    for x in (list(range(sign+b, sign+a-1, -1)) if centered or tanh else []) + list(range(a, b+1)):
        y = output(x)
        check(not mono or y >= previous)
        previous = y
        check(abs(target(x) - y/one) <= error or tie(x, y))
    checking_winner = False

    @lru_cache(65536)
    def excluded(x, y, lower):
        gap = y/one - target(x) if lower else target(x) - y/one
        return gap >= error or (gap > 0 and tie(x, y))

    low, high = [-limit]*n, [limit-1]*n
    left, right = [-cap]*n, [cap]*n
    if two:
        low.append(0)  # zero denotes the independent cubics split at x=0
        high.append(b)
        left.append(0)
        right.append(b)

    def corner(x, upper):
        u = x & (sign-1)
        check(a <= u <= b and 0 <= x < 2*sign and (centered or x < sign))
        cs = right if upper != (x >= sign) else left
        if two and low[n] == 0:
            check(high[n] == 0 and x < sign)
            return evaluate(u, cs[:4], signed=True)
        offset = two and u >= high[n]
        if two:
            check(offset or u < low[n])  # assignment constant over split range
            cs = cs[3:6] if offset else cs[:3]
        return evaluate(u, cs, offset, x >= sign)

    def assign(index, ords, corner_values, v):
        ords[index] = v
        corner_values[index] = v if index == n else values[v]

    forward = conflicts = 0

    def visit(i):
        nonlocal forward, conflicts
        tag, x = struct.unpack_from("<BH", tree, i)
        if tag == 128:
            l, h = corner(x, False), corner(x, True)
            if tanh:
                l, h = (0 if l <= 0 <= h else min(abs(l), abs(h), one)), min(one, max(abs(l), abs(h)))
            check(excluded(x, l, True) or excluded(x, h, False))
            forward += 1
            return i+3
        if tag == 129:
            y, = struct.unpack_from("<H", tree, i+3)
            check(mono and decode(x) < decode(y) and corner(x, False) > corner(y, True))
            conflicts += 1
            return i+5
        check(tag < len(low))
        mid = x if x < 32768 else x-65536
        l, h = low[tag], high[tag]
        check(l <= mid < h)
        assign(tag, high, right, mid)
        end = visit(i+3)
        assign(tag, high, right, h)
        assign(tag, low, left, mid+1)
        end = visit(end)
        assign(tag, low, left, l)
        return end

    check(visit(0) == len(tree))
    degree = 3 if two else n if centered or tanh or name == "exp2" else n-1
    suffix = "offset" if two else order + ("_mono" if mono else "")
    return dict(file=path.name, task=f"{name}_{fmt}_d{degree}_{suffix}",
                bytes=path.stat().st_size, leaves=forward+conflicts,
                forward=forward, conflicts=conflicts, error=error.str(24, radius=False),
                seconds=round(time.perf_counter()-start, 4))


def run(files):
    check(len(files) > 0)
    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(6, len(files))) as pool:
        rows = list(pool.map(verify, files))
    if not sys.argv[1:]:
        expected = {f"exp2_{fmt}_d{d}_horner" for fmt in FORMATS for d in (2, 3)
                    if fmt != "e5m2" or d == 2}
        expected |= {f"rsqrt_bf16_d{d}_{k}" for d in (2, 3) for k in ("horner", "estrin")}
        expected |= {f"{k}_bf16_d3_horner" for k in ("tanh_fwd", "sigmoid_fwd", "sin", "cos")}
        expected |= {"sigmoid_fwd_bf16_d3_offset", "sigmoid_fwd_bf16_d3_horner_mono",
                     "tanh_fwd_bf16_d4_horner"}
        check(expected == {row["task"] for row in rows})
        check(all(row["file"] == row["task"] + ".cert" for row in rows))
    result = dict(certificates=rows, wall_s=round(time.perf_counter()-t, 4))
    print(json.dumps(result, indent=2))
    return result


def self_test():
    """Run six negative corruption tests against an exported monotone certificate."""
    import tempfile
    sample = ROOT / "results" / "certs" / "sigmoid_fwd_bf16_d3_offset.cert"
    raw = zlib.decompress(sample.read_bytes())
    header, tree = raw.split(b"\n", 1)
    cases = [
        ("truncated", zlib.compress(raw[:-10])),
        ("trailing_data", sample.read_bytes() + b"\x00"),
        ("invalid_midpoint", zlib.compress(header + b"\n" + struct.pack("<BH", 0, 32767) + tree[3:])),
        ("false_forward_leaf", zlib.compress(header + b"\n" + struct.pack("<BH", 128, 0))),
        ("false_mono_leaf", zlib.compress(header + b"\n" + struct.pack("<BHH", 129, 0, 1))),
        ("unknown_tag", zlib.compress(header + b"\n" + struct.pack("<BH", 250, 0))),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for label, payload in cases:
            p = Path(tmp) / f"{label}.cert"
            p.write_bytes(payload)
            try:
                verify(p)
            except (ValueError, zlib.error, struct.error):
                continue
            raise AssertionError(f"negative test {label} unexpectedly passed")
    print(json.dumps(dict(negative_tests=len(cases), rejected=len(cases))))


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        run(list(map(Path, sys.argv[1:])) or sorted((ROOT/"results/certs").glob("*.cert")))
