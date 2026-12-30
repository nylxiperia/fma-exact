"""Wire protocol, domains, native metrics, and rigorous strict-better goals."""
import json
import math
import os
import subprocess
import time
from functools import cache
from pathlib import Path

import numpy as np
from flint import arb

from .oracle import FORMATS, F, truth

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "target" / "release" / ("fma-exact.exe" if os.name == "nt" else "fma-exact")
REF = json.loads((ROOT / "benchmarks/reference/sollya_device_bf16.json").read_text())["families"]
SUMMARY = ROOT / "results/phase1_summary.json"
GLOBAL = "PROVEN_GLOBAL_OPTIMAL"
BOX = "PROVEN_OPTIMAL_IN_BOX"
INC = "IMPROVED_INCUMBENT"


def build():
    subprocess.run(["cargo", "build", "--release", "--offline"], cwd=ROOT, check=True)


def bits(c):
    return [int(x, 16) for x in c]


def csv(c):
    return ",".join(map(str, c))


@cache
def lookup(f):
    vals = np.full(f.sign * 2, np.nan)
    pos = np.array([float(f.value(i)) for i in range(f.limit)])
    vals[:f.limit] = pos
    vals[f.sign:f.sign + f.limit] = -pos
    return vals, np.concatenate((-pos[::-1], pos))


def config(suite, name, degree, fmt="bf16", tree="horner", mono=False, split=None):
    f = FORMATS[fmt]
    start = 0
    if suite in ("A", "B"):
        ref = REF[name]["D" + str(degree)]
        shape = ref["shape"]
        if name == "tanh_fwd":
            shape = "tanh_capped"
        if shape in ("gelu_forward", "swish_composed"):
            shape = "x_times_centered_odd"
        end = f.rn(F(ref["clamp"]))
    elif name == "rsqrt":
        start, end, shape = f.one, f.rn(F(4)) - 1, "general_horner"
    elif name == "exp2":
        end = f.one - 1
        shape = "exp2_unit" if tree == "horner" else "general_horner"
    else:
        end = int(np.searchsorted(lookup(f)[0][:f.limit], math.pi / 2)) - 1
        shape = "general_horner"
    return dict(suite=suite, name=name, degree=degree, format=fmt, shape=shape, tree=tree,
                start=start, end=end, monotone=mono, split=split)


class Task:
    def __init__(self, spec):
        self.spec = spec
        self.f = f = FORMATS[spec["format"]]
        self.start, self.end = spec["start"], spec["end"]
        self.n = self.end - self.start + 1
        self.sides = 2 if spec["suite"] != "C" else 1
        self.pin = spec["tree"] == "estrin" and spec["name"] == "exp2"
        self.vals, self.ordered = lookup(f)
        self.split = None if spec["split"] is None else f.rn(F(spec["split"]))
        self.command = [str(BIN), "", spec["format"], spec["shape"], spec["tree"],
                        str(self.start), str(self.n)]
        self.balls = [truth(spec["name"], float(sign * v))
                      for v in self.vals[self.start:self.end + 1]
                      for sign in (1, -1)[:self.sides]]
        self.y = np.zeros((self.n, 2), dtype="<f8")
        self.y[:, :self.sides] = np.array(list(map(float, self.balls))).reshape(self.n, -1)

    def encode(self, c):
        return [f"0x{x:0{2 if self.f.sign == 128 else 4}x}" for x in c]

    def quantize(self, c):
        return [self.f.rn(F(str(x))) for x in c]

    def replay(self, c):
        cmd = self.command.copy()
        cmd[1] = "replay"
        if self.split is None:
            cmd.append(csv(c))
        else:
            k = len(c) // 2
            cmd.extend([csv(c[:k]), str(self.split), csv(c[k:])])
        raw = subprocess.check_output(cmd, input=b"")
        return np.frombuffer(raw, dtype="<u2").reshape(self.n, 2)[:, :self.sides]

    def metrics(self, c, native=None):
        if native is None:
            native = self.replay(c)
        v = self.vals[native]
        if not np.isfinite(v).all():
            raise ArithmeticError("nonfinite replay")
        seq = np.concatenate((v[::-1, 1], v[:, 0])) if self.sides == 2 else v[:, 0]
        decreases = int(np.count_nonzero(np.diff(seq) < 0))
        # Compare enclosures on every input. Keep one exact maximizer
        # candidate to handle its own strict inequality in goals().
        errors = [abs(float(x) - y) for x, y in zip(v.flat, self.balls)]
        k = max(range(len(errors)), key=lambda i: errors[i].upper())
        bound = errors[k]
        i, side = divmod(k, self.sides)
        arg = (i + self.start) | (side * self.f.sign)
        m = dict(bits=self.encode(c), error=float(bound), error_arb=bound.str(24, radius=False),
                 decreases=decreases, worst_input=self.encode([arg])[0])
        possible_ties = [(j, float(v.flat[j])) for j, e in enumerate(errors)
                         if j != k and not e <= bound]
        return m, (bound, k, float(v.flat[k]), possible_ties)

    def goals(self, witness):
        """Superset of all strict improvements. Audit each excluded boundary
        against Arb. A tied output at the defining witness cannot improve
        that witness. For a non-exact tied ball, also include the endpoint
        unless this witness is proved maximal (or ties by symmetry).
        """
        bound, k, val, possible_ties = witness
        y = self.y[:, :self.sides].flatten()
        v = self.ordered
        m = len(v)
        lo = np.searchsorted(v, y - float(bound), side="right")
        hi = np.searchsorted(v, y + float(bound), side="left") - 1
        # An interval can be empty between two native values. The proof
        # requires excluding only values known >= the true maximum error.
        # Prove that the defining error is maximal, resolving exact ties
        # by analytic symmetry of the target functions.
        out = np.empty((self.n, 2, 2), dtype="<i4")
        out[:] = [-self.f.limit, self.f.limit - 1]
        name = self.spec["name"]

        def tied(i, value):
            if i == k:
                return value == val
            if self.sides == 1 or i // 2 != k // 2:
                return False
            if name in ("sigmoid_bwd", "tanh_bwd"):
                return value == val
            if name == "tanh_fwd":
                return value == -val
            if name in ("swish_fwd", "gelu_fwd"):
                x = self.vals[self.start + k // 2] * (1 if k % 2 == 0 else -1)
                return F(float(val)) - F(float(value)) == F(float(x))
            return F(float(value)) + F(float(val)) == 1

        if not all(tied(j, x) for j, x in possible_ties):
            raise ArithmeticError("Arb could not separate maximum errors")
        # At the worst input only that identical error may be excluded
        # without a strict Arb separation. Apply the same symmetry rules
        # to the other signed input at this magnitude.
        for i, target in enumerate(self.balls):
            a, b = int(lo[i]), int(hi[i])
            while a > 0:
                x = float(v[a - 1])
                if target - x >= bound or tied(i, x):
                    break
                a -= 1
            while b + 1 < m:
                x = float(v[b + 1])
                if x - target >= bound or tied(i, x):
                    break
                b += 1
            # Binary64 subtraction can put the defining value just
            # inside the estimated interval. Remove exact ties too.
            while a <= b and tied(i, float(v[a])):
                a += 1
            while b >= a and tied(i, float(v[b])):
                b -= 1
            out[i // self.sides, i % self.sides] = a - self.f.limit, b - self.f.limit
        return out

    def call(self, op, seeds, ms, threads, radius=65536, goals=None):
        cmd = self.command.copy()
        cmd[1] = op
        cmd += ["/".join(map(csv, seeds)), str(ms), str(threads), str(radius),
                str(int(self.spec["monotone"])), str(int(self.pin))]
        if self.split is not None:
            cmd.append(str(self.split))
        t = time.perf_counter()
        raw = subprocess.check_output(cmd, input=(self.y if goals is None else goals).tobytes())
        status, nodes, result = raw.decode().split(maxsplit=2)
        c = json.loads(result)
        log = dict(op=op, budget_ms=ms, wall_s=round(time.perf_counter() - t, 6),
                   status=status, nodes=int(nodes), radius=radius if radius < 65536 else None,
                   centers=[self.encode(a) for a in seeds])
        return c, log

