"""Independent all-input and all-tuple verification of the Phase 1 summary."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from fma_exact.bench import (BIN, BOX, FORMATS, GLOBAL, INC, REF, SUMMARY,
                             Task, bits, build, config)
from fma_exact.oracle import truth


def triples(f):
    """Exactly 10,000 each of ten finite regimes, including exact ties."""
    rng = random.Random(0x5EED + f.fraction)
    sign = lambda: rng.choice((0, f.sign))
    finite = lambda: rng.randrange(f.limit) | sign()
    unit = 1 << f.fraction
    sub = lambda: rng.randrange(unit) | sign()
    near = lambda: (f.limit - 1 - rng.randrange(unit)) | sign()
    for i in range(10000):
        yield finite(), finite(), finite()
        yield sub(), sub(), sub()
        yield sub(), finite(), sub()
        yield near(), near(), finite()
        yield sign(), finite(), sign()
        a = rng.randrange(1, f.limit) | sign()
        yield a, f.one | sign(), a ^ f.sign if i % 2 else a
        # Half an odd number of least subnormal steps.
        yield (rng.randrange(unit) * 2 + 1) | sign(), f.half | sign(), sign()
        # Normal midpoint, then perturb the same tie from either side.
        n = rng.randrange(0, max(1, unit // 6)) * 2 + 1
        a = (f.one + n) | sign()
        b = (f.one + unit // 2) | sign()
        yield a, b, sign()
        yield a, b, 1 | sign()
        yield near(), finite(), 1 | sign()


def fuzz(name):
    f = FORMATS[name]
    cases = list(triples(f))
    if len(cases) != 100000:
        raise AssertionError(name)
    # Additional exceptional inputs are separate from the rational count.
    special = [0, f.sign, f.one, 1, f.limit - 1, f.limit, f.sign | f.limit, f.sign - 1]
    cases.extend((a, b, c) for a in special for b in special for c in special)
    raw = subprocess.check_output([str(BIN), "fuzz", name],
                                  input=np.asarray(cases, dtype="<u2").tobytes())
    outputs = np.frombuffer(raw, dtype="<u2")
    for i, (case, got) in enumerate(zip(cases, outputs, strict=True)):
        expected = f.fma(*case)
        if got != expected:
            raise AssertionError((name, i, case, expected, got))
    return f"{name}: 100000/100000 rational FMAs + {len(cases)-100000} special cases"


def check(row):
    key = tuple(row[k] for k in ("suite", "name", "degree", "format", "tree", "monotone", "split"))
    spec = config(*key)
    if any(spec[k] != row[k] for k in spec):
        raise AssertionError(("domain or schedule", key))
    task = Task(spec)
    if row["samples"] != task.n * task.sides:
        raise AssertionError(("samples", key))
    if row["suite"] == "A" or row.get("reused"):
        ref = REF[row["name"]]["D" + str(row["degree"])]
        for name in ("current", "sollya"):
            expected = task.quantize(ref[name + "_coeffs"])
            if bits(row["baselines"][name]["bits"]) != expected:
                raise AssertionError((key, name, "reference bits"))
    if row["status"] not in (GLOBAL, BOX, INC):
        raise AssertionError(("status", key))
    if row["status"] == BOX:
        if not row["radius"] or row["box_center"] != row["winner"]["bits"]:
            raise AssertionError(("box", key))
    elif row["radius"] is not None:
        raise AssertionError(("radius", key))
    if not row.get("reused") and row["status"] != INC:
        proof = row["attempts"][-1]
        if (proof["op"], proof["status"], proof["radius"], proof["centers"]) != (
                "prove", "UNSAT", row["radius"], [row["winner"]["bits"]]):
            raise AssertionError(("proof log", key))
    count = points = 0
    for name, record in {**row["baselines"], "winner": row["winner"]}.items():
        c = bits(record["bits"])
        if task.pin and c[0] != task.f.one:
            raise AssertionError(("fixed c0", key))
        reference = task.replay(c)
        independent = np.empty_like(reference)
        for i, u in enumerate(range(task.start, task.end + 1)):
            coeffs = c if task.split is None else (c[:3] if u < task.split else c[3:])
            independent[i] = task.f.pair(row["shape"], row["tree"], u, coeffs)
        if not np.array_equal(reference, independent):
            i, j = np.argwhere(reference != independent)[0]
            raise AssertionError((key, name, i, j, reference[i], independent[i]))
        # Independently scan the two sides in increasing signed order.
        # The Arb maximum and the native decrease count are recomputed
        # without using the suite's metrics, lookup or goal routines.
        previous, maximum, worst = None, None, None
        decreases = 0
        f = task.f
        for j in reversed(range(task.sides)):
            indices = range(task.n - 1, -1, -1) if j else range(task.n)
            for i in indices:
                u = (task.start + i) | (j * f.sign)
                x = float(f.value(u))
                v = f.value(int(independent[i, j]))
                e = abs(truth(row["name"], x) - float(v))
                if previous is not None and previous > v:
                    decreases += 1
                previous = v
                if maximum is None or e.upper() > maximum.upper():
                    maximum = e
                if u == int(record["worst_input"], 16):
                    worst = e
        if (decreases != record["decreases"] or float(maximum) != record["error"]
                or maximum.str(24, radius=False) != record["error_arb"]
                or worst is None or not worst.overlaps(maximum)):
            raise AssertionError((key, name, maximum, decreases, record))
        if name == "winner" and row["monotone"] and decreases:
            raise AssertionError(("decreases", key))
        count += 1
        points += independent.size
    return count, points


def main():
    build()
    t = time.perf_counter()
    data = json.loads(SUMMARY.read_text())
    rows = data["rows"]
    expected = {(name, int(d[1:])) for name, ds in REF.items() for d in ds}
    actual = {(r["name"], r["degree"]) for r in rows if r["suite"] == "A"}
    from run_phase1_suite import cases_c, real_check
    def case_key(row):
        return tuple(row[k] for k in ("name", "degree", "format", "tree"))
    if (expected != actual or len(expected) != 32
            or sum(r["suite"] == "A" for r in rows) != 32
            or {case_key(r) for r in rows if r["suite"] == "C"} != {case_key(r) for r in cases_c()}
            or {r["split"] for r in rows if r["suite"] == "B"} != {None, 2.25, 2.375, 2.5, 2.75, 3.0}
            or not all(abs(data["real_replay"][k] - v) < 1.e-13 for k, v in real_check().items())):
        raise AssertionError("incomplete summary")
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 10)) as pool:
        for summary in pool.map(fuzz, FORMATS):
            print(summary, flush=True)
        counts = list(pool.map(check, rows))
    print(f"PASS: {len(rows)} rows, {sum(a for a,_ in counts)} tuples, "
          f"{sum(b for _,b in counts)} native output encodings, {time.perf_counter()-t:.3f} s")


if __name__ == "__main__":
    main()

