"""Run all Phase 1 cases, including strict-improvement UNSAT queries."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit, ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from fma_exact.bench import (REF, SUMMARY, GLOBAL, BOX, INC, Task, bits, build, config)


def real_check():
    result = {}
    for name, entries in REF.items():
        for degree, ref in entries.items():
            x = np.linspace(0, ref["clamp"], 10001)
            s = expit(x)
            y = {"sigmoid_fwd": s, "sigmoid_bwd": s * (1 - s),
                 "tanh_fwd": np.tanh(x), "tanh_bwd": 1 - np.tanh(x)**2,
                 "gelu_fwd": x * ndtr(x), "swish_fwd": x * s,
                 "swish_bwd": s + x * s * (1 - s),
                 "gelu_bwd": ndtr(x) + x * np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)}[name]
            for src in ("current", "sollya"):
                p = np.polynomial.polynomial.polyval(x, ref[src + "_coeffs"])
                if ref["shape"] != "even":
                    p *= x
                if ref["shape"] not in ("even", "odd_factorized"):
                    p += .5
                if name in ("swish_fwd", "gelu_fwd"):
                    p *= x
                if name == "tanh_fwd":
                    p = np.minimum(np.abs(p), 1.)
                e = float(np.max(abs(y - p)))
                key = f"{name}/{degree}/{src}"
                if abs(e - ref[src + "_max_error"]) > 1.e-13:
                    raise ArithmeticError(key)
                result[key] = e
    return result


def initial(task, single):
    spec = task.spec
    d, name = spec["degree"], spec["name"]
    if spec["suite"] == "A":
        r = REF[name][f"D{d}"]
        return {s: task.quantize(r[s + "_coeffs"]) for s in ("current", "sollya")}
    if spec["suite"] == "B":
        if task.split:
            return {"single_twice": single * 2}
        return {"linear": task.quantize([1 / 12, 0, 0])}
    x = np.linspace(task.vals[task.start], task.vals[task.end], 4097)
    y = {"exp2": np.exp2, "rsqrt": lambda z: 1 / np.sqrt(z),
         "sin": np.sin, "cos": np.cos}[name](x)
    mat = np.polynomial.polynomial.polyvander(x, d)
    if name == "exp2":
        c = np.linalg.lstsq(mat[:, 1:], y - 1, rcond=None)[0]
        if task.pin:
            c = np.r_[1., c]
    else:
        c = np.linalg.lstsq(mat, y, rcond=None)[0]
    return {"least_squares": task.quantize(c)}


def solve(spec, threads, single=None):
    start = time.perf_counter()
    task = Task(spec)
    seeds = initial(task, single)
    base = {k: task.metrics(v)[0] for k, v in seeds.items()}
    log = []
    d, suite = spec["degree"], spec["suite"]

    def call(op, centers, ms, radius=65536, goals=None):
        c, entry = task.call(op, centers, ms, threads, radius, goals)
        log.append(entry)
        return c, entry["status"]

    if suite == "B":
        c = next(iter(seeds.values()))
    else:
        c, _ = call("seed", list(seeds.values()), 200)
    seed = task.encode(c)
    if suite == "B":
        budget = 11000
    elif d >= 5:
        budget = 5300
    elif d == 4 and len(c) == 5:
        budget = 16000
    else:
        budget = 8000
    deadline = time.perf_counter() + budget / 1000

    def remaining():
        return max(0, int(1000 * (deadline - time.perf_counter())))

    status, radius, center = INC, None, None
    radii = ([2, 5, 12, 30, 75, 180, 450, 65536] if d >= 5 else
             [8, 64, 65536] if suite != "B" and len(c) >= 4 else [65536])
    r = radii[0]
    for r in radii:
        if remaining() < 60:
            break
        limit = int(remaining() * (.66 if d <= 4 else .57))
        if d <= 4 and suite != "B":
            limit = min(limit, 4100 if r == 65536 else 1150)
        anchor = c
        c, finished = call("opt", [anchor], limit, r)
        if finished == "TIMEOUT" and d >= 5:
            break
        if r == 65536:
            break
    # Search guides only. Re-center the proof at the actual winner.
    # Only independent, Arb-audited strict-better UNSAT gets a label.
    winner, w = task.metrics(c)
    goals = task.goals(w)
    checks = ([65536, 256, 64, 16, 4, 1] if d <= 4 else
              sorted({r, *[q for q in radii if q < r], 1}, reverse=True))
    while checks:
        r = checks.pop(0)
        share = .86 if d <= 4 else .52
        ms = max(120 if r > 1 else 500, int(remaining() * share))
        better, proof = call("prove", [c], ms, r, goals)
        if proof == "UNSAT":
            status = GLOBAL if r == 65536 else BOX
            if status == BOX:
                radius, center = r, task.encode(c)
            break
        if proof == "SAT":
            m, w2 = task.metrics(better)
            if m["error"] < winner["error"]:
                c, winner, goals = better, m, task.goals(w2)
                if remaining() > 150 or r == 1:
                    checks.insert(0, r)
    if spec["monotone"] and winner["decreases"]:
        raise AssertionError("monotonicity violation")
    if status == INC and winner["error"] >= min(t["error"] for t in base.values()):
        raise RuntimeError("no improved incumbent or proof")
    return dict(**spec, samples=task.n * task.sides, baselines=base, seed=seed,
                winner=winner, status=status, radius=radius, box_center=center,
                budget_ms=budget, attempts=log, timeouts=sum(a["status"] == "TIMEOUT" for a in log),
                wall_s=round(time.perf_counter() - start, 6))


def cases_c():
    for fmt in ("bf16", "fp16", "e4m3", "e5m2"):
        for d in ([2] if fmt == "e5m2" else [2, 3, 4] if fmt == "fp16" else [2, 3]):
            yield config("C", "exp2", d, fmt)
            if d >= 3:
                yield config("C", "exp2", d, fmt, "estrin")
    for fmt in ("bf16", "fp16"):
        for d in (2, 3):
            for tree in ("horner", "estrin"):
                yield config("C", "rsqrt", d, fmt, tree)
    for name in ("cos", "sin"):
        for d in (3, 4):
            for tree in ("horner", "estrin"):
                yield config("C", name, d, "bf16", tree)


def report(data):
    rows = data["rows"]
    lines = ["# FMA-Exact | Phase 1", "",
             f"Measured suite wall time **{data['wall_s']:.3f} s**, {data['threads']} Rust threads. "
             "Times include truth generation, search, replay and proof. Build and independent verification are separate.",
             "", "Errors are maximum absolute errors over every native input in the specified domain. "
             "Each cell with a slash gives **error / adjacent decreases** in increasing signed input order. "
             "Decreases are descriptive even for decreasing or nonmonotone targets. Equal outputs are allowed.",
             "", "Coefficients run from the lowest free power to the highest. Estrin exp2 includes the fixed 1. "
             "Box radii count ordered native encodings on each side of the listed winner, clipped to finite values. "
             "A dash denotes no box. TO counts timed-out calls, including unsuccessful wider searches. "
             "The JSON records every attempt, budget, center and node count.", ""]
    def metric(m):
        return f"{m['error']:.10g} / {m['decreases']}"
    for suite, title in zip("ABC", ("Native BF16 activations", "BF16 sigmoid D3", "Formats and schedules")):
        lines.extend([f"## Suite {suite} — {title}", ""])
        if suite == "A":
            lines += ["All 64 real-grid checks match the supplied JSON to 1e-13. Tanh uses a magnitude cap of 1 "
                      "inferred from the paper D4 real replay. Swish and GELU multiply the rounded centered result by x. "
                      "Paper and Sollya below are native replays with coefficients rounded once to BF16.", ""]
        if suite == "B":
            lines += ["Domain [−6,6]. The split selects by |x| before three FMAs. Both signed joins are constrained. "
                      "Global status is for the stated split only. The unconstrained row is reused from A.", ""]
        if suite == "C":
            lines += ["exp2 on [0,1), rsqrt on [1,4), sin and cos on [0,π/2]. LS is a quantized least-squares seed. "
                      "D2 Estrin uses RN(u²) and two FMAs.", ""]
        hdr = {"A": "Family | D | Clamp | Paper | Sollya", "B": "Mode | Split | Seed",
               "C": "Target | Format | D | Tree | LS"}[suite]
        hdr += " | FMA-Exact | Certification | R | TO | Seconds"
        lines += [hdr, " | ".join(["---"] * (hdr.count("|") + 1))]
        for r in rows:
            if r["suite"] != suite:
                continue
            d, name, b = r["degree"], r["name"], r["baselines"]
            if suite == "A":
                a = REF[name][f"D{d}"]["clamp"]
                label = f"{name} | {d} | {a} | {metric(b['current'])} | {metric(b['sollya'])}"
            elif suite == "B":
                label = ("monotone" if r["monotone"] else "free") + f" | {r['split'] or '—'} | {metric(next(iter(b.values())))}"
            else:
                label = f"{name} | {r['format']} | {d} | {r['tree']} | {metric(b['least_squares'])}"
            lines += [f"{label} | {metric(r['winner'])} | {r['status']} | {r['radius'] or '—'} | {r['timeouts']} | {r['wall_s']:.3f}"]
        lines.append("")
    lines += ["## Coefficient encodings", "", "Each split tuple lists the left three coefficients first.", "",
              "Task | Baselines | Winner", "--- | --- | ---"]
    for r in rows:
        key = f"{r['suite']} {r['name']} D{r['degree']} {r['format']} {r['tree']}"
        if r["suite"] == "B":
            key += f" mono={r['monotone']} split={r['split']}"
        base = "<br>".join(f"{k} `{' '.join(m['bits'])}`" for k, m in r["baselines"].items())
        lines.append(f"{key} | {base} | `{' '.join(r['winner']['bits'])}`")
    SUMMARY.with_name("phase1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    build()
    start = time.perf_counter()
    rows = []
    data = dict(threads=args.threads, real_replay=real_check(), rows=rows)
    single = None
    def run(spec):
        row = solve(spec, args.threads, single)
        rows.append(row)
        print(len(rows), *[row[k] for k in ("name", "format", "degree", "tree", "split", "wall_s",
                                            "status", "radius", "timeouts")], row["winner"]["error"], flush=True)
        SUMMARY.with_suffix(".tmp").write_text(json.dumps(data, indent=2))
        return row
    for name, entries in REF.items():
        for d in entries:
            run(config("A", name, int(d[1:])))
    rows.append(dict(rows[0], suite="B", reused="A/sigmoid_fwd/D3", wall_s=0., timeouts=0, attempts=[]))
    single = bits(run(config("B", "sigmoid_fwd", 3, mono=True))["winner"]["bits"])
    for split in (2.25, 2.375, 2.5, 2.75, 3.0):
        run(config("B", "sigmoid_fwd", 3, mono=True, split=split))
    for spec in cases_c():
        run(spec)
    data["wall_s"] = round(time.perf_counter() - start, 6)
    SUMMARY.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    report(data)
    SUMMARY.with_suffix(".tmp").unlink(missing_ok=True)
    print("Total seconds", data["wall_s"])


if __name__ == "__main__":
    main()

