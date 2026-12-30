"""Rebuild the Phase 2 schedules, strict-better goals and proof streams."""
from pathlib import Path
import sys
import subprocess
import time
import json
import zlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from fma_exact.bench import BIN, ROOT, SUMMARY, Task, config, build, bits, csv

CERTS = ROOT / "results/certs"
OFFSET = bits("3e91 bd62 3b63 3e7c 3dbb bc06".split())
SIGNED = bits("3ee6 3e0c 3c55 3a4f 3f0a 3e68 bd31 3b52".split())


def sigmoid(signed=False):
    spec = config("B", "sigmoid_fwd", 3, mono=True, split=0 if signed else 2.25)
    spec["shape"] = "general_horner" if signed else "free_offset"
    return Task(spec), SIGNED if signed else OFFSET


def tasks():
    for r in json.loads(SUMMARY.read_text())["rows"]:
        name, d, fmt, tree = (r[k] for k in ("name", "degree", "format", "tree"))
        if r["split"] is not None or r.get("reused"):
            continue
        if name in ("sigmoid_fwd", "tanh_fwd"):
            if d != 3 and not (name == "tanh_fwd" and d == 4):
                continue
        elif name == "exp2":
            if d > 3 or tree != "horner":
                continue
        elif name == "rsqrt":
            if fmt != "bf16":
                continue
        elif name in ("sin", "cos"):
            if d != 3 or tree != "horner":
                continue
        else:
            continue
        key = f"{name}_{fmt}_d{d}_{tree}" + ("_mono" if r["monotone"] else "")
        yield key, r, bits(r["winner"]["bits"])
    yield "sigmoid_fwd_bf16_d3_offset", sigmoid()[0].spec, OFFSET


def export(key, spec, c):
    t = Task(spec)
    m, witness = t.metrics(c)
    if spec["monotone"] and m["decreases"]:
        raise ValueError(m)
    g = t.goals(witness)
    cmd = t.command.copy()
    cmd[1] = "certify"
    cmd += [csv(c), str(int(spec["monotone"])), spec["name"], str(int(m["worst_input"],16)),
            str(t.split or 0)]
    if t.split:
        cmd.append(str(0x400a))
    start = time.perf_counter()
    raw = subprocess.check_output(cmd, input=g.tobytes())
    compressed = zlib.compress(raw)
    (CERTS / (key + ".cert")).write_bytes(compressed)
    print(key, len(raw), len(compressed), round(time.perf_counter()-start, 3), flush=True)


def generate():
    directory = ROOT / "generated"
    directory.mkdir(exist_ok=True)
    for kind, filename in (("ptx", "ptx_kernels.ptx"), ("triton", "triton_kernels.py")):
        (directory / filename).write_bytes(subprocess.check_output([BIN, "emit-" + kind]))


def search():
    """Repeat discovery at the winning split and check the signed-cubic box."""
    t, c = sigmoid()
    initial = t.quantize([.125, 0, 0, .5, 0, 0])
    found, opt = t.call("opt", [initial], 30000, 12)
    m, witness = t.metrics(c)
    opt["result"] = t.metrics(found)[0]
    if opt["result"]["decreases"] or opt["result"]["error"] != m["error"]:
        raise RuntimeError(opt)
    _, proof = t.call("prove", [c], 30000, 12, goals=t.goals(witness))
    if proof["status"] != "UNSAT":
        raise RuntimeError(proof)
    differences = np.abs(t.vals[t.replay(c)].sum(axis=1) - 1)
    offset = dict(winner=m, split=t.spec["split"], samples=t.n*2, optimization=opt,
                  proof_at_split=proof, split_cut="0x400a", nonempty_splits=t.end,
                  status="PROVEN_GLOBAL_OPTIMAL",
                  complement_failures=int(np.count_nonzero(differences)),
                  complement_max_gap=float(differences.max()))
    # For x=-u<0, -P(-u) has increasing target and negated even coefficients.
    # Reflection of each ordinal interval is exact, preserving closed box radii.
    t, c = sigmoid(True)
    m, witness = t.metrics(c)
    g = t.goals(witness)
    neg = [v ^ 0x8000 if i % 2 == 0 else v for i, v in enumerate(c[:4])]
    negative = Task(dict(t.spec, split=None, start=1))
    g[:, 0, :] = -1 - g[:, 1, ::-1]
    _, box = negative.call("prove", [neg], 30000, 12, 96, g[1:])
    if box["status"] != "UNSAT" or m["decreases"]:
        raise RuntimeError(box)
    signed = dict(winner=m, split=0, samples=t.n*2, radius=96,
                  status="PROVEN_OPTIMAL_IN_BOX", negative_side_proof=box)
    return dict(free_offset=offset, signed_cubic=signed)


if __name__ == "__main__":
    build()
    if sys.argv[1:] == ["--search"]:
        print(json.dumps(search(), indent=2))
        sys.exit()
    generate()
    CERTS.mkdir(exist_ok=True)
    for key, spec, c in tasks():
        if not sys.argv[1:] or any(arg in key for arg in sys.argv[1:]):
            export(key, spec, c)
