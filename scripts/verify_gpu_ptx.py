"""JIT the generated PTX and compare every in-domain bit pattern on Windows."""
import ctypes as ct
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from run_phase2 import ROOT, SUMMARY, Task, bits, build, sigmoid
from fma_exact.bench import BIN

P, U32, U64 = ct.c_void_p, ct.c_uint32, ct.c_uint64
ref = ct.byref
GENERATED = ROOT / "generated"


def programs():
    rows = json.loads(SUMMARY.read_text())["rows"]
    for key, name, fmt, degree, mono, tree in [
        ("exp2_bf16_d2", "exp2", "bf16", 2, False, "horner"),
        ("exp2_bf16_d3", "exp2", "bf16", 3, False, "horner"),
        ("exp2_fp16_d3", "exp2", "fp16", 3, False, "horner"),
        ("tanh_bf16_d4", "tanh_fwd", "bf16", 4, False, "horner"),
        ("sigmoid_bf16_d3", "sigmoid_fwd", "bf16", 3, False, "horner"),
        ("sigmoid_bf16_d3_mono", "sigmoid_fwd", "bf16", 3, True, "horner"),
        ("sin_bf16_d4_estrin", "sin", "bf16", 4, False, "estrin"),
    ]:
        row = next(r for r in rows if not r.get("reused") and r["split"] is None and
                   (r["name"], r["format"], r["degree"], r["monotone"], r["tree"]) ==
                   (name, fmt, degree, mono, tree))
        yield key, Task(row), bits(row["winner"]["bits"])
    yield "sigmoid_bf16_d3_offset", *sigmoid()
    yield "sigmoid_bf16_d3_signed", *sigmoid(True)


def oracle(task, c):
    f = task.f
    def evaluate(u):
        shape = task.spec["shape"]
        coeff = c
        if task.split == 0:
            shape = "signed_cubic"
        elif task.split is not None:
            if u < task.split:
                shape, coeff = "centered_odd", c[:3]
            else:
                coeff = c[3:]
        return f.pair(shape, task.spec["tree"], u, coeff)
    return np.array([evaluate(u) for u in range(task.start, task.end+1)], dtype="<u2")


class Driver:
    def __init__(self):
        self.lib = ct.WinDLL("nvcuda.dll")
        self.call("cuInit", 0)
        self.device = ct.c_int()
        self.call("cuDeviceGet", ref(self.device), 0)
        name = ct.create_string_buffer(256)
        self.call("cuDeviceGetName", name, len(name), self.device)
        major, minor, version = U32(), U32(), U32()
        self.call("cuDeviceComputeCapability", ref(major), ref(minor), self.device)
        self.call("cuDriverGetVersion", ref(version))
        self.info = dict(device=name.value.decode(), sm=f"sm_{major.value}{minor.value}",
                         cuda_driver=version.value)
        self.ctx = P()
        self.call("cuDevicePrimaryCtxRetain", ref(self.ctx), self.device)
        self.call("cuCtxSetCurrent", self.ctx)

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            message = ct.c_char_p()
            self.lib.cuGetErrorString(code, ref(message))
            raise RuntimeError(name, code, message.value)

    def load(self, ptx):
        module = P()
        log = ct.create_string_buffer(8192)
        # CU_JIT_ERROR_LOG_BUFFER and CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
        try:
            self.call("cuModuleLoadDataEx", ref(module), ct.c_char_p(ptx), 2,
                      (U32 * 2)(5, 6), (P * 2)(ct.addressof(log), len(log)))
        except RuntimeError as e:
            raise RuntimeError(log.value.decode()) from e
        return module

    def run(self, module, name, x):
        fn, src, dst = P(), U64(), U64()
        self.call("cuModuleGetFunction", ref(fn), module, name.encode())
        n = U32(x.size // 2)
        y = np.empty_like(x)
        self.call("cuMemAlloc_v2", ref(src), U64(x.nbytes))
        try:
            self.call("cuMemAlloc_v2", ref(dst), U64(y.nbytes))
            self.call("cuMemcpyHtoD_v2", src, P(x.ctypes.data), U64(x.nbytes))
            self.call("cuMemsetD8_v2", dst, 0xff, U64(y.nbytes))
            args = (P * 3)(*map(ct.addressof, (src, dst, n)))
            self.call("cuLaunchKernel", fn, (n.value + 127)//128, 1, 1, 128, 1, 1, 0, P(), args, P())
            self.call("cuCtxSynchronize")
            self.call("cuMemcpyDtoH_v2", P(y.ctypes.data), dst, U64(y.nbytes))
        finally:
            self.call("cuMemFree_v2", src)
            if dst.value:
                self.call("cuMemFree_v2", dst)
        return y


def verify():
    t0 = time.perf_counter()
    gpu = Driver()
    modules, results = {}, []
    try:
        triton = (GENERATED / "triton_kernels.py").read_bytes()
        if triton != subprocess.check_output([BIN, "emit-triton"]):
            raise ValueError("stale Triton artifact")
        compile(triton, "triton_kernels.py", "exec")
        for sm in ("sm_80", "sm_90", "sm_120"):
            ptx = subprocess.check_output([BIN, "emit-ptx", sm])
            if sm == "sm_80" and ptx != (GENERATED / "ptx_kernels.ptx").read_bytes():
                raise ValueError("stale PTX artifact")
            modules[sm] = gpu.load(ptx)
        for key, task, c in programs():
            cpu, expected = task.replay(c), oracle(task, c)
            np.testing.assert_array_equal(cpu, expected, err_msg=key)
            inputs = np.arange(task.start, task.end+1, dtype="<u2")[:, None]
            if task.sides == 2:
                inputs = np.column_stack([inputs, inputs | task.f.sign])
            # Pair unrelated values, exercising independent lop3 selection in both lanes.
            perm = np.random.default_rng(5070).permutation(inputs.size)
            packed = np.ascontiguousarray(inputs.ravel()[perm])
            if packed.size % 2:
                packed = np.append(packed, packed[-1:])
            for sm, module in modules.items():
                output = gpu.run(module, key, packed)[:inputs.size]
                np.testing.assert_array_equal(output, expected.ravel()[perm], err_msg=key+" "+sm)
            results.append(dict(kernel=key, inputs=inputs.size, mismatches=0, bits=task.encode(c)))
    finally:
        for module in modules.values():
            gpu.call("cuModuleUnload", module)
        gpu.call("cuCtxSetCurrent", P())
        gpu.call("cuDevicePrimaryCtxRelease_v2", gpu.device)
    return dict(**gpu.info, ptx_targets=list(modules), kernels=results,
                seconds=round(time.perf_counter()-t0, 4))


if __name__ == "__main__":
    build()
    print(json.dumps(verify(), indent=2))
