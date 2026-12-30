"""Pure-operator RTX 5070 PTX microbenchmark: certified FMA-Exact vs FP32 SFU with packed 16-bit I/O."""
import ctypes as ct
import json
import re
import statistics
import time

import numpy as np
from verify_gpu_ptx import Driver, GENERATED, P, ROOT, U32, U64, ref

OUT = ROOT / "results" / "gpu_microbench.json"

# Baseline: FP32 scalar SFU with packed 16-bit I/O (not packed low-precision approx instructions).
SFU_BODIES = {
    "sfu_exp2_bf16": """
    .reg .b32 a, b;
    .reg .f32 fa, fb, ra, rb;
    and.b32 a, src, 0x0000ffff;
    shl.b32 a, a, 16;
    and.b32 b, src, 0xffff0000;
    mov.b32 fa, a;
    mov.b32 fb, b;
    ex2.approx.f32 ra, fa;
    ex2.approx.f32 rb, fb;
    cvt.rn.bf16x2.f32 dst, rb, ra;
    """,
    "sfu_exp2_fp16": """
    .reg .b16 ha, hb;
    .reg .f32 fa, fb, ra, rb;
    mov.b32 {ha, hb}, src;
    cvt.f32.f16 fa, ha;
    cvt.f32.f16 fb, hb;
    ex2.approx.f32 ra, fa;
    ex2.approx.f32 rb, fb;
    cvt.rn.f16x2.f32 dst, rb, ra;
    """,
    "sfu_sigmoid_bf16": """
    .reg .b32 a, b;
    .reg .f32 fa, fb, ra, rb;
    and.b32 a, src, 0x0000ffff;
    shl.b32 a, a, 16;
    and.b32 b, src, 0xffff0000;
    mov.b32 fa, a;
    mov.b32 fb, b;
    mul.f32 fa, fa, 0fBFB8AA3B; // -log2(e)
    mul.f32 fb, fb, 0fBFB8AA3B;
    ex2.approx.f32 ra, fa;
    ex2.approx.f32 rb, fb;
    add.f32 ra, ra, 0f3F800000;
    add.f32 rb, rb, 0f3F800000;
    rcp.approx.f32 ra, ra;
    rcp.approx.f32 rb, rb;
    cvt.rn.bf16x2.f32 dst, rb, ra;
    """,
    "sfu_tanh_bf16": """
    .reg .b32 a, b;
    .reg .f32 fa, fb, ra, rb;
    and.b32 a, src, 0x0000ffff;
    shl.b32 a, a, 16;
    and.b32 b, src, 0xffff0000;
    mov.b32 fa, a;
    mov.b32 fb, b;
    tanh.approx.f32 ra, fa;
    tanh.approx.f32 rb, fb;
    cvt.rn.bf16x2.f32 dst, rb, ra;
    """,
    "sfu_sin_bf16": """
    .reg .b32 a, b;
    .reg .f32 fa, fb, ra, rb;
    and.b32 a, src, 0x0000ffff;
    shl.b32 a, a, 16;
    and.b32 b, src, 0xffff0000;
    mov.b32 fa, a;
    mov.b32 fb, b;
    sin.approx.f32 ra, fa;
    sin.approx.f32 rb, fb;
    cvt.rn.bf16x2.f32 dst, rb, ra;
    """,
}


def extract_bodies(ptx_text):
    bodies = {}
    pat = re.compile(
        r"\.visible \.entry (\w+)\([^\)]*\)\s*\{.*?ld\.global\.b32 src, \[addr\];\s*(\{.*?\})\s*st\.global\.b32 \[outptr\], dst;",
        re.S,
    )
    for m in pat.finditer(ptx_text):
        bodies[m.group(1)] = m.group(2)
    return bodies


def add_clamp_6_bf16(body):
    # Prepend packed min/max clamp to [-6.0, 6.0] (0xc0c0 / 0x40c0) inside the kernel body.
    clamp_code = (
        "    .reg .b32 _cl_hi, _cl_lo;\n"
        "    mov.b32 _cl_hi, 0x40c040c0;\n"
        "    mov.b32 _cl_lo, 0xc0c0c0c0;\n"
        "    min.bf16x2 src, src, _cl_hi;\n"
        "    max.bf16x2 src, src, _cl_lo;\n"
    )
    return body.replace("mov.b32 x, src;", clamp_code + "    mov.b32 x, src;", 1)


def wrap_kernel(name, body, loop_iters, fb_mask):
    if loop_iters == 1:
        core = f"    ld.global.b32 src, [addr];\n    {{\n{body}\n    }}\n    st.global.b32 [outptr], dst;"
    else:
        # Mantissa-only (or sign+mantissa) XOR feedback keeps exponents invariant,
        # guaranteeing 100% strictly in-domain inputs and region balance across all iterations.
        core = f"""    ld.global.b32 src, [addr];
    mov.u32 loop_i, {loop_iters};
$L_{name}:
    {{
{body}
    }}
    and.b32 fb_tmp, dst, {fb_mask};
    xor.b32 src, src, fb_tmp;
    sub.u32 loop_i, loop_i, 1;
    setp.ne.u32 keep, loop_i, 0;
    @keep bra $L_{name};
    st.global.b32 [outptr], dst;"""
    return f"""
.visible .entry {name}(.param .u64 input_ptr, .param .u64 output_ptr, .param .u32 n)
{{
    .reg .b32 src, dst, fb_tmp, idx, block, size, count, loop_i;
    .reg .b64 addr, outptr, offset;
    .reg .pred done, keep;
    ld.param.u64 addr, [input_ptr];
    ld.param.u64 outptr, [output_ptr];
    ld.param.u32 count, [n];
    mov.u32 block, %ctaid.x;
    mov.u32 size, %ntid.x;
    mov.u32 idx, %tid.x;
    mad.lo.u32 idx, block, size, idx;
    setp.ge.u32 done, idx, count;
    @done ret;
    mul.wide.u32 offset, idx, 4;
    add.u64 addr, addr, offset;
    add.u64 outptr, outptr, offset;
{core}
    ret;
}}
"""


def make_inputs(workload, elems, seed=5070):
    rng = np.random.default_rng(seed)
    if workload == "bf16_unit":
        # Strictly in [0.0625, 1.0): exponents [0x3d80, 0x3f7f]; mantissa XOR keeps in [0.0625, 1.0).
        arr = rng.integers(0x3d80, 0x3f80, size=elems, dtype="<u2")
        assert int(arr.max()) < 0x3f80
        return arr
    if workload == "fp16_unit":
        # Strictly in [0.0625, 1.0): FP16 0x2c00..0x3bff; mantissa XOR (0x03ff) keeps strictly < 1.0.
        arr = rng.integers(0x2c00, 0x3c00, size=elems, dtype="<u2")
        assert int(arr.max()) < 0x3c00
        return arr
    if workload == "bf16_sigmoid_mixed":
        # 50% |x| in [0.25, 2.0) (0x3e80..0x3fff, left region < 2.25)
        # 50% |x| in [2.5, 4.0) (0x4020..0x407f -> wait: exponent 0x4000..0x407f is [2.0, 4.0);
        # use [4.0, 6.0)? No: [4.0, 6.0) is 0x4080..0x40bf (mantissa 0..63), whereas [2.0, 4.0) has exp=128.
        # To keep BOTH regions strictly invariant under 6-bit mantissa XOR (0x003f):
        # Left region: exp=127 ([1.0, 2.0), 0x3f80..0x3fff) -> all < 2.25!
        # Right region: exp=129, top mantissa bit 0 ([4.0, 6.0), 0x4080..0x40bf) -> all in [4.0, 6.0) >= 2.25 and <= 6.0!
        half = elems // 2
        left = rng.integers(0x3f80, 0x4000, size=half, dtype="<u2")
        right = rng.integers(0x4080, 0x40c0, size=elems - half, dtype="<u2")
        mag = np.concatenate([left, right])
        rng.shuffle(mag)
        signs = rng.integers(0, 2, size=elems, dtype="<u2") << 15
        arr = (mag | signs).astype("<u2")
        # Verify strictly in [-6, 6] and exact 50/50 split around 2.25 (0x4010)
        m = arr & 0x7fff
        assert int(m.max()) <= 0x40c0
        assert int(np.sum(m >= 0x4010)) == elems - half
        return arr
    if workload == "bf16_tanh_signed":
        # Signed in [-2.0, 2.0) (exp 126..127 -> 0x3f00..0x3fff) + signs; strictly inside [-2.75, 2.75].
        mag = rng.integers(0x3f00, 0x4000, size=elems, dtype="<u2")
        signs = rng.integers(0, 2, size=elems, dtype="<u2") << 15
        return (mag | signs).astype("<u2")
    if workload == "bf16_sin_pos":
        # Strictly in [0.125, 1.0) (0x3e00..0x3fff) -> strictly inside [0, pi/2].
        return rng.integers(0x3e00, 0x3f80, size=elems, dtype="<u2")
    raise ValueError(workload)


def time_fn(gpu, fn, src, dst, n_words, warmup=10, launches=30):
    args = (P * 3)(*map(ct.addressof, (src, dst, n_words)))
    grid = (n_words.value + 255) // 256
    for _ in range(warmup):
        gpu.call("cuLaunchKernel", fn, grid, 1, 1, 256, 1, 1, 0, P(), args, P())
    gpu.call("cuCtxSynchronize")
    ev0, ev1 = P(), P()
    gpu.call("cuEventCreate", ref(ev0), 0)
    gpu.call("cuEventCreate", ref(ev1), 0)
    try:
        gpu.call("cuEventRecord", ev0, P())
        for _ in range(launches):
            gpu.call("cuLaunchKernel", fn, grid, 1, 1, 256, 1, 1, 0, P(), args, P())
        gpu.call("cuEventRecord", ev1, P())
        gpu.call("cuEventSynchronize", ev1)
        ms = ct.c_float()
        gpu.call("cuEventElapsedTime", ref(ms), ev0, ev1)
        return float(ms.value) / launches
    finally:
        gpu.call("cuEventDestroy_v2", ev0)
        gpu.call("cuEventDestroy_v2", ev1)


def main():
    t0 = time.perf_counter()
    ptx_text = (GENERATED / "ptx_kernels.ptx").read_text(encoding="utf-8")
    poly_bodies = extract_bodies(ptx_text)
    poly_bodies["sigmoid_bf16_d3_offset_clamped"] = add_clamp_6_bf16(poly_bodies["sigmoid_bf16_d3_offset"])

    # (poly_name, sfu_name, workload, fb_mask, label)
    pairs = [
        ("exp2_bf16_d2", "sfu_exp2_bf16", "bf16_unit", "0x007f007f", "BF16 exp2 D2 (2 FMAs)"),
        ("exp2_bf16_d3", "sfu_exp2_bf16", "bf16_unit", "0x007f007f", "BF16 exp2 D3 (3 FMAs)"),
        ("exp2_fp16_d3", "sfu_exp2_fp16", "fp16_unit", "0x03ff03ff", "FP16 exp2 D3 (3 FMAs)"),
        ("sigmoid_bf16_d3", "sfu_sigmoid_bf16", "bf16_sigmoid_mixed", "0x803f803f", "BF16 sigmoid D3 free (3 FMAs)"),
        ("sigmoid_bf16_d3_offset", "sfu_sigmoid_bf16", "bf16_sigmoid_mixed", "0x803f803f", "BF16 sigmoid D3 lop3 (3 FMAs, in-domain)"),
        ("sigmoid_bf16_d3_offset_clamped", "sfu_sigmoid_bf16", "bf16_sigmoid_mixed", "0x803f803f", "BF16 sigmoid D3 lop3 + clamp (3 FMAs)"),
        ("tanh_bf16_d4", "sfu_tanh_bf16", "bf16_tanh_signed", "0x807f807f", "BF16 tanh D4 (4 FMAs + cap)"),
        ("sin_bf16_d4_estrin", "sfu_sin_bf16", "bf16_sin_pos", "0x007f007f", "BF16 sin D4 Estrin (5 packed FMAs, depth 3)"),
    ]

    regimes = [
        ("register_32x", 4_194_304, 32, 9, 10),
        ("register_64x", 4_194_304, 64, 9, 10),
        ("l2_stream_4m", 4_194_304, 1, 9, 30),
    ]

    gpu = Driver()
    header = f".version 8.7\n.target {gpu.info['sm']}\n.address_size 64\n"
    blocks = [header]
    emitted = set()
    for p_name, s_name, _, fb_mask, _ in pairs:
        for r_name, _, iters, _, _ in regimes:
            for k_name, body in [(p_name, poly_bodies[p_name]), (s_name, SFU_BODIES[s_name])]:
                sym = f"{k_name}__{r_name}__{fb_mask}"
                if sym not in emitted:
                    emitted.add(sym)
                    blocks.append(wrap_kernel(sym, body, iters, fb_mask))
    full_ptx = "\n".join(blocks).encode("utf-8")

    module = gpu.load(full_ptx)
    results = []
    try:
        max_elems = max(r[1] for r in regimes)
        buffers = {}
        for wk in sorted({p[2] for p in pairs}):
            host_in = make_inputs(wk, max_elems)
            dev_src = U64()
            gpu.call("cuMemAlloc_v2", ref(dev_src), U64(host_in.nbytes))
            gpu.call("cuMemcpyHtoD_v2", dev_src, P(host_in.ctypes.data), U64(host_in.nbytes))
            buffers[wk] = (dev_src, host_in.nbytes)
        dst = U64()
        gpu.call("cuMemAlloc_v2", ref(dst), U64(max_elems * 2))
        try:
            for p_name, s_name, wk, fb_mask, label in pairs:
                src = buffers[wk][0]
                row = dict(kernel=p_name, baseline=s_name, workload=wk, feedback_mask=fb_mask, label=label, regimes={})
                for r_name, elems, iters, rounds, launches in regimes:
                    time.sleep(0.35)
                    n_words = U32(elems // 2)
                    fn_p, fn_s = P(), P()
                    gpu.call("cuModuleGetFunction", ref(fn_p), module, f"{p_name}__{r_name}__{fb_mask}".encode())
                    gpu.call("cuModuleGetFunction", ref(fn_s), module, f"{s_name}__{r_name}__{fb_mask}".encode())
                    p_times, s_times = [], []
                    for r in range(rounds):
                        if r % 2 == 0:
                            s_times.append(time_fn(gpu, fn_s, src, dst, n_words, warmup=5, launches=launches))
                            p_times.append(time_fn(gpu, fn_p, src, dst, n_words, warmup=5, launches=launches))
                        else:
                            p_times.append(time_fn(gpu, fn_p, src, dst, n_words, warmup=5, launches=launches))
                            s_times.append(time_fn(gpu, fn_s, src, dst, n_words, warmup=5, launches=launches))
                    p_med = statistics.median(p_times)
                    s_med = statistics.median(s_times)
                    ops = elems * iters
                    row["regimes"][r_name] = dict(
                        elements=elems,
                        iters=iters,
                        poly_ms=p_med,
                        sfu_ms=s_med,
                        speedup=s_med / p_med,
                        poly_gelem_s=(ops / (p_med * 1e-3)) / 1e9,
                        sfu_gelem_s=(ops / (s_med * 1e-3)) / 1e9,
                    )
                # Linearity check: register_64x / register_32x should be close to 2.0
                row["scaling_64_over_32"] = dict(
                    poly=row["regimes"]["register_64x"]["poly_ms"] / row["regimes"]["register_32x"]["poly_ms"],
                    sfu=row["regimes"]["register_64x"]["sfu_ms"] / row["regimes"]["register_32x"]["sfu_ms"],
                )
                results.append(row)
        finally:
            for dev_src, _ in buffers.values():
                gpu.call("cuMemFree_v2", dev_src)
            if dst.value:
                gpu.call("cuMemFree_v2", dst)
    finally:
        gpu.call("cuModuleUnload", module)
        gpu.call("cuCtxSetCurrent", P())
        gpu.call("cuDevicePrimaryCtxRelease_v2", gpu.device)

    payload = dict(
        **gpu.info,
        baseline_kind="FP32 scalar SFU with packed 16-bit I/O",
        protocol="Per-format strictly in-domain inputs with exponent-preserving mantissa/sign XOR feedback; 50/50 left/right split and signed inputs for sigmoid; alternating 9 rounds x (20/40) CUDA-event launches; unrounded medians.",
        total_seconds=round(time.perf_counter() - t0, 3),
        benchmarks=results,
    )
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for b in results:
        r32 = b["regimes"]["register_32x"]
        r64 = b["regimes"]["register_64x"]
        rl2 = b["regimes"]["l2_stream_4m"]
        sc = b["scaling_64_over_32"]
        print(f"{b['kernel']:32s} | 64x={r64['speedup']:.3f}x ({r64['poly_gelem_s']/1000:.2f} vs {r64['sfu_gelem_s']/1000:.2f} T/s) | 64/32={sc['poly']:.2f}x/{sc['sfu']:.2f}x | L2={rl2['speedup']:.3f}x")


if __name__ == "__main__":
    main()
