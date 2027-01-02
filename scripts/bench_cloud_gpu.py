"""Self-contained Linux CUDA + Triton benchmark suite for FMA-Exact.

Covers:
1. Live Triton execution & bit-exact parity for all 9 generated Triton kernels vs exact integer FMA oracle.
2. Pure-operator PTX microbenchmarks on real hardware:
   FMA-Exact vs FP32 scalar SFU vs Packed hardware SFU (ex2.approx.ftz.bf16x2, ex2.approx.f16x2, tanh.approx.bf16x2).
   Includes both throughput (64x register-resident, 32x linearity, 1x stream) and hardware max-abs-error/monotonicity.
3. End-to-end fused Triton kernels:
   - 3A: Causal FlashAttention forward (BF16 & FP16): tl.math.exp2 vs packed hardware ex2 vs FMA-Exact range-reduced exp2
   - 3B: Fused SwiGLU & Sigmoid-Gated MLP ([8192, 14336] BF16) + Softcap Tanh
   - 3C: Gemma-2 style Tanh-Softcap Causal FlashAttention forward (BF16): FP32 SFU vs Packed SFU vs FMA-Exact
"""
import ctypes as ct
import json
import math
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# 1. Exact integer FMA oracle (independent of Rust/GPU; matches fractions.Fraction bit-for-bit)
# ---------------------------------------------------------------------------
FORMATS = {
    "bf16": dict(p=7, bias=127, emax=127, emin=-126, max_bits=0x7F7F, sign=0x8000),
    "fp16": dict(p=10, bias=15, emax=15, emin=-14, max_bits=0x7BFF, sign=0x8000),
}


def decode_exact(fmt_name, bits):
    spec = FORMATS[fmt_name]
    p, bias = spec["p"], spec["bias"]
    s = (bits >> 15) & 1
    e = (bits >> p) & ((1 << (15 - p)) - 1)
    m = bits & ((1 << p) - 1)
    if e == 0:
        mag = m
        exp = 1 - bias - p
    else:
        mag = (1 << p) + m
        exp = e - bias - p
    return (-mag if s else mag), exp


def fma_rn_exact(fmt_name, a_bits, b_bits, c_bits):
    spec = FORMATS[fmt_name]
    p, bias, emin, emax = spec["p"], spec["bias"], spec["emin"], spec["emax"]
    min_exp = emin - p
    am, ae = decode_exact(fmt_name, a_bits)
    bm, be = decode_exact(fmt_name, b_bits)
    cm, ce = decode_exact(fmt_name, c_bits)
    prod_m, prod_e = am * bm, ae + be
    # Scale to common exponent
    e0 = min(prod_e, ce, min_exp)
    num = (prod_m << (prod_e - e0)) + (cm << (ce - e0))
    if num == 0:
        # IEEE sign of exact zero sum: -0 only if both prod and c are -0
        pa_sign = ((a_bits ^ b_bits) >> 15) & 1
        c_sign = (c_bits >> 15) & 1
        if prod_m == 0 and cm == 0 and pa_sign == 1 and c_sign == 1:
            return 0x8000
        return 0x0000
    neg = num < 0
    mag = -num if neg else num
    # Normalize: find exact exponent of MSB
    bl = mag.bit_length()
    val_exp = e0 + bl - 1
    # Target shift so kept significand has (p+1) bits if normal, or aligns to min_exp if subnormal
    shift = max(val_exp - p, min_exp) - e0
    if shift > 0:
        q = mag >> shift
        rem = mag & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (q & 1)):
            q += 1
        res_exp = e0 + shift
    else:
        q = mag << (-shift)
        res_exp = e0 + shift
    # Check carry into next power of 2
    if q >= (1 << (p + 1)):
        q >>= 1
        res_exp += 1
    # Encode
    sign_bit = 0x8000 if neg else 0
    if q < (1 << p):
        return sign_bit | q
    biased_e = res_exp + p + bias
    if biased_e > emax + bias:
        return sign_bit | (((emax + bias + 1) << p))  # inf
    return sign_bit | (biased_e << p) | (q & ((1 << p) - 1))


def eval_oracle_kernel(name, xs_u16):
    out = np.empty_like(xs_u16)
    if name == "exp2_bf16_d2":
        c0, c1, one = 0x3F2A, 0x3EA9, 0x3F80
        for i, x in enumerate(xs_u16):
            u = int(x) & 0x7FFF
            y = fma_rn_exact("bf16", u, c1, c0)
            out[i] = fma_rn_exact("bf16", u, y, one)
    elif name == "exp2_bf16_d3":
        c0, c1, c2, one = 0x3F31, 0x3E75, 0x3D8B, 0x3F80
        for i, x in enumerate(xs_u16):
            u = int(x) & 0x7FFF
            y = fma_rn_exact("bf16", u, c2, c1)
            y = fma_rn_exact("bf16", u, y, c0)
            out[i] = fma_rn_exact("bf16", u, y, one)
    elif name == "exp2_fp16_d3":
        c0, c1, c2, one = 0x3992, 0x332B, 0x2D18, 0x3C00
        for i, x in enumerate(xs_u16):
            u = int(x) & 0x7FFF
            y = fma_rn_exact("fp16", u, c2, c1)
            y = fma_rn_exact("fp16", u, y, c0)
            out[i] = fma_rn_exact("fp16", u, y, one)
    elif name == "tanh_bf16_d4":
        c0, c1, c2, c3 = 0x3F8D, 0xBEB5, 0xBB33, 0x3C4B
        for i, x in enumerate(xs_u16):
            xi = int(x)
            u = xi & 0x7FFF
            y = fma_rn_exact("bf16", u, c3, c2)
            y = fma_rn_exact("bf16", u, y, c1)
            y = fma_rn_exact("bf16", u, y, c0)
            y = fma_rn_exact("bf16", u, y, 0)
            y = min(y & 0x7FFF, 0x3F80) | (xi & 0x8000)
            out[i] = y
    elif name == "sigmoid_bf16_d3":
        c0, c1, c2, half = 0x3E90, 0xBD5C, 0x3B62, 0x3F00
        for i, x in enumerate(xs_u16):
            xi = int(x)
            u = xi & 0x7FFF
            y = fma_rn_exact("bf16", u, c2, c1)
            y = fma_rn_exact("bf16", u, y, c0)
            out[i] = fma_rn_exact("bf16", xi, y, half)
    elif name == "sigmoid_bf16_d3_mono":
        c0, c1, c2, half = 0x3E1A, 0xBC47, 0x3A18, 0x3F00
        for i, x in enumerate(xs_u16):
            xi = int(x)
            u = xi & 0x7FFF
            y = fma_rn_exact("bf16", u, c2, c1)
            y = fma_rn_exact("bf16", u, y, c0)
            out[i] = fma_rn_exact("bf16", xi, y, half)
    elif name == "sigmoid_bf16_d3_offset":
        for i, x in enumerate(xs_u16):
            xi = int(x)
            u = xi & 0x7FFF
            if u >= 0x4010:
                c0, c1, c2 = 0x3E7C, 0x3DBB, 0xBC06
                sc = (xi & 0x8000) | 0x3F80
            else:
                c0, c1, c2 = 0x3E91, 0xBD62, 0x3B63
                sc = xi
            y = fma_rn_exact("bf16", u, c2, c1)
            y = fma_rn_exact("bf16", u, y, c0)
            out[i] = fma_rn_exact("bf16", sc, y, 0x3F00)
    elif name == "sigmoid_bf16_d3_signed":
        for i, x in enumerate(xs_u16):
            xi = int(x)
            u = xi & 0x7FFF
            if (xi & 0x8000) and u != 0:
                c0, c1, c2, c3 = 0x3EE6, 0x3E0C, 0x3C55, 0x3A4F
            else:
                c0, c1, c2, c3 = 0x3F0A, 0x3E68, 0xBD31, 0x3B52
            y = fma_rn_exact("bf16", xi, c3, c2)
            y = fma_rn_exact("bf16", xi, y, c1)
            out[i] = fma_rn_exact("bf16", xi, y, c0)
    elif name == "sin_bf16_d4_estrin":
        c0, c1, c2, c3, c4 = 0x3AD6, 0x3F80, 0x3BFE, 0xBE47, 0x3CDE
        for i, x in enumerate(xs_u16):
            u = int(x) & 0x7FFF
            t = fma_rn_exact("bf16", u, u, 0)
            y = fma_rn_exact("bf16", u, c3, c2)
            y = fma_rn_exact("bf16", t, c4, y)
            a = fma_rn_exact("bf16", u, c1, c0)
            out[i] = fma_rn_exact("bf16", t, y, a)
    else:
        raise ValueError(name)
    return out


# ---------------------------------------------------------------------------
# 2. PTX bodies (FMA-Exact + FP32 SFU + Packed Hardware SFU)
# ---------------------------------------------------------------------------
POLY_BODIES = {
    "exp2_bf16_d2": """
    .reg .b32 x, u, y, t, c0, c1;
    mov.b32 x, src;
    and.b32 u, x, 0x7fff7fff;
    mov.b32 c0, 0x3f2a3f2a;
    mov.b32 c1, 0x3ea93ea9;
    mov.b32 y, c1;
    fma.rn.bf16x2 y, u, y, c0;
    mov.b32 t, 0x3f803f80;
    fma.rn.bf16x2 dst, u, y, t;
    """,
    "exp2_bf16_d3": """
    .reg .b32 x, u, y, t, c0, c1, c2;
    mov.b32 x, src;
    and.b32 u, x, 0x7fff7fff;
    mov.b32 c0, 0x3f313f31;
    mov.b32 c1, 0x3e753e75;
    mov.b32 c2, 0x3d8b3d8b;
    mov.b32 y, c2;
    fma.rn.bf16x2 y, u, y, c1;
    fma.rn.bf16x2 y, u, y, c0;
    mov.b32 t, 0x3f803f80;
    fma.rn.bf16x2 dst, u, y, t;
    """,
    "exp2_fp16_d3": """
    .reg .b32 x, u, y, t, c0, c1, c2;
    mov.b32 x, src;
    and.b32 u, x, 0x7fff7fff;
    mov.b32 c0, 0x39923992;
    mov.b32 c1, 0x332b332b;
    mov.b32 c2, 0x2d182d18;
    mov.b32 y, c2;
    fma.rn.f16x2 y, u, y, c1;
    fma.rn.f16x2 y, u, y, c0;
    mov.b32 t, 0x3c003c00;
    fma.rn.f16x2 dst, u, y, t;
    """,
    "tanh_bf16_d4": """
    .reg .b32 x, u, y, t, one, c0, c1, c2, c3;
    mov.b32 x, src;
    and.b32 u, x, 0x7fff7fff;
    mov.b32 c0, 0x3f8d3f8d;
    mov.b32 c1, 0xbeb5beb5;
    mov.b32 c2, 0xbb33bb33;
    mov.b32 c3, 0x3c4b3c4b;
    mov.b32 y, c3;
    fma.rn.bf16x2 y, u, y, c2;
    fma.rn.bf16x2 y, u, y, c1;
    fma.rn.bf16x2 y, u, y, c0;
    mov.b32 t, 0;
    fma.rn.bf16x2 y, u, y, t;
    and.b32 y, y, 0x7fff7fff;
    mov.b32 one, 0x3f803f80;
    min.bf16x2 y, y, one;
    and.b32 t, x, 0x80008000;
    or.b32 dst, y, t;
    """,
    "sigmoid_bf16_d3": """
    .reg .b32 x, u, y, t, c0, c1, c2;
    mov.b32 x, src;
    and.b32 u, x, 0x7fff7fff;
    mov.b32 c0, 0x3e903e90;
    mov.b32 c1, 0xbd5cbd5c;
    mov.b32 c2, 0x3b623b62;
    mov.b32 y, c2;
    fma.rn.bf16x2 y, u, y, c1;
    fma.rn.bf16x2 y, u, y, c0;
    mov.b32 t, 0x3f003f00;
    fma.rn.bf16x2 dst, x, y, t;
    """,
    "sigmoid_bf16_d3_mono": """
    .reg .b32 x, u, y, t, c0, c1, c2;
    mov.b32 x, src;
    and.b32 u, x, 0x7fff7fff;
    mov.b32 c0, 0x3e1a3e1a;
    mov.b32 c1, 0xbc47bc47;
    mov.b32 c2, 0x3a183a18;
    mov.b32 y, c2;
    fma.rn.bf16x2 y, u, y, c1;
    fma.rn.bf16x2 y, u, y, c0;
    mov.b32 t, 0x3f003f00;
    fma.rn.bf16x2 dst, x, y, t;
    """,
    "sigmoid_bf16_d3_offset": """
    .reg .b32 x, u, y, t, m, c0, c1, c2;
    mov.b32 x, src;
    and.b32 u, x, 0x7fff7fff;
    add.u32 m, u, 0x3ff03ff0;
    and.b32 m, m, 0x80008000;
    shr.u32 m, m, 15;
    mul.lo.u32 m, m, 65535;
    lop3.b32 c0, m, 0x3e7c3e7c, 0x3e913e91, 0xca;
    lop3.b32 c1, m, 0x3dbb3dbb, 0xbd62bd62, 0xca;
    lop3.b32 c2, m, 0xbc06bc06, 0x3b633b63, 0xca;
    mov.b32 y, c2;
    fma.rn.bf16x2 y, u, y, c1;
    fma.rn.bf16x2 y, u, y, c0;
    and.b32 t, x, 0x80008000;
    or.b32 t, t, 0x3f803f80;
    lop3.b32 x, m, t, x, 0xca;
    mov.b32 t, 0x3f003f00;
    fma.rn.bf16x2 dst, x, y, t;
    """,
    "sigmoid_bf16_d3_offset_setge": """
    .reg .b32 x, u, y, t, m, thr, c0, c1, c2;
    mov.b32 x, src;
    and.b32 u, x, 0x7fff7fff;
    mov.b32 thr, 0x40104010;
    set.ge.u32.bf16x2 m, u, thr;
    lop3.b32 c0, m, 0x3e7c3e7c, 0x3e913e91, 0xca;
    lop3.b32 c1, m, 0x3dbb3dbb, 0xbd62bd62, 0xca;
    lop3.b32 c2, m, 0xbc06bc06, 0x3b633b63, 0xca;
    mov.b32 y, c2;
    fma.rn.bf16x2 y, u, y, c1;
    fma.rn.bf16x2 y, u, y, c0;
    lop3.b32 t, x, 0x80008000, 0x3f803f80, 0xea;
    lop3.b32 x, m, t, x, 0xca;
    mov.b32 t, 0x3f003f00;
    fma.rn.bf16x2 dst, x, y, t;
    """,
    "sigmoid_bf16_d3_signed": """
    .reg .b32 x, u, y, m, c0, c1, c2, c3;
    mov.b32 x, src;
    and.b32 u, x, 0x7fff7fff;
    add.u32 m, u, 0x7fff7fff;
    and.b32 m, m, x;
    and.b32 m, m, 0x80008000;
    shr.u32 m, m, 15;
    mul.lo.u32 m, m, 65535;
    lop3.b32 c0, m, 0x3ee63ee6, 0x3f0a3f0a, 0xca;
    lop3.b32 c1, m, 0x3e0c3e0c, 0x3e683e68, 0xca;
    lop3.b32 c2, m, 0x3c553c55, 0xbd31bd31, 0xca;
    lop3.b32 c3, m, 0x3a4f3a4f, 0x3b523b52, 0xca;
    mov.b32 y, c3;
    fma.rn.bf16x2 y, x, y, c2;
    fma.rn.bf16x2 y, x, y, c1;
    fma.rn.bf16x2 dst, x, y, c0;
    """,
    "sin_bf16_d4_estrin": """
    .reg .b32 x, u, y, t, m, c0, c1, c2, c3, c4;
    mov.b32 x, src;
    and.b32 u, x, 0x7fff7fff;
    mov.b32 c0, 0x3ad63ad6;
    mov.b32 c1, 0x3f803f80;
    mov.b32 c2, 0x3bfe3bfe;
    mov.b32 c3, 0xbe47be47;
    mov.b32 c4, 0x3cde3cde;
    mov.b32 m, 0;
    fma.rn.bf16x2 t, u, u, m;
    fma.rn.bf16x2 y, u, c3, c2;
    fma.rn.bf16x2 y, t, c4, y;
    fma.rn.bf16x2 c0, u, c1, c0;
    fma.rn.bf16x2 dst, t, y, c0;
    """,
    "swish_bf16_d3": """
    .reg .b32 x, u, y, t, c0, c1, c2;
    mov.b32 x, src;
    and.b32 u, x, 0x7fff7fff;
    mov.b32 c0, 0x3e8e3e8e;
    mov.b32 c1, 0xbd56bd56;
    mov.b32 c2, 0x3b593b59;
    mov.b32 y, c2;
    fma.rn.bf16x2 y, u, y, c1;
    fma.rn.bf16x2 y, u, y, c0;
    mov.b32 t, 0x3f003f00;
    fma.rn.bf16x2 y, x, y, t;
    mul.rn.bf16x2 dst, x, y;
    """,
    "gelu_bf16_d4": """
    .reg .b32 x, u, y, t, c0, c1, c2, c3;
    mov.b32 x, src;
    and.b32 u, x, 0x7fff7fff;
    mov.b32 c0, 0x3ef43ef4;
    mov.b32 c1, 0xbe0bbe0b;
    mov.b32 c2, 0x3b7d3b7d;
    mov.b32 c3, 0x3b183b18;
    mov.b32 y, c3;
    fma.rn.bf16x2 y, u, y, c2;
    fma.rn.bf16x2 y, u, y, c1;
    fma.rn.bf16x2 y, u, y, c0;
    mov.b32 t, 0x3f003f00;
    fma.rn.bf16x2 y, x, y, t;
    mul.rn.bf16x2 dst, x, y;
    """,
}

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
    mul.f32 fa, fa, 0fBFB8AA3B;
    mul.f32 fb, fb, 0fBFB8AA3B;
    ex2.approx.f32 ra, fa;
    ex2.approx.f32 rb, fb;
    add.f32 ra, ra, 0f3F800000;
    add.f32 rb, rb, 0f3F800000;
    rcp.approx.f32 ra, ra;
    rcp.approx.f32 rb, rb;
    cvt.rn.bf16x2.f32 dst, rb, ra;
    """,
    "sfu_swish_bf16": """
    .reg .b32 a, b;
    .reg .f32 fa, fb, ra, rb;
    and.b32 a, src, 0x0000ffff;
    shl.b32 a, a, 16;
    and.b32 b, src, 0xffff0000;
    mov.b32 fa, a;
    mov.b32 fb, b;
    mul.f32 ra, fa, 0fBFB8AA3B;
    mul.f32 rb, fb, 0fBFB8AA3B;
    ex2.approx.f32 ra, ra;
    ex2.approx.f32 rb, rb;
    add.f32 ra, ra, 0f3F800000;
    add.f32 rb, rb, 0f3F800000;
    rcp.approx.f32 ra, ra;
    rcp.approx.f32 rb, rb;
    mul.f32 ra, fa, ra;
    mul.f32 rb, fb, rb;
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

PACKED_SFU_BODIES = {
    "psfu_exp2_fp16": ("sm_75", "ex2.approx.f16x2 dst, src;"),
    "psfu_exp2_bf16": ("sm_90", "ex2.approx.ftz.bf16x2 dst, src;"),
    "psfu_tanh_bf16": ("sm_90", "tanh.approx.bf16x2 dst, src;"),
    "psfu_sigmoid_tanh_bf16": (
        "sm_90",
        """
        .reg .b32 h, t;
        mov.b32 h, 0x3f003f00;
        mul.rn.bf16x2 t, src, h;
        tanh.approx.bf16x2 t, t;
        fma.rn.bf16x2 dst, t, h, h;
        """,
    ),
    "psfu_swish_tanh_bf16": (
        "sm_90",
        """
        .reg .b32 h, t;
        mov.b32 h, 0x3f003f00;
        mul.rn.bf16x2 t, src, h;
        tanh.approx.bf16x2 t, t;
        fma.rn.bf16x2 t, t, h, h;
        mul.rn.bf16x2 dst, src, t;
        """,
    ),
}


# ---------------------------------------------------------------------------
# 3. Part 1: Live Triton parity against shipped generated/triton_kernels.py
# ---------------------------------------------------------------------------
def run_part1_triton_parity():
    from pathlib import Path
    import sys

    repo_gen = Path(__file__).resolve().parents[1] / "generated"
    if repo_gen.is_dir():
        sys.path.insert(0, str(repo_gen))
    sys.path.insert(0, "/tmp")
    import triton_kernels

    print("[Part 1] Live Triton bit-exact parity check (shipped generated/triton_kernels.py, 9 kernels)...", flush=True)
    domains = [
        ("exp2_bf16_d2", np.arange(0x0000, 0x3F80, dtype="<u2")),
        ("exp2_bf16_d3", np.arange(0x0000, 0x3F80, dtype="<u2")),
        ("exp2_fp16_d3", np.arange(0x0000, 0x3C00, dtype="<u2")),
        ("tanh_bf16_d4", np.concatenate([(np.arange(0, 0x4031, dtype="<u2") | 0x8000), np.arange(0, 0x4031, dtype="<u2")])),
        ("sigmoid_bf16_d3", np.concatenate([(np.arange(0, 0x40C1, dtype="<u2") | 0x8000), np.arange(0, 0x40C1, dtype="<u2")])),
        ("sigmoid_bf16_d3_mono", np.concatenate([(np.arange(0, 0x40C1, dtype="<u2") | 0x8000), np.arange(0, 0x40C1, dtype="<u2")])),
        ("sigmoid_bf16_d3_offset", np.concatenate([(np.arange(0, 0x40C1, dtype="<u2") | 0x8000), np.arange(0, 0x40C1, dtype="<u2")])),
        ("sigmoid_bf16_d3_signed", np.concatenate([(np.arange(0, 0x40C1, dtype="<u2") | 0x8000), np.arange(0, 0x40C1, dtype="<u2")])),
        ("sin_bf16_d4_estrin", np.arange(0x0000, 0x3FC9, dtype="<u2")),
    ]
    rows = []
    rng = np.random.default_rng(5070)
    for name, dom in domains:
        perm = rng.permutation(dom.size)
        shuffled = np.ascontiguousarray(dom[perm])
        expected = eval_oracle_kernel(name, shuffled)
        padded = shuffled if shuffled.size % 2 == 0 else np.append(shuffled, shuffled[-1:])
        src_i32 = torch.from_numpy(padded.view("<i4").copy()).cuda()
        dst_i32 = torch.empty_like(src_i32)
        k = getattr(triton_kernels, name)
        n_words = src_i32.numel()
        grid = (triton.cdiv(n_words, 256),)
        k[grid](src_i32, dst_i32, n_words, BLOCK=256)
        torch.cuda.synchronize()
        got = dst_i32.cpu().numpy().view("<u2")[: shuffled.size]
        mismatches = int(np.sum(got != expected))
        assert mismatches == 0, f"Triton parity failed for {name}: {mismatches}"
        rows.append(dict(kernel=name, inputs=int(shuffled.size), mismatches=mismatches))
        print(f"  OK {name:26s}: {shuffled.size:6d} inputs, 0 mismatches", flush=True)
    return rows


# ---------------------------------------------------------------------------
# 4. Part 2: Pure-operator PTX microbenchmark via libcuda.so (FP32 SFU + Packed SFU)
# ---------------------------------------------------------------------------
class LinuxCudaDriver:
    def __init__(self):
        self.lib = ct.CDLL("libcuda.so.1")
        # Ensure PyTorch has initialized primary context
        torch.cuda.init()
        _ = torch.empty(1, device="cuda")
        self.device = ct.c_int()
        self.call("cuDeviceGet", ct.byref(self.device), 0)
        name = ct.create_string_buffer(256)
        self.call("cuDeviceGetName", name, len(name), self.device)
        major, minor, version = ct.c_uint32(), ct.c_uint32(), ct.c_uint32()
        self.call("cuDeviceComputeCapability", ct.byref(major), ct.byref(minor), self.device)
        self.call("cuDriverGetVersion", ct.byref(version))
        self.major = major.value
        self.minor = minor.value
        self.info = dict(
            device=name.value.decode(),
            sm=f"sm_{major.value}{minor.value}",
            major=major.value,
            minor=minor.value,
            cuda_driver=version.value,
        )

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            msg = ct.c_char_p()
            self.lib.cuGetErrorString(code, ct.byref(msg))
            raise RuntimeError(f"{name} failed ({code}): {msg.value}")

    def load(self, ptx_bytes):
        mod = ct.c_void_p()
        log = ct.create_string_buffer(16384)
        opts = (ct.c_uint32 * 2)(5, 6)
        vals = (ct.c_void_p * 2)(ct.addressof(log), len(log))
        try:
            self.call("cuModuleLoadDataEx", ct.byref(mod), ct.c_char_p(ptx_bytes), 2, opts, vals)
        except RuntimeError as e:
            raise RuntimeError(log.value.decode(errors="replace")) from e
        return mod

    def run_once(self, mod, name, arr_u16):
        fn = ct.c_void_p()
        self.call("cuModuleGetFunction", ct.byref(fn), mod, name.encode())
        padded = arr_u16 if arr_u16.size % 2 == 0 else np.append(arr_u16, arr_u16[-1:])
        src_t = torch.from_numpy(padded.view("<i4").copy()).cuda()
        dst_t = torch.empty_like(src_t)
        src_p = ct.c_uint64(src_t.data_ptr())
        dst_p = ct.c_uint64(dst_t.data_ptr())
        n_w = ct.c_uint32(src_t.numel())
        args = (ct.c_void_p * 3)(ct.addressof(src_p), ct.addressof(dst_p), ct.addressof(n_w))
        grid = (n_w.value + 255) // 256
        self.call("cuLaunchKernel", fn, grid, 1, 1, 256, 1, 1, 0, ct.c_void_p(), args, ct.c_void_p())
        torch.cuda.synchronize()
        return dst_t.cpu().numpy().view("<u2")[: arr_u16.size]


def wrap_ptx_kernel(name, body, iters, fb_mask):
    if iters == 1:
        core = f"    ld.global.b32 src, [addr];\n    {{\n{body}\n    }}\n    st.global.b32 [outptr], dst;"
    else:
        core = f"""    ld.global.b32 src, [addr];
    mov.u32 loop_i, {iters};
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


def make_ptx_inputs(workload, elems, seed=5070):
    rng = np.random.default_rng(seed)
    if workload == "bf16_unit":
        return rng.integers(0x3D80, 0x3F80, size=elems, dtype="<u2")
    if workload == "fp16_unit":
        return rng.integers(0x2C00, 0x3C00, size=elems, dtype="<u2")
    if workload == "bf16_sigmoid_mixed":
        half = elems // 2
        left = rng.integers(0x3F80, 0x4000, size=half, dtype="<u2")
        right = rng.integers(0x4080, 0x40C0, size=elems - half, dtype="<u2")
        mag = np.concatenate([left, right])
        rng.shuffle(mag)
        signs = rng.integers(0, 2, size=elems, dtype="<u2") << 15
        return (mag | signs).astype("<u2")
    if workload == "bf16_tanh_signed":
        mag = rng.integers(0x3F00, 0x4000, size=elems, dtype="<u2")
        signs = rng.integers(0, 2, size=elems, dtype="<u2") << 15
        return (mag | signs).astype("<u2")
    if workload == "bf16_sin_pos":
        return rng.integers(0x3E00, 0x3F80, size=elems, dtype="<u2")
    raise ValueError(workload)


def bf16_to_f64(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def fp16_to_f64(u16):
    return u16.view(np.float16).astype(np.float64)


def run_part2_ptx_microbench():
    print("\n[Part 2] Pure-operator PTX microbenchmark (FP32 SFU + Packed Hardware SFU)...", flush=True)
    drv = LinuxCudaDriver()
    print("  Device:", drv.info, flush=True)
    sm_num = drv.major * 10 + drv.minor
    # Choose highest compatible PTX version
    ptx_ver = "8.7" if drv.info["cuda_driver"] >= 12080 else ("8.5" if drv.info["cuda_driver"] >= 12050 else "8.0")
    # sm_100a/sm_100 -> standard sm_100 works for basic fma/ex2/tanh
    target_sm = f"sm_{drv.major}{drv.minor}"
    hdr = f".version {ptx_ver}\n.target {target_sm}\n.address_size 64\n"

    avail_psfu = {}
    for k, (min_sm, body) in PACKED_SFU_BODIES.items():
        req = int(min_sm.split("_")[1])
        if sm_num >= req:
            avail_psfu[k] = body

    all_bodies = {**POLY_BODIES, **SFU_BODIES, **avail_psfu}

    # 2A: Hardware accuracy & monotonicity of packed SFU vs FMA-Exact
    acc_checks = [
        ("exp2_bf16_d2", "bf16", np.arange(0, 0x3F80, dtype="<u2"), lambda x: 2.0 ** x),
        ("exp2_bf16_d3", "bf16", np.arange(0, 0x3F80, dtype="<u2"), lambda x: 2.0 ** x),
        ("psfu_exp2_bf16", "bf16", np.arange(0, 0x3F80, dtype="<u2"), lambda x: 2.0 ** x),
        ("exp2_fp16_d3", "fp16", np.arange(0, 0x3C00, dtype="<u2"), lambda x: 2.0 ** x),
        ("psfu_exp2_fp16", "fp16", np.arange(0, 0x3C00, dtype="<u2"), lambda x: 2.0 ** x),
        ("tanh_bf16_d4", "bf16", np.concatenate([(np.arange(0, 0x4031, dtype="<u2") | 0x8000), np.arange(0, 0x4031, dtype="<u2")]), math.tanh),
        ("psfu_tanh_bf16", "bf16", np.concatenate([(np.arange(0, 0x4031, dtype="<u2") | 0x8000), np.arange(0, 0x4031, dtype="<u2")]), math.tanh),
        ("sigmoid_bf16_d3", "bf16", np.concatenate([(np.arange(0, 0x40C1, dtype="<u2") | 0x8000), np.arange(0, 0x40C1, dtype="<u2")]), lambda x: 1.0 / (1.0 + math.exp(-x))),
        ("sigmoid_bf16_d3_offset", "bf16", np.concatenate([(np.arange(0, 0x40C1, dtype="<u2") | 0x8000), np.arange(0, 0x40C1, dtype="<u2")]), lambda x: 1.0 / (1.0 + math.exp(-x))),
        ("psfu_sigmoid_tanh_bf16", "bf16", np.concatenate([(np.arange(0, 0x40C1, dtype="<u2") | 0x8000), np.arange(0, 0x40C1, dtype="<u2")]), lambda x: 1.0 / (1.0 + math.exp(-x))),
        ("swish_bf16_d3", "bf16", np.concatenate([(np.arange(0, 0x40C1, dtype="<u2") | 0x8000), np.arange(0, 0x40C1, dtype="<u2")]), lambda x: x / (1.0 + math.exp(-x))),
        ("psfu_swish_tanh_bf16", "bf16", np.concatenate([(np.arange(0, 0x40C1, dtype="<u2") | 0x8000), np.arange(0, 0x40C1, dtype="<u2")]), lambda x: x / (1.0 + math.exp(-x))),
    ]
    acc_blocks = [hdr]
    acc_active = [c for c in acc_checks if c[0] in all_bodies]
    for name, _, _, _ in acc_active:
        acc_blocks.append(wrap_ptx_kernel(name, all_bodies[name], 1, "0x0"))
    acc_mod = drv.load("\n".join(acc_blocks).encode())
    acc_results = []
    for name, fmt, dom, ref_fn in acc_active:
        out = drv.run_once(acc_mod, name, dom)
        xf = bf16_to_f64(dom) if fmt == "bf16" else fp16_to_f64(dom)
        yf = bf16_to_f64(out) if fmt == "bf16" else fp16_to_f64(out)
        ry = np.array([ref_fn(float(v)) for v in xf], dtype=np.float64)
        err = float(np.max(np.abs(yf - ry)))
        ys = yf[np.argsort(xf, kind="mergesort")]
        decr = int(np.sum(ys[1:] < ys[:-1]))
        acc_results.append(dict(kernel=name, fmt=fmt, max_abs_err=err, decreases=decr))
        print(f"  HW-ACC {name:26s} | max_err={err:.6f} | decreases={decr}", flush=True)
    drv.call("cuModuleUnload", acc_mod)

    # 2B: Throughput (64x register-resident & 32x linearity check)
    specs = [
        ("exp2_bf16_d2", "sfu_exp2_bf16", "psfu_exp2_bf16", "bf16_unit", "0x007f007f"),
        ("exp2_bf16_d3", "sfu_exp2_bf16", "psfu_exp2_bf16", "bf16_unit", "0x007f007f"),
        ("exp2_fp16_d3", "sfu_exp2_fp16", "psfu_exp2_fp16", "fp16_unit", "0x03ff03ff"),
        ("tanh_bf16_d4", "sfu_tanh_bf16", "psfu_tanh_bf16", "bf16_tanh_signed", "0x807f807f"),
        ("sigmoid_bf16_d3", "sfu_sigmoid_bf16", "psfu_sigmoid_tanh_bf16", "bf16_sigmoid_mixed", "0x803f803f"),
        ("sigmoid_bf16_d3_offset", "sfu_sigmoid_bf16", "psfu_sigmoid_tanh_bf16", "bf16_sigmoid_mixed", "0x803f803f"),
        ("sigmoid_bf16_d3_offset_setge", "sfu_sigmoid_bf16", "psfu_sigmoid_tanh_bf16", "bf16_sigmoid_mixed", "0x803f803f"),
        ("swish_bf16_d3", "sfu_swish_bf16", "psfu_swish_tanh_bf16", "bf16_sigmoid_mixed", "0x803f803f"),
        ("sin_bf16_d4_estrin", "sfu_sin_bf16", None, "bf16_sin_pos", "0x007f007f"),
    ]
    elems = 16_777_216 if sm_num >= 90 else 4_194_304
    blocks = [hdr]
    emitted = set()
    for p, s, ps, wk, mask in specs:
        ks = [p, s] + ([ps] if ps and ps in all_bodies else [])
        for iters in (32, 64):
            for k in ks:
                sym = f"{k}__{iters}__{mask}"
                if sym not in emitted:
                    emitted.add(sym)
                    blocks.append(wrap_ptx_kernel(sym, all_bodies[k], iters, mask))
    mod = drv.load("\n".join(blocks).encode())

    bufs = {}
    for wk in sorted({sp[3] for sp in specs}):
        arr = make_ptx_inputs(wk, elems)
        bufs[wk] = torch.from_numpy(arr.view("<i4").copy()).cuda()
    dst_t = torch.empty(elems // 2, dtype=torch.int32, device="cuda")

    def bench_sym(sym, src_t, launches=20):
        fn = ct.c_void_p()
        drv.call("cuModuleGetFunction", ct.byref(fn), mod, sym.encode())
        src_p = ct.c_uint64(src_t.data_ptr())
        dst_p = ct.c_uint64(dst_t.data_ptr())
        n_w = ct.c_uint32(src_t.numel())
        args = (ct.c_void_p * 3)(ct.addressof(src_p), ct.addressof(dst_p), ct.addressof(n_w))
        grid = (n_w.value + 255) // 256
        for _ in range(5):
            drv.call("cuLaunchKernel", fn, grid, 1, 1, 256, 1, 1, 0, ct.c_void_p(), args, ct.c_void_p())
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(launches):
            drv.call("cuLaunchKernel", fn, grid, 1, 1, 256, 1, 1, 0, ct.c_void_p(), args, ct.c_void_p())
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / launches

    bench_rows = []
    for p, s, ps, wk, mask in specs:
        src_t = bufs[wk]
        has_ps = bool(ps and ps in all_bodies)
        row = dict(kernel=p, fp32_sfu=s, packed_sfu=(ps if has_ps else None), elements=elems)
        for iters in (32, 64):
            ks = [p, s] + ([ps] if has_ps else [])
            ts = {k: [] for k in ks}
            for r in range(7):
                order = ks if r % 2 == 0 else list(reversed(ks))
                for k in order:
                    ts[k].append(bench_sym(f"{k}__{iters}__{mask}", src_t, launches=15))
            mp = statistics.median(ts[p])
            ms = statistics.median(ts[s])
            ops = elems * iters
            rec = dict(
                poly_ms=mp,
                fp32_sfu_ms=ms,
                speedup_vs_fp32_sfu=ms / mp,
                poly_telem_s=(ops / (mp * 1e-3)) / 1e12,
                fp32_sfu_telem_s=(ops / (ms * 1e-3)) / 1e12,
            )
            if has_ps:
                mps = statistics.median(ts[ps])
                rec["packed_sfu_ms"] = mps
                rec["speedup_vs_packed_sfu"] = mps / mp
                rec["packed_sfu_telem_s"] = (ops / (mps * 1e-3)) / 1e12
            row[f"reg_{iters}x"] = rec
        row["scaling_64_over_32_poly"] = row["reg_64x"]["poly_ms"] / row["reg_32x"]["poly_ms"]
        r64 = row["reg_64x"]
        ps_str = f" | vs packed_sfu={r64['speedup_vs_packed_sfu']:.2f}x ({r64['packed_sfu_telem_s']:.2f} T/s)" if has_ps else ""
        print(
            f"  PTX-64x {p:28s}: {r64['poly_telem_s']:5.2f} T/s | vs fp32_sfu={r64['speedup_vs_fp32_sfu']:.2f}x{ps_str} | 64/32={row['scaling_64_over_32_poly']:.2f}x",
            flush=True,
        )
        bench_rows.append(row)
    drv.call("cuModuleUnload", mod)
    return dict(device=drv.info, accuracy=acc_results, microbench=bench_rows)


# ---------------------------------------------------------------------------
# 5. Part 3A: Fused Causal FlashAttention Forward in Triton (FP16 & BF16)
# ---------------------------------------------------------------------------
@triton.jit
def _exp2_fma_exact_bf16x2_from_f32pair(x0, x1):
    # Given two f32 values x0, x1 <= 0, compute 2^x0 and 2^x1 in packed bf16x2 via range reduction + FMA-Exact exp2_bf16_d2.
    # Clamp to [-125.0, 0.0] so floor k in [-125, 0] and biased exp 127+k >= 2 (zero underflow/carry across lanes).
    # Returns packed int32 containing two bf16 values.
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .f32 xa, xb, ka, kb, fa, fb, mn;
            .reg .s32 ia, ib;
            .reg .b32 u, y, c0, c1, one, ed;
            mov.f32 mn, 0fC2FA0000; // -125.0
            max.f32 xa, $1, mn;
            max.f32 xb, $2, mn;
            cvt.rmi.f32.f32 ka, xa;
            cvt.rmi.f32.f32 kb, xb;
            sub.f32 fa, xa, ka;
            sub.f32 fb, xb, kb;
            cvt.rn.bf16x2.f32 u, fb, fa;
            mov.b32 c0, 0x3f2a3f2a;
            mov.b32 c1, 0x3ea93ea9;
            mov.b32 one, 0x3f803f80;
            fma.rn.bf16x2 y, u, c1, c0;
            fma.rn.bf16x2 y, u, y, one;
            cvt.rzi.s32.f32 ia, ka;
            cvt.rzi.s32.f32 ib, kb;
            shl.b32 ia, ia, 7;
            shl.b32 ib, ib, 23;
            and.b32 ia, ia, 0x0000ffff;
            or.b32 ed, ia, ib;
            add.u32 $0, y, ed;
        }
        """,
        constraints="=r,f,f",
        args=[x0, x1],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _exp2_fma_exact_f32_scalar_pack2(x):
    # pack=2: operates on two consecutive f32 elements ($2,$3) -> two f32 outputs ($0,$1).
    # Clamps x to [-125.0, 0.0] so k = floor(x) in [-125, 0], nk = -k in [0, 125].
    # Since y in [1.0, 2.0] has BF16 exp >= 127, y - (nk << 7) NEVER borrows across 16-bit lanes!
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .f32 xa, xb, ka, kb, fa, fb, mn, zr;
            .reg .u32 ia, ib;
            .reg .b32 u, y, c0, c1, one, ed, lo, hi;
            mov.f32 mn, 0fC2FA0000; // -125.0
            mov.f32 zr, 0f00000000;
            min.f32 xa, $2, zr;
            min.f32 xb, $3, zr;
            max.f32 xa, xa, mn;
            max.f32 xb, xb, mn;
            cvt.rmi.f32.f32 ka, xa;
            cvt.rmi.f32.f32 kb, xb;
            sub.f32 fa, xa, ka;
            sub.f32 fb, xb, kb;
            cvt.rn.bf16x2.f32 u, fb, fa;
            mov.b32 c0, 0x3f2a3f2a;
            mov.b32 c1, 0x3ea93ea9;
            mov.b32 one, 0x3f803f80;
            fma.rn.bf16x2 y, u, c1, c0;
            fma.rn.bf16x2 y, u, y, one;
            neg.f32 ka, ka;
            neg.f32 kb, kb;
            cvt.rzi.u32.f32 ia, ka;
            cvt.rzi.u32.f32 ib, kb;
            shl.b32 ia, ia, 7;
            shl.b32 ib, ib, 23;
            or.b32 ed, ia, ib;
            sub.u32 y, y, ed;
            shl.b32 lo, y, 16;
            and.b32 hi, y, 0xffff0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
        constraints="=f,=f,f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _exp2_fma_exact_fp16_pack2(x):
    # Range-reduced FP16 FMA-Exact exp2_fp16_d3 (0x3992, 0x332b, 0x2d18) returning 2 f32 via pack=2.
    # Clamps to [-13.0, 0.0] so nk = -floor(x) in [0, 13]; y >= 0x3c00 >= (13 << 10) = 0x3400 (zero cross-lane borrow!).
    # Inputs < -13.0 flush cleanly to 0.0 via predicate.
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .f32 xa, xb, ka, kb, fa, fb, mn, zr;
            .reg .u32 ia, ib;
            .reg .b32 u, y, c0, c1, c2, one, ed;
            .reg .b16 ha, hb;
            .reg .pred za, zb;
            mov.f32 mn, 0fC1500000; // -13.0
            mov.f32 zr, 0f00000000;
            setp.lt.f32 za, $2, mn;
            setp.lt.f32 zb, $3, mn;
            min.f32 xa, $2, zr;
            min.f32 xb, $3, zr;
            max.f32 xa, xa, mn;
            max.f32 xb, xb, mn;
            cvt.rmi.f32.f32 ka, xa;
            cvt.rmi.f32.f32 kb, xb;
            sub.f32 fa, xa, ka;
            sub.f32 fb, xb, kb;
            cvt.rn.f16x2.f32 u, fb, fa;
            mov.b32 c0, 0x39923992;
            mov.b32 c1, 0x332b332b;
            mov.b32 c2, 0x2d182d18;
            mov.b32 one, 0x3c003c00;
            fma.rn.f16x2 y, u, c2, c1;
            fma.rn.f16x2 y, u, y, c0;
            fma.rn.f16x2 y, u, y, one;
            neg.f32 ka, ka;
            neg.f32 kb, kb;
            cvt.rzi.u32.f32 ia, ka;
            cvt.rzi.u32.f32 ib, kb;
            shl.b32 ia, ia, 10;
            shl.b32 ib, ib, 26;
            or.b32 ed, ia, ib;
            sub.u32 y, y, ed;
            mov.b32 {ha, hb}, y;
            cvt.f32.f16 $0, ha;
            cvt.f32.f16 $1, hb;
            @za mov.f32 $0, 0f00000000;
            @zb mov.f32 $1, 0f00000000;
        }
        """,
        constraints="=f,=f,f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _exp2_psfu_bf16_pack2(x):
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 u, y, lo, hi;
            cvt.rn.bf16x2.f32 u, $3, $2;
            ex2.approx.ftz.bf16x2 y, u;
            shl.b32 lo, y, 16;
            and.b32 hi, y, 0xffff0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
        constraints="=f,=f,f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _exp2_psfu_fp16_pack2(x):
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 u, y;
            .reg .b16 ha, hb;
            cvt.rn.f16x2.f32 u, $3, $2;
            ex2.approx.f16x2 y, u;
            mov.b32 {ha, hb}, y;
            cvt.f32.f16 $0, ha;
            cvt.f32.f16 $1, hb;
        }
        """,
        constraints="=f,=f,f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _tanh_fma_exact_bf16_pack2(x):
    # Clamped tanh_bf16_d4 on [-2.75, 2.75] (0x4030 / 0xc030), pack=2 f32 -> f32
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 x, u, y, t, one, hi, lo, c0, c1, c2, c3;
            cvt.rn.bf16x2.f32 x, $3, $2;
            mov.b32 hi, 0x40304030;
            mov.b32 lo, 0xc030c030;
            min.bf16x2 x, x, hi;
            max.bf16x2 x, x, lo;
            and.b32 u, x, 0x7fff7fff;
            mov.b32 c0, 0x3f8d3f8d;
            mov.b32 c1, 0xbeb5beb5;
            mov.b32 c2, 0xbb33bb33;
            mov.b32 c3, 0x3c4b3c4b;
            mov.b32 y, c3;
            fma.rn.bf16x2 y, u, y, c2;
            fma.rn.bf16x2 y, u, y, c1;
            fma.rn.bf16x2 y, u, y, c0;
            mov.b32 t, 0;
            fma.rn.bf16x2 y, u, y, t;
            and.b32 y, y, 0x7fff7fff;
            mov.b32 one, 0x3f803f80;
            min.bf16x2 y, y, one;
            and.b32 t, x, 0x80008000;
            or.b32 y, y, t;
            shl.b32 lo, y, 16;
            and.b32 hi, y, 0xffff0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
        constraints="=f,=f,f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _tanh_psfu_bf16_pack2(x):
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 u, y, lo, hi;
            cvt.rn.bf16x2.f32 u, $3, $2;
            tanh.approx.bf16x2 y, u;
            shl.b32 lo, y, 16;
            and.b32 hi, y, 0xffff0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
        constraints="=f,=f,f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _tanh_fp32_sfu(x):
    return tl.inline_asm_elementwise(
        asm="tanh.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _flash_attn_fwd_kernel(
    Q, K, V, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    H, N_CTX, sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EXP_MODE: tl.constexpr,     # 0=fp32_sfu, 1=psfu_bf16, 2=fma_bf16_d2, 3=psfu_fp16, 4=fma_fp16_d3
    SOFTCAP_MODE: tl.constexpr, # 0=none, 1=fp32_tanh, 2=psfu_bf16_tanh, 3=fma_bf16_tanh
    SOFTCAP: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    q_offset = off_z * stride_qz + off_h * stride_qh
    k_offset = off_z * stride_kz + off_h * stride_kh
    v_offset = off_z * stride_vz + off_h * stride_vh
    o_offset = off_z * stride_oz + off_h * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + q_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs)

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634
    inv_softcap = 1.0 / SOFTCAP if SOFTCAP_MODE > 0 else 1.0
    softcap_log2e = SOFTCAP * 1.4426950408889634 if SOFTCAP_MODE > 0 else 1.0

    hi = (start_m + 1) * BLOCK_M
    for start_n in range(0, hi, BLOCK_N):
        k_ptrs = K + k_offset + (start_n + offs_n)[None, :] * stride_kn + offs_d[:, None] * stride_kk
        v_ptrs = V + v_offset + (start_n + offs_n)[:, None] * stride_vn + offs_d[None, :] * stride_vk
        k = tl.load(k_ptrs)
        qk = tl.dot(q, k)

        if SOFTCAP_MODE == 0:
            qk = qk * qk_scale
        else:
            z = qk * (sm_scale * inv_softcap)
            if SOFTCAP_MODE == 1:
                t = _tanh_fp32_sfu(z)
            elif SOFTCAP_MODE == 2:
                t = _tanh_psfu_bf16_pack2(z)
            else:
                t = _tanh_fma_exact_bf16_pack2(z)
            qk = t * softcap_log2e

        if start_n + BLOCK_N > start_m * BLOCK_M:
            mask = offs_m[:, None] >= (start_n + offs_n)[None, :]
            qk = tl.where(mask, qk, -1.0e6)

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        x_shift = qk - m_ij[:, None]
        if EXP_MODE == 0:
            p = tl.math.exp2(x_shift)
        elif EXP_MODE == 1:
            p = _exp2_psfu_bf16_pack2(x_shift)
        elif EXP_MODE == 2:
            p = _exp2_fma_exact_f32_scalar_pack2(x_shift)
        elif EXP_MODE == 3:
            p = _exp2_psfu_fp16_pack2(x_shift)
        else:
            p = _exp2_fma_exact_fp16_pack2(x_shift)

        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        v = tl.load(v_ptrs)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    acc = acc / l_i[:, None]
    o_ptrs = Out + o_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty))


def bench_callable(fn, warmup=10, iters=40):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(7):
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1) / iters)
    return statistics.median(times)


def run_part3a_flash_attention(sm_num):
    print("\n[Part 3A] Fused Causal FlashAttention Forward (Triton)...", flush=True)
    # On Blackwell B200 (sm_100), use N=4096 to saturate SMs; on Hopper/Ada use N=2048/1024
    B, H, N, D = (8, 32, 4096, 128) if sm_num >= 100 else ((8, 32, 2048, 128) if sm_num >= 90 else (4, 16, 1024, 128))
    sm_scale = 1.0 / math.sqrt(D)
    # Causal FLOPs = 2 * B * H * N^2 * D (2 matmuls of 2*N^2*D each, halved for causal)
    flops = 2.0 * B * H * N * N * D
    results = []

    for dtype_name, dtype, modes in [
        ("bf16", torch.bfloat16, [(0, "fp32_sfu")] + ([(1, "psfu_bf16")] if sm_num >= 90 else []) + [(2, "fma_exact_bf16_d2")]),
        ("fp16", torch.float16, [(0, "fp32_sfu"), (3, "psfu_fp16"), (4, "fma_exact_fp16_d3")]),
    ]:
        torch.manual_seed(42)
        q = torch.randn((B, H, N, D), device="cuda", dtype=dtype)
        k = torch.randn((B, H, N, D), device="cuda", dtype=dtype)
        v = torch.randn((B, H, N, D), device="cuda", dtype=dtype)
        # Reference in fp32
        ref_out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)

        BLOCK_M, BLOCK_N = (128, 64) if sm_num >= 90 else (64, 64)
        grid = (N // BLOCK_M, B * H)
        num_warps = 4
        num_stages = 3 if sm_num >= 90 else 2

        grp = dict(dtype=dtype_name, shape=[B, H, N, D], causal=True, softcap=0, variants=[])
        base_ms = None
        for mode_id, label in modes:
            out = torch.empty_like(q)

            def launch():
                _flash_attn_fwd_kernel[grid](
                    q, k, v, out,
                    *q.stride(), *k.stride(), *v.stride(), *out.stride(),
                    H, N, sm_scale,
                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D,
                    EXP_MODE=mode_id, SOFTCAP_MODE=0, SOFTCAP=30.0,
                    num_warps=num_warps, num_stages=num_stages,
                )

            ms = bench_callable(launch, warmup=8, iters=25)
            tflops = (flops / (ms * 1e-3)) / 1e12
            diff = (out.float() - ref_out).abs()
            max_err = float(diff.max().item())
            mean_err = float(diff.mean().item())
            if base_ms is None:
                base_ms = ms
            rec = dict(
                variant=label, ms=ms, tflops=tflops, speedup_vs_fp32_sfu=base_ms / ms,
                max_abs_err=max_err, mean_abs_err=mean_err,
            )
            grp["variants"].append(rec)
            print(
                f"  FA-{dtype_name} {label:20s}: {ms:6.3f} ms | {tflops:6.1f} TFLOP/s ({base_ms/ms:.3f}x) | max_err={max_err:.5f} mean_err={mean_err:.6f}",
                flush=True,
            )
        results.append(grp)

    # Part 3C: Gemma-2 style Softcap-30 Causal FlashAttention (BF16)
    print("\n[Part 3C] Fused Tanh-Softcap (cap=30) Causal FlashAttention (BF16)...", flush=True)
    torch.manual_seed(42)
    q = torch.randn((B, H, N, D), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((B, H, N, D), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((B, H, N, D), device="cuda", dtype=torch.bfloat16)
    # FP32 softcap reference (on a slice to avoid OOM if needed; B=8,H=32,N=2048 is 4GB in fp32 -> compute per batch)
    ref_chunks = []
    causal_mask = torch.triu(torch.ones((N, N), device="cuda", dtype=torch.bool), diagonal=1)
    for bi in range(B):
        s = torch.matmul(q[bi].float(), k[bi].float().transpose(-1, -2)) * sm_scale
        s = 30.0 * torch.tanh(s / 30.0)
        s.masked_fill_(causal_mask, float("-inf"))
        p = torch.softmax(s, dim=-1)
        ref_chunks.append(torch.matmul(p, v[bi].float()))
    ref_sc = torch.stack(ref_chunks, dim=0)

    BLOCK_M, BLOCK_N = (128, 64) if sm_num >= 90 else (64, 64)
    grid = (N // BLOCK_M, B * H)
    sc_modes = [(0, 1, "fp32_sfu")] + ([(1, 2, "psfu_bf16")] if sm_num >= 90 else []) + [(2, 3, "fma_exact_bf16")]
    grp_sc = dict(dtype="bf16", shape=[B, H, N, D], causal=True, softcap=30.0, variants=[])
    base_ms = None
    for exp_m, sc_m, label in sc_modes:
        out = torch.empty_like(q)

        def launch():
            _flash_attn_fwd_kernel[grid](
                q, k, v, out,
                *q.stride(), *k.stride(), *v.stride(), *out.stride(),
                H, N, sm_scale,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D,
                EXP_MODE=exp_m, SOFTCAP_MODE=sc_m, SOFTCAP=30.0,
                num_warps=4, num_stages=(3 if sm_num >= 90 else 2),
            )

        ms = bench_callable(launch, warmup=8, iters=25)
        tflops = (flops / (ms * 1e-3)) / 1e12
        diff = (out.float() - ref_sc).abs()
        max_err = float(diff.max().item())
        mean_err = float(diff.mean().item())
        if base_ms is None:
            base_ms = ms
        rec = dict(
            variant=label, ms=ms, tflops=tflops, speedup_vs_fp32_sfu=base_ms / ms,
            max_abs_err=max_err, mean_abs_err=mean_err,
        )
        grp_sc["variants"].append(rec)
        print(
            f"  FA-Softcap {label:16s}: {ms:6.3f} ms | {tflops:6.1f} TFLOP/s ({base_ms/ms:.3f}x) | max_err={max_err:.5f} mean_err={mean_err:.6f}",
            flush=True,
        )
    results.append(grp_sc)
    return results


# ---------------------------------------------------------------------------
# 6. Part 3B: Fused SwiGLU & Sigmoid-Gated MLP in Triton (BF16)
# ---------------------------------------------------------------------------
@triton.jit
def _swiglu_triton_kernel(gate_ptr, up_ptr, out_ptr, n_words, BLOCK: tl.constexpr, MODE: tl.constexpr):
    # MODE: 0=fp32_sfu, 1=psfu_tanh_bf16, 2=fma_exact_swish_d3 (with clamp [-6,6] & tail linear/0)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n_words
    g = tl.load(gate_ptr + i, mask=mask, other=0)
    u = tl.load(up_ptr + i, mask=mask, other=0)
    if MODE == 0:
        y = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b32 a, b, ua, ub;
                .reg .f32 fa, fb, ra, rb, fua, fub;
                and.b32 a, $1, 0x0000ffff;
                shl.b32 a, a, 16;
                and.b32 b, $1, 0xffff0000;
                mov.b32 fa, a;
                mov.b32 fb, b;
                mul.f32 ra, fa, 0fBFB8AA3B;
                mul.f32 rb, fb, 0fBFB8AA3B;
                ex2.approx.f32 ra, ra;
                ex2.approx.f32 rb, rb;
                add.f32 ra, ra, 0f3F800000;
                add.f32 rb, rb, 0f3F800000;
                rcp.approx.f32 ra, ra;
                rcp.approx.f32 rb, rb;
                mul.f32 ra, fa, ra;
                mul.f32 rb, fb, rb;
                and.b32 ua, $2, 0x0000ffff;
                shl.b32 ua, ua, 16;
                and.b32 ub, $2, 0xffff0000;
                mov.b32 fua, ua;
                mov.b32 fub, ub;
                mul.f32 ra, ra, fua;
                mul.f32 rb, rb, fub;
                cvt.rn.bf16x2.f32 $0, rb, ra;
            }
            """,
            constraints="=r,r,r", args=[g, u], dtype=tl.int32, is_pure=True, pack=1,
        )
    elif MODE == 1:
        y = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b32 h, t;
                mov.b32 h, 0x3f003f00;
                mul.rn.bf16x2 t, $1, h;
                tanh.approx.bf16x2 t, t;
                fma.rn.bf16x2 t, t, h, h;
                mul.rn.bf16x2 t, $1, t;
                mul.rn.bf16x2 $0, t, $2;
            }
            """,
            constraints="=r,r,r", args=[g, u], dtype=tl.int32, is_pure=True, pack=1,
        )
    else:
        # FMA-Exact swish_fwd D3 on [-6, 6]: for x > 6 sigmoid=1 -> swish=x; for x < -6 sigmoid=0 -> swish=0!
        # Clamp x_poly = clamp(g, -6, 6) for the sigmoid factor, then multiply by original g and u!
        y = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b32 x, u, y, t, hi, lo, c0, c1, c2;
                mov.b32 hi, 0x40c040c0;
                mov.b32 lo, 0xc0c0c0c0;
                min.bf16x2 x, $1, hi;
                max.bf16x2 x, x, lo;
                and.b32 u, x, 0x7fff7fff;
                mov.b32 c0, 0x3e8e3e8e;
                mov.b32 c1, 0xbd56bd56;
                mov.b32 c2, 0x3b593b59;
                mov.b32 y, c2;
                fma.rn.bf16x2 y, u, y, c1;
                fma.rn.bf16x2 y, u, y, c0;
                mov.b32 t, 0x3f003f00;
                fma.rn.bf16x2 y, x, y, t;
                mul.rn.bf16x2 y, $1, y;
                mul.rn.bf16x2 $0, y, $2;
            }
            """,
            constraints="=r,r,r", args=[g, u], dtype=tl.int32, is_pure=True, pack=1,
        )
    tl.store(out_ptr + i, y, mask=mask)


def run_part3b_swiglu(sm_num):
    print("\n[Part 3B] Fused SwiGLU MLP Kernel ([8192, 14336] BF16)...", flush=True)
    M, N = (8192, 14336) if sm_num >= 90 else (4096, 8192)
    torch.manual_seed(7)
    gate = (torch.randn((M, N), device="cuda", dtype=torch.bfloat16) * 1.5).contiguous()
    up = torch.randn((M, N), device="cuda", dtype=torch.bfloat16).contiguous()
    # FP64 reference on a slice (1M elements) for exact accuracy reporting
    g64 = gate[:64].double()
    u64 = up[:64].double()
    ref_slice = (F.silu(g64) * u64).float()

    total_bytes = 3 * M * N * 2  # 2 reads + 1 write in bf16
    results = []

    # PyTorch eager
    def run_eager():
        return F.silu(gate) * up

    ms_eager = bench_callable(run_eager, warmup=10, iters=30)
    out_e = run_eager()
    e_diff = (out_e[:64].float() - ref_slice).abs()
    results.append(dict(
        variant="pytorch_eager", ms=ms_eager, bw_gbs=(total_bytes / (ms_eager * 1e-3)) / 1e9,
        max_abs_err=float(e_diff.max().item()), mean_abs_err=float(e_diff.mean().item()),
    ))
    print(f"  SwiGLU pytorch_eager     : {ms_eager:.3f} ms | {results[-1]['bw_gbs']:6.1f} GB/s | max_err={results[-1]['max_abs_err']:.5f}", flush=True)

    # Triton packed kernels
    g_i32 = gate.view(torch.int32)
    u_i32 = up.view(torch.int32)
    out_i32 = torch.empty_like(g_i32)
    n_words = g_i32.numel()
    grid = (triton.cdiv(n_words, 1024),)
    modes = [(0, "triton_fp32_sfu")] + ([(1, "triton_psfu_tanh")] if sm_num >= 90 else []) + [(2, "triton_fma_exact_d3")]
    for mode_id, label in modes:
        def launch():
            _swiglu_triton_kernel[grid](g_i32, u_i32, out_i32, n_words, BLOCK=1024, MODE=mode_id, num_warps=8)

        ms = bench_callable(launch, warmup=10, iters=30)
        out_bf16 = out_i32.view(torch.bfloat16)
        diff = (out_bf16[:64].float() - ref_slice).abs()
        bw = (total_bytes / (ms * 1e-3)) / 1e9
        results.append(dict(
            variant=label, ms=ms, bw_gbs=bw, speedup_vs_eager=ms_eager / ms,
            max_abs_err=float(diff.max().item()), mean_abs_err=float(diff.mean().item()),
        ))
        print(f"  SwiGLU {label:18s}: {ms:.3f} ms | {bw:6.1f} GB/s ({ms_eager/ms:.2f}x vs eager) | max_err={results[-1]['max_abs_err']:.5f} mean_err={results[-1]['mean_abs_err']:.6f}", flush=True)

    return dict(shape=[M, N], dtype="bf16", variants=results)


def main():
    t0 = time.perf_counter()
    major, minor = torch.cuda.get_device_capability()
    sm_num = major * 10 + minor
    dev_name = torch.cuda.get_device_name()
    print(f"=== FMA-Exact Cloud GPU Suite on {dev_name} (sm_{major}{minor}) ===", flush=True)
    print(f"PyTorch {torch.__version__}, Triton {triton.__version__}, CUDA {torch.version.cuda}", flush=True)

    part1 = run_part1_triton_parity()
    part2 = run_part2_ptx_microbench()
    part3a = run_part3a_flash_attention(sm_num)
    part3b = run_part3b_swiglu(sm_num)

    payload = dict(
        device=dev_name,
        sm=f"sm_{major}{minor}",
        torch_version=torch.__version__,
        triton_version=triton.__version__,
        cuda_version=torch.version.cuda,
        total_seconds=round(time.perf_counter() - t0, 2),
        part1_triton_parity=part1,
        part2_ptx=part2,
        part3_flash_attention=part3a,
        part3_swiglu=part3b,
    )
    print("FMA_EXACT_JSON_START")
    print(json.dumps(payload, indent=2))
    print("FMA_EXACT_JSON_END")


if __name__ == "__main__":
    main()
