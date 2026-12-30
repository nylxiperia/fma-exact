# Generated for CUDA. Pass packed int32 input and output tensors.
import triton
import triton.language as tl


@triton.jit
def exp2_bf16_d2(src, dst, n_words, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i, mask=i < n_words, other=0)
    y = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 x, u, y, t, m, c<5>;
            .reg .b16 a, b;
            mov.b32 x, $1;
            and.b32 u, x, 0x7fff7fff;
            mov.b32 c0, 0x3f2a3f2a;
            mov.b32 c1, 0x3ea93ea9;
            mov.b32 y, c1;
            fma.rn.bf16x2 y, u, y, c0;
            mov.b32 t, 0x3f803f80;
            fma.rn.bf16x2 y, u, y, t;
            mov.b32 $0, y;
        }
        """,
        constraints="=r,r", args=[x], dtype=tl.int32, is_pure=True, pack=1,
    )
    tl.store(dst + i, y, mask=i < n_words)


@triton.jit
def exp2_bf16_d3(src, dst, n_words, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i, mask=i < n_words, other=0)
    y = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 x, u, y, t, m, c<5>;
            .reg .b16 a, b;
            mov.b32 x, $1;
            and.b32 u, x, 0x7fff7fff;
            mov.b32 c0, 0x3f313f31;
            mov.b32 c1, 0x3e753e75;
            mov.b32 c2, 0x3d8b3d8b;
            mov.b32 y, c2;
            fma.rn.bf16x2 y, u, y, c1;
            fma.rn.bf16x2 y, u, y, c0;
            mov.b32 t, 0x3f803f80;
            fma.rn.bf16x2 y, u, y, t;
            mov.b32 $0, y;
        }
        """,
        constraints="=r,r", args=[x], dtype=tl.int32, is_pure=True, pack=1,
    )
    tl.store(dst + i, y, mask=i < n_words)


@triton.jit
def exp2_fp16_d3(src, dst, n_words, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i, mask=i < n_words, other=0)
    y = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 x, u, y, t, m, c<5>;
            .reg .b16 a, b;
            mov.b32 x, $1;
            and.b32 u, x, 0x7fff7fff;
            mov.b32 c0, 0x39923992;
            mov.b32 c1, 0x332b332b;
            mov.b32 c2, 0x2d182d18;
            mov.b32 y, c2;
            fma.rn.f16x2 y, u, y, c1;
            fma.rn.f16x2 y, u, y, c0;
            mov.b32 t, 0x3c003c00;
            fma.rn.f16x2 y, u, y, t;
            mov.b32 $0, y;
        }
        """,
        constraints="=r,r", args=[x], dtype=tl.int32, is_pure=True, pack=1,
    )
    tl.store(dst + i, y, mask=i < n_words)


@triton.jit
def tanh_bf16_d4(src, dst, n_words, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i, mask=i < n_words, other=0)
    y = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 x, u, y, t, m, c<5>;
            .reg .b16 a, b;
            mov.b32 x, $1;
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
            mov.b32 {a,b}, y;
            min.u16 a, a, 0x3f80;
            min.u16 b, b, 0x3f80;
            mov.b32 y, {a,b};
            and.b32 t, x, 0x80008000;
            or.b32 y, y, t;
            mov.b32 $0, y;
        }
        """,
        constraints="=r,r", args=[x], dtype=tl.int32, is_pure=True, pack=1,
    )
    tl.store(dst + i, y, mask=i < n_words)


@triton.jit
def sigmoid_bf16_d3(src, dst, n_words, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i, mask=i < n_words, other=0)
    y = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 x, u, y, t, m, c<5>;
            .reg .b16 a, b;
            mov.b32 x, $1;
            and.b32 u, x, 0x7fff7fff;
            mov.b32 c0, 0x3e903e90;
            mov.b32 c1, 0xbd5cbd5c;
            mov.b32 c2, 0x3b623b62;
            mov.b32 y, c2;
            fma.rn.bf16x2 y, u, y, c1;
            fma.rn.bf16x2 y, u, y, c0;
            mov.b32 t, 0x3f003f00;
            fma.rn.bf16x2 y, x, y, t;
            mov.b32 $0, y;
        }
        """,
        constraints="=r,r", args=[x], dtype=tl.int32, is_pure=True, pack=1,
    )
    tl.store(dst + i, y, mask=i < n_words)


@triton.jit
def sigmoid_bf16_d3_mono(src, dst, n_words, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i, mask=i < n_words, other=0)
    y = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 x, u, y, t, m, c<5>;
            .reg .b16 a, b;
            mov.b32 x, $1;
            and.b32 u, x, 0x7fff7fff;
            mov.b32 c0, 0x3e1a3e1a;
            mov.b32 c1, 0xbc47bc47;
            mov.b32 c2, 0x3a183a18;
            mov.b32 y, c2;
            fma.rn.bf16x2 y, u, y, c1;
            fma.rn.bf16x2 y, u, y, c0;
            mov.b32 t, 0x3f003f00;
            fma.rn.bf16x2 y, x, y, t;
            mov.b32 $0, y;
        }
        """,
        constraints="=r,r", args=[x], dtype=tl.int32, is_pure=True, pack=1,
    )
    tl.store(dst + i, y, mask=i < n_words)


@triton.jit
def sigmoid_bf16_d3_offset(src, dst, n_words, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i, mask=i < n_words, other=0)
    y = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 x, u, y, t, m, c<5>;
            .reg .b16 a, b;
            mov.b32 x, $1;
            and.b32 u, x, 0x7fff7fff;
            add.u32 m, u, 0x3ff03ff0; // |x| >= 2.25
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
            fma.rn.bf16x2 y, x, y, t;
            mov.b32 $0, y;
        }
        """,
        constraints="=r,r", args=[x], dtype=tl.int32, is_pure=True, pack=1,
    )
    tl.store(dst + i, y, mask=i < n_words)


@triton.jit
def sigmoid_bf16_d3_signed(src, dst, n_words, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i, mask=i < n_words, other=0)
    y = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 x, u, y, t, m, c<5>;
            .reg .b16 a, b;
            mov.b32 x, $1;
            and.b32 u, x, 0x7fff7fff;
            add.u32 m, u, 0x7fff7fff;
            and.b32 m, m, x; // negative nonzero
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
            fma.rn.bf16x2 y, x, y, c0;
            mov.b32 $0, y;
        }
        """,
        constraints="=r,r", args=[x], dtype=tl.int32, is_pure=True, pack=1,
    )
    tl.store(dst + i, y, mask=i < n_words)


@triton.jit
def sin_bf16_d4_estrin(src, dst, n_words, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i, mask=i < n_words, other=0)
    y = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 x, u, y, t, m, c<5>;
            .reg .b16 a, b;
            mov.b32 x, $1;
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
            fma.rn.bf16x2 y, t, y, c0;
            mov.b32 $0, y;
        }
        """,
        constraints="=r,r", args=[x], dtype=tl.int32, is_pure=True, pack=1,
    )
    tl.store(dst + i, y, mask=i < n_words)
