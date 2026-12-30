//! Packed, two-lane PTX shared by the standalone and Triton entry points.
//! All constants are native encodings, never decimal conversions.
use std::fmt::Write;

#[derive(Clone, Copy, PartialEq)]
enum Form {
    Exp,
    Centered,
    Offset,
    Signed,
    Tanh,
    Estrin4,
}
use Form::*;
struct Kernel(&'static str, Form, &'static [u16]);
const KERNELS: &[Kernel] = &[
    Kernel("exp2_bf16_d2", Exp, &[0x3f2a, 0x3ea9]),
    Kernel("exp2_bf16_d3", Exp, &[0x3f31, 0x3e75, 0x3d8b]),
    Kernel("exp2_fp16_d3", Exp, &[0x3992, 0x332b, 0x2d18]),
    Kernel("tanh_bf16_d4", Tanh, &[0x3f8d, 0xbeb5, 0xbb33, 0x3c4b]),
    Kernel("sigmoid_bf16_d3", Centered, &[0x3e90, 0xbd5c, 0x3b62]),
    Kernel("sigmoid_bf16_d3_mono", Centered, &[0x3e1a, 0xbc47, 0x3a18]),
    Kernel(
        "sigmoid_bf16_d3_offset",
        Offset,
        &[0x3e91, 0xbd62, 0x3b63, 0x3e7c, 0x3dbb, 0xbc06],
    ),
    Kernel(
        "sigmoid_bf16_d3_signed",
        Signed,
        &[
            0x3ee6, 0x3e0c, 0x3c55, 0x3a4f, 0x3f0a, 0x3e68, 0xbd31, 0x3b52,
        ],
    ),
    Kernel(
        "sin_bf16_d4_estrin",
        Estrin4,
        &[0x3ad6, 0x3f80, 0x3bfe, 0xbe47, 0x3cde],
    ),
];
fn pack(v: u16) -> String {
    format!("0x{v:04x}{v:04x}")
}

impl Kernel {
    fn body(&self) -> String {
        let &Kernel(name, form, coeff) = self;
        let fp = name.contains("fp16");
        let op = if fp { "fma.rn.f16x2" } else { "fma.rn.bf16x2" };
        let one = pack(if fp { 0x3c00 } else { 0x3f80 });
        let mut s = String::from(
            "    .reg .b32 x, u, y, t, m, c<5>;\n    .reg .b16 a, b;\n    mov.b32 x, $1;\n    and.b32 u, x, 0x7fff7fff;\n",
        );
        let paired = matches!(form, Offset | Signed);
        let n = if paired { coeff.len() / 2 } else { coeff.len() };
        if paired {
            // The two sums cannot carry out of either 16-bit lane.
            // Replicate each comparison bit with one integer multiply.
            if form == Offset {
                writeln!(
                    s,
                    "    add.u32 m, u, {}; // |x| >= 2.25",
                    pack(0x8000 - 0x4010)
                )
                .unwrap();
            } else {
                s.push_str(
                    "    add.u32 m, u, 0x7fff7fff;\n    and.b32 m, m, x; // negative nonzero\n",
                );
            }
            s.push_str("    and.b32 m, m, 0x80008000;\n    shr.u32 m, m, 15;\n    mul.lo.u32 m, m, 65535;\n");
        }
        for i in 0..n {
            let a = pack(coeff[i]);
            if paired {
                let b = pack(coeff[n + i]);
                let (yes, no) = if form == Offset { (b, a) } else { (a, b) };
                writeln!(s, "    lop3.b32 c{i}, m, {yes}, {no}, 0xca;").unwrap();
            } else {
                writeln!(s, "    mov.b32 c{i}, {a};").unwrap();
            }
        }
        if form == Estrin4 {
            writeln!(
                s,
                "    mov.b32 m, 0;
    {op} t, u, u, m;
    {op} y, u, c3, c2;
    {op} y, t, c4, y;
    {op} c0, u, c1, c0;
    {op} y, t, y, c0;"
            )
            .unwrap();
        } else {
            let arg = if form == Signed { "x" } else { "u" };
            writeln!(s, "    mov.b32 y, c{};", n - 1).unwrap();
            for j in (0..n - 1).rev() {
                writeln!(s, "    {op} y, {arg}, y, c{j};").unwrap();
            }
            match form {
                Exp => writeln!(s, "    mov.b32 t, {one};\n    {op} y, u, y, t;").unwrap(),
                Offset | Centered => {
                    if form == Offset {
                        s.push_str("    and.b32 t, x, 0x80008000;\n    or.b32 t, t, 0x3f803f80;\n    lop3.b32 x, m, t, x, 0xca;\n");
                    }
                    writeln!(s, "    mov.b32 t, 0x3f003f00;\n    {op} y, x, y, t;").unwrap()
                }
                Tanh => writeln!(
                    s,
                    "    mov.b32 t, 0;
    {op} y, u, y, t;
    and.b32 y, y, 0x7fff7fff;
    mov.b32 {{a,b}}, y;
    min.u16 a, a, 0x3f80;
    min.u16 b, b, 0x3f80;
    mov.b32 y, {{a,b}};
    and.b32 t, x, 0x80008000;
    or.b32 y, y, t;"
                )
                .unwrap(),
                _ => {}
            }
        }
        s.push_str("    mov.b32 $0, y;\n");
        s
    }
}

pub fn ptx(target: &str) -> String {
    let version = match target {
        "sm_80" => "7.8",
        "sm_90" => "8.0",
        "sm_120" => "8.7",
        _ => panic!("unsupported target"),
    };
    let mut s = format!(
        ".version {version}\n.target {target}\n.address_size 64\n\n// n counts packed 32-bit words. Use aligned buffers and pad an odd tail.\n"
    );
    for k in KERNELS {
        let body = k.body().replace("$1", "src").replace("$0", "dst");
        writeln!(
            s,
            "
.visible .entry {}(.param .u64 input_ptr, .param .u64 output_ptr, .param .u32 n)
{{
    .reg .b32 src, dst, idx, block, size, count;
    .reg .b64 addr, outptr, offset;
    .reg .pred done;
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
    ld.global.b32 src, [addr];
    {{
{body}    }}
    st.global.b32 [outptr], dst;
    ret;
}}",
            k.0
        )
        .unwrap();
    }
    s
}

pub fn triton() -> String {
    let mut s = String::from(
        "# Generated for CUDA. Pass packed int32 input and output tensors.\nimport triton\nimport triton.language as tl\n",
    );
    for k in KERNELS {
        let body = k.body().replace('\n', "\n        ");
        writeln!(
            s,
            r#"

@triton.jit
def {}(src, dst, n_words, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i, mask=i < n_words, other=0)
    y = tl.inline_asm_elementwise(
        asm="""
        {{
        {body}}}
        """,
        constraints="=r,r", args=[x], dtype=tl.int32, is_pure=True, pack=1,
    )
    tl.store(dst + i, y, mask=i < n_words)"#,
            k.0
        )
        .unwrap();
    }
    s
}
