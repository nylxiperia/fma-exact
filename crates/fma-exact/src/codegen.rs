//! Packed, two-lane PTX shared by the standalone and Triton entry points,
//! plus general parametric PTX/Triton/C codegen for arbitrary synthesized programs.
//! All constants are native encodings, never decimal conversions.
use crate::float::{BF16, E4M3, E5M2, FP16, Format};
use crate::schedule::{Shape, Tree};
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
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n = tl.full((), n_words, dtype=tl.int64)
    x = tl.load(src + i, mask=i < n, other=0)
    y = tl.inline_asm_elementwise(
        asm="""
        {{
        {body}}}
        """,
        constraints="=r,r", args=[x], dtype=tl.int32, is_pure=True, pack=1,
    )
    tl.store(dst + i, y, mask=i < n)"#,
            k.0
        )
        .unwrap();
    }
    s
}

/// Parametric specification for emitting PTX, Triton, or C/CUDA code for any
/// synthesized native low-precision FMA polynomial program.
#[derive(Clone, Debug)]
pub struct KernelSpec<'a> {
    pub name: &'a str,
    pub f: Format,
    pub shape: Shape,
    pub tree: Tree,
    pub coeffs: &'a [u16],
    pub right_coeffs: Option<&'a [u16]>,
    pub split: Option<u16>,
    /// Optional magnitude clamp applied by symmetric shapes (and `TimesCentered` tail).
    pub clamp: Option<u16>,
}

const RESERVED_IDENTIFIERS: &[&str] = &[
    // Python keywords
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
    "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if",
    "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
    "while", "with", "yield", // C / CUDA keywords
    "auto", "case", "char", "const", "default", "do", "double", "enum", "extern", "float", "goto",
    "inline", "int", "long", "register", "restrict", "short", "signed", "sizeof", "static",
    "struct", "switch", "typedef", "union", "unsigned", "void", "volatile",
    // PTX directives/keywords
    "entry", "func", "reg", "param", "visible", "target", "version",
];

fn validate_encoding_width(f: Format, bits: u16, label: &str) -> Result<(), String> {
    if (bits as u32) >= (f.sign as u32) * 2 {
        return Err(format!("{label} encoding 0x{bits:x} exceeds format bit width"));
    }
    Ok(())
}

fn validate_spec(spec: &KernelSpec<'_>) -> Result<(), String> {
    if spec.name.is_empty()
        || !spec
            .name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        || !spec
            .name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
        || RESERVED_IDENTIFIERS.contains(&spec.name)
    {
        return Err(format!("invalid or reserved kernel identifier: {:?}", spec.name));
    }
    let n = spec.coeffs.len();
    match spec.tree {
        Tree::Horner if (2..=7).contains(&n) => {}
        Tree::Estrin if (3..=5).contains(&n) => {}
        _ => {
            return Err(format!(
                "unsupported coefficient count {n} for {:?} tree",
                spec.tree
            ));
        }
    }
    for &c in spec.coeffs {
        validate_encoding_width(spec.f, c, "coefficient")?;
        if spec.f.mag(c) >= spec.f.limit {
            return Err("coefficient encoding must be finite".into());
        }
    }
    if let Some(cap) = spec.clamp {
        validate_encoding_width(spec.f, cap, "clamp")?;
        if cap >= spec.f.limit || cap >= spec.f.sign {
            return Err("clamp must be a nonnegative finite encoding".into());
        }
    }
    match (spec.right_coeffs, spec.split) {
        (Some(right), Some(split)) => {
            if spec.shape == Shape::Exp2 {
                return Err("lop3 split is not supported for exp2_unit".into());
            }
            if right.len() != n {
                return Err("right_coeffs length must match coeffs length".into());
            }
            for &c in right {
                validate_encoding_width(spec.f, c, "right coefficient")?;
                if spec.f.mag(c) >= spec.f.limit {
                    return Err("right coefficient encoding must be finite".into());
                }
            }
            validate_encoding_width(spec.f, split, "split")?;
            if spec.f.mag(split) >= spec.f.limit {
                return Err("split encoding must be finite".into());
            }
            if spec.shape == Shape::General && split != 0 {
                return Err(
                    "general_horner lop3 split currently supports split=0 (signed split)".into(),
                );
            }
            if spec.shape != Shape::General {
                if split >= spec.f.sign || split == 0 {
                    return Err("magnitude split must be a positive nonzero encoding".into());
                }
                if let Some(cap) = spec.clamp
                    && split > cap
                {
                    return Err("magnitude split must not exceed clamp".into());
                }
            }
        }
        (None, None) => {}
        _ => return Err("right_coeffs and split must either both be set or both be None".into()),
    }
    Ok(())
}

fn emit_packed_body(spec: &KernelSpec<'_>) -> Result<String, String> {
    validate_spec(spec)?;
    if spec.f != BF16 && spec.f != FP16 {
        return Err(
            "PTX/Triton packed 2-lane FMA codegen supports bf16 and fp16; use emit_c_snippet for fp8"
                .into(),
        );
    }
    let op = if spec.f == FP16 {
        "fma.rn.f16x2"
    } else {
        "fma.rn.bf16x2"
    };
    let one_u16 = spec.f.one();
    let half_u16 = spec.f.half();
    let one = pack(one_u16);
    let half = pack(half_u16);
    let n = spec.coeffs.len();
    let paired = spec.right_coeffs.is_some();

    let mut s = String::from(
        "    .reg .b32 x, u, xs, y, t, tmp, m, c<7>;\n    .reg .b16 a, b;\n    mov.b32 x, $1;\n    and.b32 u, x, 0x7fff7fff;\n",
    );

    // Optional magnitude clamp for symmetric shapes (except TimesCentered, which uses clamp for tail).
    if let Some(cap) = spec.clamp
        && !matches!(spec.shape, Shape::General | Shape::Exp2 | Shape::TimesCentered)
    {
        writeln!(
            s,
            "    mov.b32 {{a,b}}, u;\n    min.u16 a, a, 0x{cap:04x};\n    min.u16 b, b, 0x{cap:04x};\n    mov.b32 u, {{a,b}};"
        )
        .unwrap();
        writeln!(
            s,
            "    and.b32 xs, x, 0x80008000;\n    or.b32 xs, xs, u;"
        )
        .unwrap();
    } else {
        s.push_str("    mov.b32 xs, x;\n");
    }

    // Optional branch-free lop3 coefficient selection.
    if let (Some(right), Some(split)) = (spec.right_coeffs, spec.split) {
        if spec.shape == Shape::General {
            // Negative nonzero mask (x < 0 -> m = 0xffff, x >= 0 -> m = 0x0000).
            s.push_str(
                "    add.u32 m, u, 0x7fff7fff;\n    and.b32 m, m, x;\n    and.b32 m, m, 0x80008000;\n    shr.u32 m, m, 15;\n    mul.lo.u32 m, m, 65535;\n",
            );
            for i in 0..n {
                writeln!(
                    s,
                    "    lop3.b32 c{i}, m, {}, {}, 0xca;",
                    pack(spec.coeffs[i]),
                    pack(right[i])
                )
                .unwrap();
            }
        } else {
            // Magnitude threshold mask (u >= split -> m = 0xffff, u < split -> m = 0x0000).
            writeln!(
                s,
                "    add.u32 m, u, {};\n    and.b32 m, m, 0x80008000;\n    shr.u32 m, m, 15;\n    mul.lo.u32 m, m, 65535;",
                pack(0x8000 - split)
            )
            .unwrap();
            for i in 0..n {
                writeln!(
                    s,
                    "    lop3.b32 c{i}, m, {}, {}, 0xca;",
                    pack(right[i]),
                    pack(spec.coeffs[i])
                )
                .unwrap();
            }
        }
    } else {
        for (i, &c) in spec.coeffs.iter().enumerate() {
            writeln!(s, "    mov.b32 c{i}, {};", pack(c)).unwrap();
        }
    }

    let arg = match spec.shape {
        Shape::General | Shape::Exp2 => "x",
        _ => "u",
    };

    // Polynomial evaluation (Horner or Estrin).
    match spec.tree {
        Tree::Horner => {
            writeln!(s, "    mov.b32 y, c{};", n - 1).unwrap();
            for j in (0..n - 1).rev() {
                writeln!(s, "    {op} y, {arg}, y, c{j};").unwrap();
            }
        }
        Tree::Estrin => {
            writeln!(s, "    mov.b32 tmp, 0;\n    {op} t, {arg}, {arg}, tmp;").unwrap();
            writeln!(s, "    {op} tmp, {arg}, c1, c0;").unwrap();
            match n {
                3 => writeln!(s, "    {op} y, t, c2, tmp;").unwrap(),
                4 => {
                    writeln!(s, "    {op} y, {arg}, c3, c2;").unwrap();
                    writeln!(s, "    {op} y, t, y, tmp;").unwrap();
                }
                5 => {
                    writeln!(s, "    {op} y, {arg}, c3, c2;").unwrap();
                    writeln!(s, "    {op} y, t, c4, y;").unwrap();
                    writeln!(s, "    {op} y, t, y, tmp;").unwrap();
                }
                _ => unreachable!(),
            }
        }
    }

    // Wrapper finish matching Schedule::finish / Schedule::lop3 bit-for-bit.
    match spec.shape {
        Shape::General | Shape::Even => {}
        Shape::Exp2 => {
            writeln!(s, "    mov.b32 t, {one};\n    {op} y, x, y, t;").unwrap();
        }
        Shape::Odd => {
            writeln!(
                s,
                "    mov.b32 t, 0;\n    {op} y, u, y, t;\n    and.b32 y, y, 0x7fff7fff;\n    and.b32 t, x, 0x80008000;\n    or.b32 y, y, t;"
            )
            .unwrap();
        }
        Shape::Tanh => {
            let nonfin_add = pack(0x8000 - spec.f.limit);
            writeln!(
                s,
                "    mov.b32 t, 0;\n    {op} y, u, y, t;\n    and.b32 tmp, y, 0x7fff7fff;\n    add.u32 t, tmp, {nonfin_add};\n    and.b32 t, t, 0x80008000;\n    shr.u32 t, t, 15;\n    mul.lo.u32 t, t, 65535;\n    mov.b32 {{a,b}}, tmp;\n    min.u16 a, a, 0x{one_u16:04x};\n    min.u16 b, b, 0x{one_u16:04x};\n    mov.b32 y, {{a,b}};\n    lop3.b32 y, t, tmp, y, 0xca;\n    and.b32 t, x, 0x80008000;\n    or.b32 y, y, t;"
            )
            .unwrap();
        }
        Shape::Centered => {
            writeln!(s, "    mov.b32 t, {half};\n    {op} y, xs, y, t;").unwrap();
        }
        Shape::Offset => {
            writeln!(
                s,
                "    and.b32 t, x, 0x80008000;\n    or.b32 t, t, {one};"
            )
            .unwrap();
            if paired {
                s.push_str("    lop3.b32 xs, m, t, xs, 0xca;\n");
            } else {
                s.push_str("    mov.b32 xs, t;\n");
            }
            writeln!(s, "    mov.b32 t, {half};\n    {op} y, xs, y, t;").unwrap();
        }
        Shape::TimesCentered => {
            writeln!(
                s,
                "    mov.b32 t, {half};\n    {op} t, x, y, t;\n    xor.b32 tmp, x, t;\n    and.b32 tmp, tmp, 0x80008000;\n    {op} y, x, t, tmp;"
            )
            .unwrap();
            if let Some(cap) = spec.clamp {
                let k = cap + 1;
                writeln!(
                    s,
                    "    add.u32 m, u, {};\n    and.b32 m, m, 0x80008000;\n    shr.u32 m, m, 15;\n    mul.lo.u32 m, m, 65535;\n    and.b32 t, x, 0x80008000;\n    shr.u32 t, t, 15;\n    mul.lo.u32 t, t, 65535;\n    not.b32 t, t;\n    and.b32 t, t, x;\n    lop3.b32 y, m, t, y, 0xca;",
                    pack(0x8000 - k)
                )
                .unwrap();
            }
        }
    }

    s.push_str("    mov.b32 $0, y;\n");
    Ok(s)
}

/// Emit a complete standalone PTX kernel for any synthesized `BF16` or `FP16` program.
pub fn emit_ptx_kernel(spec: &KernelSpec<'_>, target: &str) -> Result<String, String> {
    let version = match target {
        "sm_80" => "7.8",
        "sm_90" => "8.0",
        "sm_120" => "8.7",
        _ => return Err(format!("unsupported PTX target {target:?} (use sm_80, sm_90, sm_120)")),
    };
    let body = emit_packed_body(spec)?.replace("$1", "src").replace("$0", "dst");
    Ok(format!(
        ".version {version}
.target {target}
.address_size 64

// Generated by fma-exact. n counts packed 32-bit words (2 lanes/word).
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
}}
",
        spec.name
    ))
}

/// Emit a Triton `@triton.jit` inline-PTX kernel for any synthesized `BF16` or `FP16` program.
pub fn emit_triton_kernel(spec: &KernelSpec<'_>) -> Result<String, String> {
    let body = emit_packed_body(spec)?.replace('\n', "\n        ");
    Ok(format!(
        r#"# Generated by fma-exact for CUDA. Pass packed int32 input and output tensors.
import triton
import triton.language as tl


@triton.jit
def {}(src, dst, n_words, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n = tl.full((), n_words, dtype=tl.int64)
    x = tl.load(src + i, mask=i < n, other=0)
    y = tl.inline_asm_elementwise(
        asm="""
        {{
        {body}}}
        """,
        constraints="=r,r", args=[x], dtype=tl.int32, is_pure=True, pack=1,
    )
    tl.store(dst + i, y, mask=i < n)
"#,
        spec.name
    ))
}

/// Emit a portable C/CUDA header snippet carrying exact native hex bit encodings
/// (supports all four formats: BF16, FP16, OCP FP8 E4M3, and E5M2).
pub fn emit_c_snippet(spec: &KernelSpec<'_>) -> Result<String, String> {
    validate_spec(spec)?;
    let (fmt_name, bits_ty, width) = if spec.f == BF16 {
        ("bf16", "uint16_t", 4)
    } else if spec.f == FP16 {
        ("fp16", "uint16_t", 4)
    } else if spec.f == E4M3 {
        ("e4m3", "uint8_t", 2)
    } else if spec.f == E5M2 {
        ("e5m2", "uint8_t", 2)
    } else {
        ("custom", "uint16_t", 4)
    };
    let fmt_list = |arr: &[u16]| -> String {
        arr.iter()
            .map(|c| format!("0x{c:0width$x}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut s = String::new();
    writeln!(
        s,
        "/* Generated by fma-exact: format={fmt_name}, shape={:?}, tree={:?} */",
        spec.shape, spec.tree
    )
    .unwrap();
    writeln!(s, "#include <stdint.h>").unwrap();
    writeln!(
        s,
        "static const {bits_ty} {}_coeffs[{}] = {{ {} }};",
        spec.name,
        spec.coeffs.len(),
        fmt_list(spec.coeffs)
    )
    .unwrap();
    if let (Some(right), Some(split)) = (spec.right_coeffs, spec.split) {
        writeln!(
            s,
            "static const {bits_ty} {}_right_coeffs[{}] = {{ {} }};",
            spec.name,
            right.len(),
            fmt_list(right)
        )
        .unwrap();
        writeln!(
            s,
            "static const {bits_ty} {}_split = 0x{split:0width$x};",
            spec.name
        )
        .unwrap();
    }
    if let Some(cap) = spec.clamp {
        writeln!(
            s,
            "static const {bits_ty} {}_clamp = 0x{cap:0width$x};",
            spec.name
        )
        .unwrap();
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parametric_codegen_covers_all_shapes_and_rejects_invalid() {
        let shapes = [
            (Shape::General, Tree::Horner, &[0x3f80u16, 0x3f00, 0x3e80][..]),
            (Shape::Exp2, Tree::Horner, &[0x3f2a, 0x3ea9]),
            (Shape::Even, Tree::Horner, &[0x3f80, 0x3b5e, 0xbf03]),
            (Shape::Odd, Tree::Estrin, &[0x3ad6, 0x3f80, 0x3bfe, 0xbe47, 0x3cde]),
            (Shape::Tanh, Tree::Horner, &[0x3f8d, 0xbeb5, 0xbb33, 0x3c4b]),
            (Shape::Centered, Tree::Horner, &[0x3e90, 0xbd5c, 0x3b62]),
            (Shape::TimesCentered, Tree::Horner, &[0x3ef4, 0xbe0b, 0x3b7d, 0x3b18]),
        ];
        for (i, (shape, tree, coeffs)) in shapes.iter().enumerate() {
            let name = format!("k_{i}");
            let spec = KernelSpec {
                name: &name,
                f: BF16,
                shape: *shape,
                tree: *tree,
                coeffs,
                right_coeffs: None,
                split: None,
                clamp: Some(0x40c0),
            };
            let ptx = emit_ptx_kernel(&spec, "sm_120").unwrap();
            assert!(ptx.contains(&format!(".visible .entry {name}(")));
            assert!(ptx.contains("fma.rn.bf16x2"));
            let tr = emit_triton_kernel(&spec).unwrap();
            assert!(tr.contains(&format!("def {name}(")));
            let c = emit_c_snippet(&spec).unwrap();
            assert!(c.contains(&format!("{name}_coeffs")));
        }
        let fp8_spec = KernelSpec {
            name: "exp2_e4m3",
            f: E4M3,
            shape: Shape::Exp2,
            tree: Tree::Horner,
            coeffs: &[0x33, 0x29],
            right_coeffs: None,
            split: None,
            clamp: None,
        };
        assert!(emit_ptx_kernel(&fp8_spec, "sm_80").is_err());
        assert!(emit_c_snippet(&fp8_spec).unwrap().contains("0x33, 0x29"));
    }
}
