use fma_exact::cert;
use fma_exact::codegen::{KernelSpec, emit_c_snippet, emit_ptx_kernel, emit_triton_kernel};
use fma_exact::float::{BF16, E4M3, E5M2, FP16, Format, Span};
use fma_exact::schedule::{Schedule, Shape, Tree};
use fma_exact::search::{Outcome, Problem};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::time::{Duration, Instant};

fn parse_format(name: &str) -> PyResult<(&'static str, Format)> {
    match name.to_ascii_lowercase().as_str() {
        "bf16" => Ok(("bf16", BF16)),
        "fp16" => Ok(("fp16", FP16)),
        "e4m3" => Ok(("e4m3", E4M3)),
        "e5m2" => Ok(("e5m2", E5M2)),
        _ => Err(PyValueError::new_err(format!(
            "unsupported format {name:?} (expected one of: bf16, fp16, e4m3, e5m2)"
        ))),
    }
}

fn parse_shape(name: &str) -> PyResult<Shape> {
    match name {
        "centered_odd" => Ok(Shape::Centered),
        "free_offset" => Ok(Shape::Offset),
        "odd_factorized" => Ok(Shape::Odd),
        "tanh_capped" => Ok(Shape::Tanh),
        "even" => Ok(Shape::Even),
        "x_times_centered_odd" => Ok(Shape::TimesCentered),
        "exp2_unit" => Ok(Shape::Exp2),
        "general_horner" => Ok(Shape::General),
        _ => Err(PyValueError::new_err(format!(
            "unsupported shape {name:?}"
        ))),
    }
}

fn parse_tree(name: &str) -> PyResult<Tree> {
    match name {
        "horner" => Ok(Tree::Horner),
        "estrin" => Ok(Tree::Estrin),
        _ => Err(PyValueError::new_err(format!(
            "unsupported tree {name:?} (expected 'horner' or 'estrin')"
        ))),
    }
}

fn check_encoding_width(f: Format, bits: u16, label: &str) -> PyResult<()> {
    if (bits as u32) >= (f.sign as u32) * 2 {
        return Err(PyValueError::new_err(format!(
            "{label} encoding 0x{bits:x} exceeds format bit width"
        )));
    }
    Ok(())
}

fn check_finite_encoding(f: Format, bits: u16, label: &str) -> PyResult<()> {
    check_encoding_width(f, bits, label)?;
    if f.mag(bits) >= f.limit {
        return Err(PyValueError::new_err(format!(
            "{label} encoding 0x{bits:x} must be finite"
        )));
    }
    Ok(())
}

fn validate_finite_coeffs(
    f: Format,
    coeffs: &[u16],
    tree: Tree,
    split: Option<usize>,
) -> PyResult<()> {
    let n = if split.is_some() {
        if coeffs.len() != 6 {
            return Err(PyValueError::new_err(
                "two-piece split search requires exactly 6 concatenated coefficients (3 left + 3 right)",
            ));
        }
        3
    } else {
        coeffs.len()
    };
    if !(2..=7).contains(&n) {
        return Err(PyValueError::new_err(format!(
            "coefficient count {n} out of supported range 2..=7"
        )));
    }
    if tree == Tree::Estrin && !(3..=5).contains(&n) {
        return Err(PyValueError::new_err(format!(
            "estrin tree supports 3..=5 coefficients (got {n})"
        )));
    }
    for &c in coeffs {
        check_finite_encoding(f, c, "coefficient")?;
    }
    Ok(())
}

fn validate_goal_span(f: Format, (a, b): (i32, i32), row: usize) -> PyResult<Span> {
    let Span(min_o, max_o) = f.finite();
    if a > b {
        // Preserve exact empty-span cut point (e.g. Span(k+1, k)) needed by cert.rs,
        // while keeping endpoints strictly within [min_o - 1, max_o + 1] to prevent i32 overflow.
        if a < min_o || a > max_o + 1 || b < min_o - 1 || b > max_o {
            return Err(PyValueError::new_err(format!(
                "empty goal span ({a}, {b}) at row {row} exceeds safe ordinal bounds"
            )));
        }
        return Ok(Span(a, b));
    }
    if a < min_o || b > max_o {
        return Err(PyValueError::new_err(format!(
            "goal span ({a}, {b}) at row {row} exceeds finite ordinal range [{min_o}, {max_o}]"
        )));
    }
    Ok(Span(a, b))
}

/// Round an f64 to the nearest-even finite encoding in `f` (saturating at max finite).
fn encode_nearest_finite(f: Format, x: f64) -> PyResult<u16> {
    if !x.is_finite() {
        return Err(PyValueError::new_err(format!(
            "cannot encode non-finite value {x}"
        )));
    }
    if x == 0.0 {
        return Ok(if x.is_sign_negative() { f.sign } else { 0 });
    }
    let Span(lo, hi) = f.finite();
    let max_val = f.value(f.from_ord(hi));
    if x >= max_val {
        return Ok(f.from_ord(hi));
    }
    if x <= -max_val {
        return Ok(f.from_ord(lo));
    }
    let mut l = lo;
    let mut r = hi;
    while l < r {
        let m = (l + r) >> 1;
        if f.value(f.from_ord(m)) < x {
            l = m + 1;
        } else {
            r = m;
        }
    }
    let upper = f.from_ord(l);
    if l == lo {
        return Ok(upper);
    }
    let lower = f.from_ord(l - 1);
    let du = (f.value(upper) - x).abs();
    let dl = (x - f.value(lower)).abs();
    if dl < du {
        Ok(lower)
    } else if du < dl {
        Ok(upper)
    } else if (lower & 1) == 0 {
        Ok(lower)
    } else {
        Ok(upper)
    }
}

#[pyfunction]
fn format_info(fmt: &str) -> PyResult<(i32, u16, u16, u16, u16, i32, i32)> {
    let (_, f) = parse_format(fmt)?;
    let Span(min_ord, max_ord) = f.finite();
    Ok((f.frac, f.sign, f.limit, f.one(), f.half(), min_ord, max_ord))
}

#[pyfunction]
fn encode_f64(fmt: &str, x: f64) -> PyResult<u16> {
    let (_, f) = parse_format(fmt)?;
    encode_nearest_finite(f, x)
}

#[pyfunction]
fn decode_u16(fmt: &str, bits: u16) -> PyResult<f64> {
    let (_, f) = parse_format(fmt)?;
    check_encoding_width(f, bits, "input")?;
    Ok(f.value(bits))
}

#[pyfunction]
fn to_ord(fmt: &str, bits: u16) -> PyResult<i32> {
    let (_, f) = parse_format(fmt)?;
    check_finite_encoding(f, bits, "input")?;
    Ok(f.to_ord(bits))
}

#[pyfunction]
fn from_ord(fmt: &str, ord: i32) -> PyResult<u16> {
    let (_, f) = parse_format(fmt)?;
    let Span(lo, hi) = f.finite();
    if ord < lo || ord > hi {
        return Err(PyValueError::new_err(format!(
            "ordinal {ord} out of finite range [{lo}, {hi}]"
        )));
    }
    Ok(f.from_ord(ord))
}

#[pyfunction]
fn fma_rn(fmt: &str, a: u16, b: u16, c: u16) -> PyResult<u16> {
    let (_, f) = parse_format(fmt)?;
    check_encoding_width(f, a, "a")?;
    check_encoding_width(f, b, "b")?;
    check_encoding_width(f, c, "c")?;
    Ok(f.fma_rn(a, b, c))
}

#[pyfunction]
#[pyo3(signature = (fmt, shape, tree, clamp, coeffs, inputs, split=None, right_coeffs=None))]
#[allow(clippy::too_many_arguments)]
fn eval_schedule(
    fmt: &str,
    shape: &str,
    tree: &str,
    clamp: u16,
    coeffs: Vec<u16>,
    inputs: Vec<u16>,
    split: Option<u16>,
    right_coeffs: Option<Vec<u16>>,
) -> PyResult<Vec<u16>> {
    let (_, f) = parse_format(fmt)?;
    let sh = parse_shape(shape)?;
    let tr = parse_tree(tree)?;
    check_finite_encoding(f, clamp, "clamp")?;
    if clamp >= f.sign {
        return Err(PyValueError::new_err("clamp must be a nonnegative finite encoding"));
    }
    validate_finite_coeffs(f, &coeffs, tr, None)?;
    if let Some(ref rc) = right_coeffs {
        if rc.len() != coeffs.len() {
            return Err(PyValueError::new_err(
                "right_coeffs must have the same length as coeffs",
            ));
        }
        validate_finite_coeffs(f, rc, tr, None)?;
    }
    if let Some(sp) = split {
        check_finite_encoding(f, sp, "split")?;
    }
    for &x in &inputs {
        check_encoding_width(f, x, "input")?;
    }
    let s = Schedule {
        f,
        shape: sh,
        tree: tr,
        clamp,
    };
    let out = match (split, right_coeffs) {
        (Some(sp), Some(rc)) => inputs
            .into_iter()
            .map(|x| s.lop3(x, sp, &coeffs, &rc))
            .collect(),
        (None, None) => inputs.into_iter().map(|x| s.eval(x, &coeffs)).collect(),
        _ => {
            return Err(PyValueError::new_err(
                "split and right_coeffs must either both be set or both be None",
            ));
        }
    };
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn build_problem(
    fmt: &str,
    shape: &str,
    tree: &str,
    start: u16,
    clamp: u16,
    ord_start: Option<i32>,
    targets: Vec<(f64, f64)>,
    mono: bool,
    fixed_first: bool,
    split: Option<usize>,
) -> PyResult<Problem> {
    let (_, f) = parse_format(fmt)?;
    let sh = parse_shape(shape)?;
    let tr = parse_tree(tree)?;
    if ord_start.is_none() {
        check_finite_encoding(f, start, "start")?;
        check_finite_encoding(f, clamp, "clamp")?;
        if start >= f.sign || clamp >= f.sign {
            return Err(PyValueError::new_err(
                "start and clamp must be nonnegative finite encodings",
            ));
        }
    }
    let s = Schedule {
        f,
        shape: sh,
        tree: tr,
        clamp,
    };
    let p = Problem {
        s,
        start,
        ord_start,
        targets: targets.into_iter().map(|(a, b)| [a, b]).collect(),
        mono,
        fixed_first,
        split,
    };
    p.validate().map_err(PyValueError::new_err)?;
    Ok(p)
}

#[pyfunction]
#[pyo3(signature = (fmt, shape, tree, start, clamp, targets, seeds, timeout_ms, mono=false, fixed_first=false, ord_start=None))]
#[allow(clippy::too_many_arguments)]
fn seed_search(
    py: Python<'_>,
    fmt: &str,
    shape: &str,
    tree: &str,
    start: u16,
    clamp: u16,
    targets: Vec<(f64, f64)>,
    seeds: Vec<Vec<u16>>,
    timeout_ms: u64,
    mono: bool,
    fixed_first: bool,
    ord_start: Option<i32>,
) -> PyResult<Vec<u16>> {
    if seeds.is_empty() {
        return Err(PyValueError::new_err("at least one seed vector is required"));
    }
    let p = build_problem(
        fmt,
        shape,
        tree,
        start,
        clamp,
        ord_start,
        targets,
        mono,
        fixed_first,
        None,
    )?;
    let expected_len = seeds[0].len();
    for seed in &seeds {
        if seed.len() != expected_len {
            return Err(PyValueError::new_err(
                "all seed vectors must have identical length",
            ));
        }
        validate_finite_coeffs(p.s.f, seed, p.s.tree, None)?;
    }
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    Ok(py.detach(|| p.seed(&seeds, deadline)))
}

#[pyfunction]
#[pyo3(signature = (fmt, shape, tree, start, clamp, targets, seed, radius, threads, timeout_ms, mono=false, fixed_first=false, split=None, ord_start=None))]
#[allow(clippy::too_many_arguments)]
fn optimize_search(
    py: Python<'_>,
    fmt: &str,
    shape: &str,
    tree: &str,
    start: u16,
    clamp: u16,
    targets: Vec<(f64, f64)>,
    seed: Vec<u16>,
    radius: i32,
    threads: usize,
    timeout_ms: u64,
    mono: bool,
    fixed_first: bool,
    split: Option<usize>,
    ord_start: Option<i32>,
) -> PyResult<(Vec<u16>, bool, u64)> {
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be >= 1"));
    }
    if !(0..=65536).contains(&radius) {
        return Err(PyValueError::new_err("radius must be in 0..=65536"));
    }
    let p = build_problem(
        fmt,
        shape,
        tree,
        start,
        clamp,
        ord_start,
        targets,
        mono,
        fixed_first,
        split,
    )?;
    validate_finite_coeffs(p.s.f, &seed, p.s.tree, split)?;
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    Ok(py.detach(|| p.optimize(&seed, radius, threads, deadline)))
}

#[pyfunction]
#[pyo3(signature = (fmt, shape, tree, start, clamp, goals, center, radius, threads, timeout_ms, mono=false, fixed_first=false, split=None, ord_start=None))]
#[allow(clippy::too_many_arguments)]
fn prove_search(
    py: Python<'_>,
    fmt: &str,
    shape: &str,
    tree: &str,
    start: u16,
    clamp: u16,
    goals: Vec<((i32, i32), (i32, i32))>,
    center: Vec<u16>,
    radius: i32,
    threads: usize,
    timeout_ms: u64,
    mono: bool,
    fixed_first: bool,
    split: Option<usize>,
    ord_start: Option<i32>,
) -> PyResult<(String, Vec<u16>, u64)> {
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be >= 1"));
    }
    if !(0..=65536).contains(&radius) {
        return Err(PyValueError::new_err("radius must be in 0..=65536"));
    }
    let dummy_targets = vec![(0.0, 0.0); goals.len()];
    let p = build_problem(
        fmt,
        shape,
        tree,
        start,
        clamp,
        ord_start,
        dummy_targets,
        mono,
        fixed_first,
        split,
    )?;
    validate_finite_coeffs(p.s.f, &center, p.s.tree, split)?;
    let mut g = Vec::with_capacity(goals.len());
    for (row, (gp, gn)) in goals.into_iter().enumerate() {
        g.push([
            validate_goal_span(p.s.f, gp, row)?,
            validate_goal_span(p.s.f, gn, row)?,
        ]);
    }
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let (out, nodes) = py.detach(|| p.prove(&center, radius, threads, deadline, &g));
    let (tag, witness) = match out {
        Outcome::Sat(c) => ("SAT".to_string(), c),
        Outcome::Unsat => ("UNSAT".to_string(), vec![]),
        Outcome::Timeout => ("TIMEOUT".to_string(), vec![]),
    };
    Ok((tag, witness, nodes))
}

#[pyfunction]
#[pyo3(signature = (fmt, shape, tree, start, clamp, goals, coeffs, mono, name, worst, split=0, cut=None))]
#[allow(clippy::too_many_arguments)]
fn export_cert_bytes<'py>(
    py: Python<'py>,
    fmt: &str,
    shape: &str,
    tree: &str,
    start: u16,
    clamp: u16,
    goals: Vec<((i32, i32), (i32, i32))>,
    coeffs: Vec<u16>,
    mono: bool,
    name: &str,
    worst: u16,
    split: u16,
    cut: Option<u16>,
) -> PyResult<Bound<'py, PyBytes>> {
    let (canon_fmt, f) = parse_format(fmt)?;
    let sh = parse_shape(shape)?;
    let tr = parse_tree(tree)?;
    if !matches!(
        sh,
        Shape::General | Shape::Exp2 | Shape::Centered | Shape::Offset | Shape::Tanh
    ) {
        return Err(PyValueError::new_err(format!(
            "unsupported FMA1 certificate shape {shape:?}"
        )));
    }
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(PyValueError::new_err(
            "certificate function name must be a non-empty ASCII token without whitespace",
        ));
    }
    check_finite_encoding(f, start, "start")?;
    check_finite_encoding(f, clamp, "clamp")?;
    if start >= f.sign || clamp >= f.sign || start > clamp {
        return Err(PyValueError::new_err(
            "invalid nonnegative range [start, clamp]",
        ));
    }
    let count = (clamp - start) as usize + 1;
    if goals.len() != count {
        return Err(PyValueError::new_err(
            "goals length must match clamp - start + 1",
        ));
    }
    let two_piece = sh == Shape::Offset;
    if two_piece {
        if coeffs.len() != 6 || tr != Tree::Horner || !mono {
            return Err(PyValueError::new_err(
                "free_offset FMA1 certificates require 6 coefficients, horner tree, and mono=True",
            ));
        }
        check_finite_encoding(f, split, "split")?;
        if split <= start || split > clamp {
            return Err(PyValueError::new_err(
                "free_offset split must satisfy start < split <= clamp",
            ));
        }
    } else {
        if split != 0 || cut.is_some() {
            return Err(PyValueError::new_err(
                "split and cut are only supported for free_offset FMA1 certificates",
            ));
        }
        if !(2..=4).contains(&coeffs.len()) {
            return Err(PyValueError::new_err(format!(
                "FMA1 certificate export supports 2..=4 coefficients (got {})",
                coeffs.len()
            )));
        }
    }
    let n = if two_piece { 3 } else { coeffs.len() };
    for &c in &coeffs {
        check_finite_encoding(f, c, "coefficient")?;
    }
    check_finite_encoding(f, worst, "worst")?;
    let w_mag = f.mag(worst);
    let signed_domain = matches!(sh, Shape::Centered | Shape::Offset | Shape::Tanh);
    if w_mag < start || w_mag > clamp || (!signed_domain && worst >= f.sign) {
        return Err(PyValueError::new_err(
            "worst input encoding lies outside the certificate domain",
        ));
    }
    let mut g = Vec::with_capacity(goals.len());
    for (row, (gp, gn)) in goals.into_iter().enumerate() {
        g.push([
            validate_goal_span(f, gp, row)?,
            validate_goal_span(f, gn, row)?,
        ]);
    }
    let s = Schedule {
        f,
        shape: sh,
        tree: tr,
        clamp,
    };
    let coeff_str = coeffs
        .iter()
        .map(|c| c.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let header = format!(
        "FMA1 {canon_fmt} {shape} {tree} {start} {count} {coeff_str} {} {name} {worst} {split}\n",
        usize::from(mono)
    );
    let stream = py
        .detach(|| cert::try_export(s, start, &g, n, mono, cut))
        .map_err(PyValueError::new_err)?;
    let mut out = header.into_bytes();
    out.extend(stream);
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (name, fmt, shape, tree, coeffs, target="sm_80", right_coeffs=None, split=None, clamp=None))]
#[allow(clippy::too_many_arguments)]
fn emit_ptx(
    name: &str,
    fmt: &str,
    shape: &str,
    tree: &str,
    coeffs: Vec<u16>,
    target: &str,
    right_coeffs: Option<Vec<u16>>,
    split: Option<u16>,
    clamp: Option<u16>,
) -> PyResult<String> {
    let (_, f) = parse_format(fmt)?;
    let sh = parse_shape(shape)?;
    let tr = parse_tree(tree)?;
    let spec = KernelSpec {
        name,
        f,
        shape: sh,
        tree: tr,
        coeffs: &coeffs,
        right_coeffs: right_coeffs.as_deref(),
        split,
        clamp,
    };
    emit_ptx_kernel(&spec, target).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (name, fmt, shape, tree, coeffs, right_coeffs=None, split=None, clamp=None))]
#[allow(clippy::too_many_arguments)]
fn emit_triton(
    name: &str,
    fmt: &str,
    shape: &str,
    tree: &str,
    coeffs: Vec<u16>,
    right_coeffs: Option<Vec<u16>>,
    split: Option<u16>,
    clamp: Option<u16>,
) -> PyResult<String> {
    let (_, f) = parse_format(fmt)?;
    let sh = parse_shape(shape)?;
    let tr = parse_tree(tree)?;
    let spec = KernelSpec {
        name,
        f,
        shape: sh,
        tree: tr,
        coeffs: &coeffs,
        right_coeffs: right_coeffs.as_deref(),
        split,
        clamp,
    };
    emit_triton_kernel(&spec).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (name, fmt, shape, tree, coeffs, right_coeffs=None, split=None, clamp=None))]
#[allow(clippy::too_many_arguments)]
fn emit_c(
    name: &str,
    fmt: &str,
    shape: &str,
    tree: &str,
    coeffs: Vec<u16>,
    right_coeffs: Option<Vec<u16>>,
    split: Option<u16>,
    clamp: Option<u16>,
) -> PyResult<String> {
    let (_, f) = parse_format(fmt)?;
    let sh = parse_shape(shape)?;
    let tr = parse_tree(tree)?;
    let spec = KernelSpec {
        name,
        f,
        shape: sh,
        tree: tr,
        coeffs: &coeffs,
        right_coeffs: right_coeffs.as_deref(),
        split,
        clamp,
    };
    emit_c_snippet(&spec).map_err(PyValueError::new_err)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(format_info, m)?)?;
    m.add_function(wrap_pyfunction!(encode_f64, m)?)?;
    m.add_function(wrap_pyfunction!(decode_u16, m)?)?;
    m.add_function(wrap_pyfunction!(to_ord, m)?)?;
    m.add_function(wrap_pyfunction!(from_ord, m)?)?;
    m.add_function(wrap_pyfunction!(fma_rn, m)?)?;
    m.add_function(wrap_pyfunction!(eval_schedule, m)?)?;
    m.add_function(wrap_pyfunction!(seed_search, m)?)?;
    m.add_function(wrap_pyfunction!(optimize_search, m)?)?;
    m.add_function(wrap_pyfunction!(prove_search, m)?)?;
    m.add_function(wrap_pyfunction!(export_cert_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(emit_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(emit_triton, m)?)?;
    m.add_function(wrap_pyfunction!(emit_c, m)?)?;
    Ok(())
}
