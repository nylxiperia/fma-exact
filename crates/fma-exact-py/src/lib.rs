use fma_exact::cert;
use fma_exact::codegen::{KernelSpec, emit_c_snippet, emit_ptx_kernel, emit_triton_kernel};
use fma_exact::float::{BF16, E4M3, E5M2, FP16, Format, Span};
use fma_exact::schedule::{Schedule, Shape, Tree};
use fma_exact::search::{Outcome, Problem};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::time::{Duration, Instant};

fn parse_format(name: &str) -> PyResult<Format> {
    match name.to_ascii_lowercase().as_str() {
        "bf16" => Ok(BF16),
        "fp16" => Ok(FP16),
        "e4m3" => Ok(E4M3),
        "e5m2" => Ok(E5M2),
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

fn validate_finite_coeffs(f: Format, coeffs: &[u16], tree: Tree, split: Option<usize>) -> PyResult<()> {
    let n = if split.is_some() {
        if coeffs.len() % 2 != 0 {
            return Err(PyValueError::new_err(
                "split search requires an even number of concatenated coefficients",
            ));
        }
        coeffs.len() / 2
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
    if coeffs.iter().any(|&c| f.mag(c) >= f.limit) {
        return Err(PyValueError::new_err(
            "all coefficients must be finite encodings in the target format",
        ));
    }
    Ok(())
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
    // Binary search first ordinal with value >= x.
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
    let f = parse_format(fmt)?;
    let Span(min_ord, max_ord) = f.finite();
    Ok((f.frac, f.sign, f.limit, f.one(), f.half(), min_ord, max_ord))
}

#[pyfunction]
fn encode_f64(fmt: &str, x: f64) -> PyResult<u16> {
    let f = parse_format(fmt)?;
    encode_nearest_finite(f, x)
}

#[pyfunction]
fn decode_u16(fmt: &str, bits: u16) -> PyResult<f64> {
    let f = parse_format(fmt)?;
    Ok(f.value(bits))
}

#[pyfunction]
fn to_ord(fmt: &str, bits: u16) -> PyResult<i32> {
    let f = parse_format(fmt)?;
    Ok(f.to_ord(bits))
}

#[pyfunction]
fn from_ord(fmt: &str, ord: i32) -> PyResult<u16> {
    let f = parse_format(fmt)?;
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
    let f = parse_format(fmt)?;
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
    let f = parse_format(fmt)?;
    let sh = parse_shape(shape)?;
    let tr = parse_tree(tree)?;
    validate_finite_coeffs(f, &coeffs, tr, None)?;
    if let Some(ref rc) = right_coeffs {
        if rc.len() != coeffs.len() {
            return Err(PyValueError::new_err(
                "right_coeffs must have the same length as coeffs",
            ));
        }
        validate_finite_coeffs(f, rc, tr, None)?;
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
    let f = parse_format(fmt)?;
    let sh = parse_shape(shape)?;
    let tr = parse_tree(tree)?;
    if targets.is_empty() {
        return Err(PyValueError::new_err("domain must contain at least one encoding"));
    }
    if let Some(lo) = ord_start {
        if sh != Shape::General {
            return Err(PyValueError::new_err(
                "signed/asymmetric ord_start is only supported with general_horner",
            ));
        }
        if split.is_some() {
            return Err(PyValueError::new_err(
                "split search is not supported with signed ord_start",
            ));
        }
        let Span(min_o, max_o) = f.finite();
        let hi = lo + targets.len() as i32 - 1;
        if lo < min_o || hi > max_o {
            return Err(PyValueError::new_err("ordinal range exceeds finite encodings"));
        }
        if tr == Tree::Estrin {
            for o in lo..=hi {
                let u = f.from_ord(o);
                if f.mul_rn(u, u) >= f.limit {
                    return Err(PyValueError::new_err(
                        "estrin tree requires x^2 to remain finite over the domain",
                    ));
                }
            }
        }
    } else {
        if start >= f.limit || clamp >= f.limit || start > clamp {
            return Err(PyValueError::new_err("invalid nonnegative encoding range [start, clamp]"));
        }
        if (clamp - start + 1) as usize != targets.len() {
            return Err(PyValueError::new_err(
                "targets length must match clamp - start + 1",
            ));
        }
        if tr == Tree::Estrin && f.mul_rn(clamp, clamp) >= f.limit {
            return Err(PyValueError::new_err(
                "estrin tree requires x^2 to remain finite over the domain",
            ));
        }
    }
    if mono && !matches!(sh, Shape::Centered | Shape::Offset | Shape::General) {
        return Err(PyValueError::new_err(
            "monotone constraint is supported for centered_odd, free_offset, and general_horner",
        ));
    }
    if let Some(j) = split
        && (j == 0 || j >= targets.len() || !mono || sh == Shape::General)
    {
        return Err(PyValueError::new_err(
            "split search requires monotone centered_odd or free_offset with 0 < split < count",
        ));
    }
    let s = Schedule {
        f,
        shape: sh,
        tree: tr,
        clamp,
    };
    Ok(Problem {
        s,
        start,
        ord_start,
        targets: targets.into_iter().map(|(a, b)| [a, b]).collect(),
        mono,
        fixed_first,
        split,
    })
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
    let p = build_problem(fmt, shape, tree, start, clamp, ord_start, targets, mono, fixed_first, None)?;
    for seed in &seeds {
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
    let p = build_problem(fmt, shape, tree, start, clamp, ord_start, targets, mono, fixed_first, split)?;
    validate_finite_coeffs(p.s.f, &seed, p.s.tree, split)?;
    if split.is_some() && seed.len() != 6 {
        return Err(PyValueError::new_err(
            "two-piece split search requires 6 concatenated coefficients (3 left + 3 right)",
        ));
    }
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
    let g: Vec<[Span; 2]> = goals
        .into_iter()
        .map(|((a0, a1), (b0, b1))| [Span(a0, a1), Span(b0, b1)])
        .collect();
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
    let f = parse_format(fmt)?;
    let sh = parse_shape(shape)?;
    let tr = parse_tree(tree)?;
    if start >= f.limit || clamp >= f.limit || start > clamp {
        return Err(PyValueError::new_err("invalid nonnegative range [start, clamp]"));
    }
    let count = (clamp - start + 1) as usize;
    if goals.len() != count {
        return Err(PyValueError::new_err("goals length must match clamp - start + 1"));
    }
    let n = if cut.is_some() { 3 } else { coeffs.len() };
    if !(2..=4).contains(&n) {
        return Err(PyValueError::new_err(format!(
            "Level-3 certificate export supports 2..=4 coefficients per piece (got {n})"
        )));
    }
    if mono && !matches!(sh, Shape::Centered | Shape::Offset) {
        return Err(PyValueError::new_err(
            "monotone Level-3 certificate export supports centered_odd and free_offset",
        ));
    }
    let s = Schedule {
        f,
        shape: sh,
        tree: tr,
        clamp,
    };
    let g: Vec<[Span; 2]> = goals
        .into_iter()
        .map(|((a0, a1), (b0, b1))| [Span(a0, a1), Span(b0, b1)])
        .collect();
    let coeff_str = coeffs
        .iter()
        .map(|c| c.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let header = format!(
        "FMA1 {fmt} {shape} {tree} {start} {count} {coeff_str} {} {name} {worst} {split}\n",
        usize::from(mono)
    );
    let stream = py.detach(|| cert::export(s, start, &g, n, mono, cut));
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
    let f = parse_format(fmt)?;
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
    let f = parse_format(fmt)?;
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
    let f = parse_format(fmt)?;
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
