"""Comprehensive test suite for fma-exact v0.2.0 including all adversarial regression tests."""

from __future__ import annotations

import ast
import ctypes as ct
import json
import math
import struct
import sys
import zlib
from dataclasses import FrozenInstanceError
from fractions import Fraction
from pathlib import Path

import pytest
from fma_exact import _core, synthesize, verify_cert
from fma_exact.builtins import HAS_FLINT, compile_math_expr, eval_builtin_interval
from fma_exact.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[1]


def test_builtin_exp2_matches_paper_certified_optimum():
    res = synthesize("exp2", (0.0, 0.99609375), fmt="bf16", degree=2, certify=True, timeout=15.0)
    assert res.status == "PROVEN_GLOBAL_OPTIMAL"
    assert res.hex_coeffs == ["0x3f2a", "0x3ea9"]
    assert res.max_error == pytest.approx(0.00668739817116109, rel=1e-7)
    rep = res.verify("exp2")
    assert rep["ok"] and rep["bit_exact_oracle_match"] and not rep["replay_only"]
    cert_py = res.verify_cert(use_flint=False)
    assert cert_py["ok"] and cert_py["leaves"] > 0
    lo_b, hi_b = cert_py["error_bounds"]
    lo_ex, hi_ex = cert_py["error_bounds_exact"]
    assert Fraction.from_float(lo_b) <= lo_ex <= hi_ex <= Fraction.from_float(hi_b)
    if HAS_FLINT:
        cert_flint = res.verify_cert(use_flint=True)
        assert cert_flint["ok"] and cert_flint["leaves"] == cert_py["leaves"]


def test_all_four_formats_synthesize_and_verify():
    for fmt in ("bf16", "fp16", "e4m3", "e5m2"):
        hi = 0.99 if fmt in ("bf16", "fp16") else 0.875
        res = synthesize("exp2", (0.0, hi), fmt=fmt, degree=2, timeout=10.0)
        assert res.status == "PROVEN_GLOBAL_OPTIMAL"
        rep = res.verify("exp2")
        assert rep["ok"] and rep["checked_inputs"] > 0


def test_custom_lambda_asymmetric_and_negative_domains():
    fn = lambda x: math.log1p(math.exp(x))
    res = synthesize(fn, (-1.0, 2.0), fmt="e4m3", degree=2, shape="general_horner", timeout=10.0)
    # Without an interval oracle, binary64-only search reports PROVEN_F64_GLOBAL (not PROVEN_GLOBAL_OPTIMAL).
    assert res.status == "PROVEN_F64_GLOBAL"
    assert res.verify(fn)["ok"]
    # Replay-only verify (no target provided) returns max_error=None, never 0.0.
    rep_only = res.verify()
    assert rep_only["ok"] and rep_only["replay_only"] is True and rep_only["max_error"] is None
    assert res.eval(0.0) == pytest.approx(math.log(2.0), abs=res.max_error + 1e-6)

    res_neg = synthesize(fn, (-2.0, -0.5), fmt="e4m3", degree=2, shape="general_horner", timeout=10.0)
    assert res_neg.status == "PROVEN_F64_GLOBAL"
    assert res_neg.verify(fn)["ok"]


def test_p0_01_erf_and_gelu_preserve_strict_tail():
    lo, hi = eval_builtin_interval("erf", Fraction(10), use_flint=False)
    assert lo < hi <= Fraction(1), f"erf(10) collapsed to false singleton: {(lo, hi)}"
    glo, ghi = eval_builtin_interval("gelu", Fraction(-14), use_flint=False)
    assert glo < Fraction(0) and glo < ghi <= Fraction(0)


def test_p0_02_arb_large_magnitude_exact_enclosure():
    if not HAS_FLINT:
        pytest.skip("python-flint not installed")
    lo, hi = eval_builtin_interval("exp2", Fraction(200), use_flint=True)
    exact = Fraction(1 << 200)
    assert lo <= exact <= hi


def test_p0_03_certified_proof_beats_f64_underflow_and_rescues_inaccurate_guidance():
    # Exact regression for sigmoid_bwd(40), tanh_bwd(20), gelu(-10)
    r_sig = synthesize("sigmoid_bwd", (40.0, 40.0), fmt="bf16", degree=1, timeout=10.0)
    assert r_sig.status == "PROVEN_GLOBAL_OPTIMAL"
    assert r_sig.max_error < 1e-19  # beats 0 (4.25e-18) by >500x

    r_th = synthesize("tanh_bwd", (20.0, 20.0), fmt="bf16", degree=1, timeout=10.0)
    assert r_th.status == "PROVEN_GLOBAL_OPTIMAL"
    assert r_th.max_error < 1e-18

    r_gelu = synthesize("gelu", (-10.0, -10.0), fmt="bf16", degree=1, timeout=10.0)
    assert r_gelu.status == "PROVEN_GLOBAL_OPTIMAL"
    assert r_gelu.max_error < 1e-23

    # Deliberately inaccurate float64 callback paired with an exact interval oracle:
    # the independent prove_search loop MUST catch the discrepancy and find the true optimum!
    r_rescued = synthesize(
        lambda _x: 0.0,
        (1.0, 1.0),
        fmt="e4m3",
        degree=1,
        interval_fn=lambda _xf: (Fraction(1), Fraction(1)),
        timeout=10.0,
    )
    assert r_rescued.status == "PROVEN_GLOBAL_OPTIMAL"
    assert r_rescued.max_error == 0.0


def test_p0_04_nan_and_inf_targets_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        synthesize(lambda _x: float("nan"), (0.0, 0.0), fmt="e4m3", degree=1)
    with pytest.raises(ValueError, match="non-finite"):
        synthesize(lambda _x: float("inf"), (0.0, 0.0), fmt="e4m3", degree=1)
    res = synthesize("exp2", (0.0, 0.5), fmt="e4m3", degree=2, timeout=5.0)
    with pytest.raises(ValueError, match="non-finite"):
        res.verify(lambda _x: float("nan"))


def test_p0_05_06_07_08_false_certificates_rejected():
    # P0-05: forged tanh_capped cert on non-odd target `elu`
    forged_elu = (
        b"FMA1 e4m3 tanh_capped horner 56 1 56,0 0 elu 56 0\n"
        + struct.pack("<BH", 128, 56)
    )
    with pytest.raises(ValueError):
        verify_cert(forged_elu, use_flint=False)

    # P0-07: unsupported shapes (`odd_factorized`, `garbage`)
    leaf = struct.pack("<BH", 128, 0)
    for bad_shape in (b"odd_factorized", b"x_times_centered_odd", b"garbage"):
        forged_shape = (
            b"FMA1 e4m3 " + bad_shape + b" horner 0 1 56,0 0 cos 0 0\n"
            + struct.pack("<Bh", 0, 55)
            + leaf
            + leaf
        )
        with pytest.raises(ValueError):
            verify_cert(forged_shape, use_flint=False)

    # P0-08: witness-tie elimination with unseparated non-witness interval
    forged_tie = (
        b"FMA1 e4m3 exp2_unit horner 0 2 0,0 0 custom 0 0\n"
        + struct.pack("<BH", 128, 0)
    )
    with pytest.raises(ValueError):
        verify_cert(
            forged_tie,
            interval_fn=lambda x: (Fraction(2), Fraction(2)) if x else (Fraction(5, 4), Fraction(2)),
        )

    # P0-06: verify tanh negative interval [-4, 0] is NOT falsely collapsed to [0, 0]
    # Exact odd target defined by tanh_capped with coeffs [-3, 4] on E4M3 48..56 has 0 optimal error.
    forged_tanh_leaf = (
        b"FMA1 e4m3 tanh_capped horner 48 1 155,52 0 custom 48 0\n"
        + struct.pack("<BH", 128, 48)
    )
    with pytest.raises(ValueError):
        verify_cert(forged_tanh_leaf, interval_fn=lambda _x: (Fraction(0), Fraction(0)))


def test_p0_10_11_12_13_no_ffi_panics_and_estrin_certs():
    # P0-10: exact singleton targets must never panic through PyO3
    for fn_name, dom, deg in (("exp2", (0.0, 0.0), 2), ("sqrt", (1.0, 1.0), 1), ("log", (1.0, 1.0), 1)):
        try:
            r = synthesize(fn_name, dom, fmt="e4m3", degree=deg, certify=True, timeout=5.0)
            assert r.verify_cert(use_flint=False)["ok"]
        except ValueError:
            pass  # clean Python ValueError (never PanicException!)

    # P0-11: split optimization must reject invalid non-monotone seed and Estrin split
    best, done, _ = _core.optimize_search(
        "e4m3", "centered_odd", "horner", 55, 56,
        [(0.75, 0.25), (0.5, 0.5)], [40, 0, 0, 0, 0, 0],
        0, 1, 100, mono=True, split=1,
    )
    assert done and best == []
    with pytest.raises(ValueError):
        _core.optimize_search(
            "e4m3", "centered_odd", "estrin", 55, 56,
            [(0.75, 0.25), (0.5, 0.5)], [40, 0, 0, 0, 0, 0],
            0, 1, 100, mono=True, split=1,
        )

    # P0-12: fixed_first with split must be rejected cleanly
    with pytest.raises(ValueError):
        _core.prove_search(
            "e4m3", "centered_odd", "horner", 56, 57,
            [((53, 53), (-127, 126)), ((53, 56), (-127, 126))],
            [41, 0, 0, 42, 0, 0], 1, 1, 500, mono=True, fixed_first=True, split=1,
        )

    # P0-13: Estrin exp2 & tanh Level-3 certs must export AND verify cleanly!
    r_e2 = synthesize("exp2", (0.0, 0.875), fmt="e4m3", degree=3, tree="estrin", certify=True, timeout=15.0)
    assert r_e2.verify_cert(use_flint=False)["ok"]
    r_th = synthesize("tanh", (-1.0, 1.0), fmt="e4m3", degree=3, tree="estrin", certify=True, timeout=15.0)
    assert r_th.verify_cert(use_flint=False)["ok"]


def test_p1_validation_boundaries_and_extreme_inputs():
    # P1-01: single-piece free_offset certify=True rejected cleanly
    with pytest.raises(ValueError):
        synthesize("sigmoid", (-0.5, 0.5), fmt="e4m3", degree=2, shape="free_offset", certify=True)

    # P1-02: asymmetric domain rejected for symmetric shape
    with pytest.raises(ValueError, match="symmetric"):
        synthesize(lambda x: x, (1.0, 1.0), fmt="e4m3", degree=1, shape="even")

    # P1-03: singleton domain seed does not evaluate outside domain
    r_s = synthesize(lambda x: math.sqrt(1.0 - x), (1.0, 1.0), fmt="e4m3", degree=1, timeout=5.0)
    assert r_s.max_error == 0.0

    # P1-04 & P1-05: bad seed length & pin_first + certify rejected
    with pytest.raises(ValueError):
        synthesize(lambda _x: 1.0, (0.0, 0.0), fmt="e4m3", degree=1, seeds=[[0, 0, 0]])
    with pytest.raises(ValueError):
        synthesize("exp2", (0.0, 0.5), fmt="e4m3", degree=2, pin_first=True, certify=True)

    # P1-07: negative zero semantics preserved in verify()
    r_nz = synthesize(
        lambda x: math.copysign(1.0, x), (-0.0, 0.0), fmt="e4m3", degree=1, shape="general_horner"
    )
    # Note: [-0.0, 0.0] in general_horner has lo=0.0, test [-0.5, 0.5] which includes both -0.0 and +0.0!
    r_nz = synthesize(
        lambda x: math.copysign(1.0, x), (-0.5, 0.5), fmt="e4m3", degree=1, shape="general_horner"
    )
    assert r_nz.verify(lambda x: math.copysign(1.0, x))["max_error"] == pytest.approx(r_nz.max_error)

    # P1-08: SynthesisResult is frozen (immutable coeffs)
    with pytest.raises(FrozenInstanceError):
        r_nz.coeffs = (0, 0)  # type: ignore[misc]

    # P1-10: FP8 high bits rejected everywhere
    with pytest.raises(ValueError):
        _core.decode_u16("e4m3", 0x138)
    with pytest.raises(ValueError):
        _core.emit_c("demo", "e4m3", "general_horner", "horner", [0x138, 0])

    # P1-11: i32 ordinal overflow & out-of-range goal spans rejected
    with pytest.raises(ValueError):
        _core.optimize_search(
            "e4m3", "general_horner", "horner", 0, 0, [(0.0, 0.0), (0.0, 0.0)],
            [0, 0], 1, 1, 100, ord_start=2147483647,
        )
    with pytest.raises(ValueError):
        _core.prove_search(
            "e4m3", "centered_odd", "horner", 0, 0, [((-127, 2147483647), (-127, 126))],
            [0, 0], 0, 1, 100,
        )

    # P1-13: extreme BF16 inputs never raise decimal.Overflow
    for fn_name, x_val in (("sigmoid", -float(1 << 24)), ("tanh", float(1 << 24)), ("softplus", float(1 << 24))):
        lo, hi = eval_builtin_interval(fn_name, Fraction(int(x_val)), use_flint=False)
        assert lo <= hi

    # P2-01 & P2-02: FP8 clamp hex width & reserved identifiers
    c_fp8 = _core.emit_c("demo", "e4m3", "even", "horner", [0x38, 0x00], clamp=0x38)
    assert "0x38;" in c_fp8 and "0x0038" not in c_fp8
    with pytest.raises(ValueError):
        _core.emit_triton("class", "bf16", "general_horner", "horner", [0x3f80, 0])


def test_monotone_signed_general_and_centered_sigmoid():
    res_gen = synthesize(
        "sigmoid",
        (-1.0, 1.0),
        fmt="e4m3",
        degree=2,
        shape="general_horner",
        monotone=True,
        timeout=10.0,
    )
    assert res_gen.status == "PROVEN_GLOBAL_OPTIMAL"
    rep = res_gen.verify("sigmoid")
    assert rep["ok"] and rep["decreases"] == 0

    res_sig = synthesize(
        "sigmoid",
        (-2.0, 2.0),
        fmt="e4m3",
        degree=3,
        shape="centered_odd",
        monotone=True,
        certify=True,
        timeout=10.0,
    )
    assert res_sig.status == "PROVEN_GLOBAL_OPTIMAL"
    assert res_sig.verify("sigmoid")["decreases"] == 0
    assert res_sig.verify_cert(use_flint=False)["ok"]


def test_estrin_and_symmetric_shapes_codegen():
    cases = [
        ("exp2", (0.0, 0.99609375), "bf16", 2, "exp2_unit", "horner"),
        ("rsqrt", (1.0, 3.984375), "bf16", 2, "general_horner", "estrin"),
        (math.cos, (-1.5, 1.5), "bf16", 2, "even", "horner"),
        (math.sin, (-1.5, 1.5), "bf16", 3, "odd_factorized", "estrin"),
        (math.tanh, (-2.0, 2.0), "bf16", 3, "tanh_capped", "horner"),
        (lambda x: 1.0 / (1.0 + math.exp(-x)), (-4.0, 4.0), "bf16", 3, "centered_odd", "horner"),
        (
            lambda x: 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0))),
            (-3.0, 3.0),
            "bf16",
            3,
            "x_times_centered_odd",
            "horner",
        ),
    ]
    for fn_name, dom, fmt, deg, shape, tree in cases:
        res = synthesize(
            fn_name, dom, fmt=fmt, degree=deg, shape=shape, tree=tree, radius=4, timeout=4.0
        )
        assert res.coeffs, f"empty coeffs for {fn_name}/{shape}/{tree}"
        assert res.verify(fn_name)["ok"]
        ptx = res.to_ptx("sm_120")
        assert ".visible .entry" in ptx and "fma.rn.bf16x2" in ptx
        triton_src = res.to_triton()
        assert ".to(tl.int64)" in triton_src
        ast.parse(triton_src)
        c_src = res.to_c()
        assert "_coeffs[" in c_src


def test_pure_python_decimal_intervals_sound_against_arb():
    if not HAS_FLINT:
        pytest.skip("python-flint not installed")
    for name in (
        "exp2", "exp", "log2", "log", "sigmoid", "sigmoid_bwd",
        "tanh", "tanh_bwd", "silu", "silu_bwd", "gelu", "gelu_bwd",
        "rsqrt", "sqrt", "sin", "cos", "erf", "softplus", "mish", "elu",
    ):
        pts = (
            [Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(7, 2)]
            if name in ("log2", "log", "rsqrt", "sqrt")
            else [Fraction(-5, 2), Fraction(-1, 2), Fraction(0), Fraction(1, 3), Fraction(5, 2)]
        )
        for xf in pts:
            d_lo, d_hi = eval_builtin_interval(name, xf, use_flint=False)
            a_lo, a_hi = eval_builtin_interval(name, xf, use_flint=True)
            assert d_lo <= d_hi and a_lo <= a_hi
            assert max(d_lo, a_lo) <= min(d_hi, a_hi), f"disjoint intervals for {name}({xf})"
            assert float(d_hi - d_lo) < 1e-30


def test_verify_existing_paper_certs_with_pure_python():
    cert_dir = ROOT / "results" / "certs"
    sample = cert_dir / "exp2_bf16_d2_horner.cert"
    if not sample.exists():
        pytest.skip("sample paper cert not present")
    out = verify_cert(sample, use_flint=False)
    assert out["ok"] and out["leaves"] > 0
    lo_b, hi_b = out["error_bounds"]
    lo_ex, hi_ex = out["error_bounds_exact"]
    assert Fraction.from_float(lo_b) <= lo_ex <= hi_ex <= Fraction.from_float(hi_b)

    raw = zlib.decompress(sample.read_bytes())
    with pytest.raises((ValueError, zlib.error, struct.error)):
        verify_cert(zlib.compress(raw[:-8]), use_flint=False)


def test_safe_expr_compiler_and_cli(capsys, tmp_path):
    fn = compile_math_expr("1 / (1 + exp(-x))")
    assert fn(0.0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        compile_math_expr("__import__('os').system('echo bad')")
    with pytest.raises(ValueError):
        compile_math_expr("10 ** 1000")(0.0)
    with pytest.raises(ValueError):
        compile_math_expr("0.0 / 0.0")(0.0)

    assert cli_main(["list"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert "bf16" in listed["formats"] and "exp2" in listed["functions"]

    # P1-19: --domain=-2,2 syntax works across Python 3.9–3.14
    rc_neg = cli_main(
        ["synth", "--expr", "1/(1+exp(-x))", "--domain=-1,1", "--fmt", "e4m3", "--degree", "2", "--mono", "--json"]
    )
    assert rc_neg == 0
    neg_out = json.loads(capsys.readouterr().out)
    assert neg_out["status"] == "PROVEN_F64_GLOBAL"

    cert_file = tmp_path / "exp2_d2.cert"
    rc = cli_main(
        [
            "synth", "--fn", "exp2", "--domain", "0,0.99609375", "--fmt", "bf16",
            "--degree", "2", "--certify", "--cert-out", str(cert_file), "--ptx", "sm_120", "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "PROVEN_GLOBAL_OPTIMAL"
    assert payload["hex_coeffs"] == ["0x3f2a", "0x3ea9"]
    assert payload["certificate"]["ok"] is True
    assert ".visible .entry" in payload["ptx"]
    assert cert_file.exists()

    assert cli_main(["verify-cert", str(cert_file)]) == 0
    v_out = json.loads(capsys.readouterr().out)
    assert v_out["ok"] and v_out["certificates"][0]["ok"]


def test_dynamic_ptx_hardware_parity_on_blackwell():
    """Compile dynamically emitted PTX (all shapes, tanh overflow, lop3 offset) and verify 0 GPU mismatches."""
    if sys.platform != "win32" or not hasattr(ct, "WinDLL"):
        pytest.skip("Windows CUDA driver test skipped on non-Windows host")
    try:
        cu = ct.WinDLL("nvcuda.dll")
    except OSError:
        pytest.skip("nvcuda.dll not available")

    if cu.cuInit(0) != 0:
        pytest.skip("CUDA driver initialization unavailable")
    count = ct.c_int(0)
    if cu.cuDeviceGetCount(ct.byref(count)) != 0 or count.value < 1:
        pytest.skip("no CUDA GPU present")
    dev = ct.c_int()
    if cu.cuDeviceGet(ct.byref(dev), 0) != 0:
        pytest.skip("unable to select CUDA device 0")
    major, minor = ct.c_int(), ct.c_int()
    assert cu.cuDeviceGetAttribute(ct.byref(major), 75, dev) == 0
    assert cu.cuDeviceGetAttribute(ct.byref(minor), 76, dev) == 0
    sm = major.value * 10 + minor.value
    if sm < 80:
        pytest.skip(f"GPU sm_{sm} predates sm_80 bf16x2 FMA")
    target = "sm_120" if sm >= 120 else ("sm_90" if sm >= 90 else "sm_80")

    ctx_ptr = ct.c_void_p()
    assert cu.cuCtxCreate_v2(ct.byref(ctx_ptr), 0, dev) == 0
    try:
        def run_ptx_check(kname: str, ptx: str, xs: list[int], expected: list[int]) -> None:
            mod = ct.c_void_p()
            rc = cu.cuModuleLoadDataEx(ct.byref(mod), ptx.encode("ascii") + b"\x00", 0, None, None)
            assert rc == 0, f"PTX JIT failed (rc={rc}) for {kname}:\n{ptx}"
            try:
                func = ct.c_void_p()
                assert cu.cuModuleGetFunction(ct.byref(func), mod, kname.encode("ascii")) == 0
                n_words = len(xs) // 2
                packed_in = (ct.c_uint32 * n_words)(
                    *[xs[2 * i] | (xs[2 * i + 1] << 16) for i in range(n_words)]
                )
                packed_out = (ct.c_uint32 * n_words)()
                d_in, d_out = ct.c_uint64(), ct.c_uint64()
                nbytes = n_words * 4
                assert cu.cuMemAlloc_v2(ct.byref(d_in), ct.c_size_t(nbytes)) == 0
                assert cu.cuMemAlloc_v2(ct.byref(d_out), ct.c_size_t(nbytes)) == 0
                try:
                    assert cu.cuMemcpyHtoD_v2(d_in, packed_in, ct.c_size_t(nbytes)) == 0
                    c_n = ct.c_uint32(n_words)
                    params = (ct.c_void_p * 3)(
                        ct.cast(ct.byref(d_in), ct.c_void_p),
                        ct.cast(ct.byref(d_out), ct.c_void_p),
                        ct.cast(ct.byref(c_n), ct.c_void_p),
                    )
                    blocks = (n_words + 255) // 256
                    assert cu.cuLaunchKernel(func, blocks, 1, 1, 256, 1, 1, 0, None, params, None) == 0
                    assert cu.cuCtxSynchronize() == 0
                    assert cu.cuMemcpyDtoH_v2(packed_out, d_out, ct.c_size_t(nbytes)) == 0
                    gpu_bits = []
                    for w in packed_out:
                        gpu_bits.append(w & 0xFFFF)
                        gpu_bits.append((w >> 16) & 0xFFFF)
                    mismatches = [
                        (hex(xs[i]), hex(expected[i]), hex(gpu_bits[i]))
                        for i in range(len(xs))
                        if expected[i] != gpu_bits[i]
                    ]
                    assert not mismatches, f"{len(mismatches)} GPU mismatches for {kname}: {mismatches[:3]}"
                finally:
                    cu.cuMemFree_v2(d_in)
                    cu.cuMemFree_v2(d_out)
            finally:
                cu.cuModuleUnload(mod)

        cases = [
            ("exp2", (0.0, 0.99609375), "bf16", 2, "exp2_unit", "horner"),
            ("exp2", (0.0, 0.9990234375), "fp16", 3, "exp2_unit", "horner"),
            (math.cos, (-1.5, 1.5), "bf16", 2, "even", "horner"),
            (math.sin, (-1.5, 1.5), "bf16", 3, "odd_factorized", "estrin"),
            (math.tanh, (-2.0, 2.0), "bf16", 3, "tanh_capped", "horner"),
            (lambda x: 1.0 / (1.0 + math.exp(-x)), (-4.0, 4.0), "bf16", 3, "centered_odd", "horner"),
            (
                lambda x: 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0))),
                (-3.0, 3.0),
                "bf16",
                3,
                "x_times_centered_odd",
                "horner",
            ),
            (lambda x: math.log1p(math.exp(x)), (-1.5, 2.0), "bf16", 2, "general_horner", "horner"),
        ]
        for idx, (fn_t, dom, fmt, deg, shape, tree) in enumerate(cases):
            res = synthesize(fn_t, dom, fmt=fmt, degree=deg, shape=shape, tree=tree, radius=4, timeout=4.0)
            xs = list(res._input_encodings)
            if shape in ("x_times_centered_odd", "centered_odd", "even", "tanh_capped"):
                xs.extend([0x4100, 0xC100, 0x8000, 0x0000])  # out-of-domain clamp + signed zero
            if len(xs) % 2 == 1:
                xs.append(xs[-1])
            run_ptx_check(f"dyn_k_{idx}", res.to_ptx(target, name=f"dyn_k_{idx}"), xs, res.eval_bits(xs))

        # P0-14: FP16 tanh overflow (65504 * 2 -> +Inf 0x7c00, NOT clamped to 1.0 0x3c00!)
        ptx_ovf = _core.emit_ptx(
            "tanh_ovf", "fp16", "tanh_capped", "horner", [0x7BFF, 0x0000], target=target, clamp=0x4000
        )
        xs_ovf = [0x4000, 0xC000, 0x3C00, 0xBC00]
        exp_ovf = _core.eval_schedule("fp16", "tanh_capped", "horner", 0x4000, [0x7BFF, 0x0000], xs_ovf)
        assert exp_ovf[0] == 0x7C00 and exp_ovf[1] == 0xFC00
        run_ptx_check("tanh_ovf", ptx_ovf, xs_ovf, exp_ovf)

        # P0-15: free_offset lop3 split with clamp parity (including out-of-domain inputs > clamp!)
        left_c = [0x3E91, 0xBD62, 0x3B63]
        right_c = [0x3E7C, 0x3DBB, 0xBC06]
        ptx_lop3 = _core.emit_ptx(
            "sig_lop3_clamped",
            "bf16",
            "free_offset",
            "horner",
            left_c,
            target=target,
            right_coeffs=right_c,
            split=0x4010,
            clamp=0x40C0,
        )
        xs_lop3 = [0x0000, 0x8000, 0x3F80, 0xBF80, 0x400F, 0x4010, 0x40C0, 0xC0C0, 0x4120, 0xC120]
        exp_lop3 = _core.eval_schedule(
            "bf16", "free_offset", "horner", 0x40C0, left_c, xs_lop3, split=0x4010, right_coeffs=right_c
        )
        run_ptx_check("sig_lop3_clamped", ptx_lop3, xs_lop3, exp_lop3)
    finally:
        cu.cuCtxDestroy_v2(ctx_ptr)
