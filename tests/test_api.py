"""Comprehensive test suite for fma-exact v0.2.0 Python API, CLI, verifier, and dynamic PTX."""

from __future__ import annotations

import ast
import ctypes as ct
import json
import math
import struct
import zlib
from fractions import Fraction
from pathlib import Path

import pytest
from fma_exact import synthesize, verify_cert
from fma_exact.builtins import (
    HAS_FLINT,
    compile_math_expr,
    eval_builtin_interval,
)
from fma_exact.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[1]


def test_builtin_exp2_matches_paper_certified_optimum():
    res = synthesize("exp2", (0.0, 0.99609375), fmt="bf16", degree=2, certify=True, timeout=15.0)
    assert res.status == "PROVEN_GLOBAL_OPTIMAL"
    assert res.hex_coeffs == ["0x3f2a", "0x3ea9"]
    assert res.max_error == pytest.approx(0.0066871643, rel=1e-4)
    rep = res.verify("exp2")
    assert rep["ok"] and rep["bit_exact_oracle_match"]
    # Verify cert with pure-Python Decimal fallback (zero flint dependency!)
    cert_py = res.verify_cert(use_flint=False)
    assert cert_py["ok"] and cert_py["leaves"] > 0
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
    # Arbitrary user lambda on asymmetric [-1, 2]
    fn = lambda x: math.log1p(math.exp(x))
    res = synthesize(fn, (-1.0, 2.0), fmt="e4m3", degree=2, shape="general_horner", timeout=10.0)
    assert res.status == "PROVEN_GLOBAL_OPTIMAL"
    assert res.verify(fn)["ok"]
    assert res.eval(0.0) == pytest.approx(math.log(2.0), abs=res.max_error + 1e-6)

    # Negative-only domain [-2, -0.5]
    res_neg = synthesize(fn, (-2.0, -0.5), fmt="e4m3", degree=2, shape="general_horner", timeout=10.0)
    assert res_neg.status == "PROVEN_GLOBAL_OPTIMAL"
    assert res_neg.verify(fn)["ok"]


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
        ("cos", (-1.5, 1.5), "bf16", 2, "even", "horner"),
        ("sin", (-1.5, 1.5), "bf16", 3, "odd_factorized", "estrin"),
        ("tanh", (-2.0, 2.0), "bf16", 3, "tanh_capped", "horner"),
        ("sigmoid", (-4.0, 4.0), "bf16", 3, "centered_odd", "horner"),
        ("gelu", (-3.0, 3.0), "bf16", 3, "x_times_centered_odd", "horner"),
    ]
    for fn_name, dom, fmt, deg, shape, tree in cases:
        res = synthesize(
            fn_name, dom, fmt=fmt, degree=deg, shape=shape, tree=tree, radius=16, timeout=8.0
        )
        assert res.coeffs, f"empty coeffs for {fn_name}/{shape}/{tree}"
        assert res.verify(fn_name)["ok"]
        ptx = res.to_ptx("sm_120")
        assert ".visible .entry" in ptx and "fma.rn.bf16x2" in ptx
        triton_src = res.to_triton()
        ast.parse(triton_src)  # valid Python syntax
        c_src = res.to_c()
        assert "_coeffs[" in c_src


def test_pure_python_decimal_intervals_sound_against_arb():
    if not HAS_FLINT:
        pytest.skip("python-flint not installed")
    # Cross-check pure-Python Decimal intervals against flint.arb across all built-in functions.
    for name in (
        "exp2",
        "exp",
        "log2",
        "log",
        "sigmoid",
        "sigmoid_bwd",
        "tanh",
        "tanh_bwd",
        "silu",
        "silu_bwd",
        "gelu",
        "gelu_bwd",
        "rsqrt",
        "sqrt",
        "sin",
        "cos",
        "erf",
        "softplus",
        "mish",
        "elu",
    ):
        pts = (
            [Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(7, 2)]
            if name in ("log2", "log", "rsqrt", "sqrt")
            else [Fraction(-5, 2), Fraction(-1, 2), Fraction(0), Fraction(1, 3), Fraction(5, 2)]
        )
        for xf in pts:
            d_lo, d_hi = eval_builtin_interval(name, xf, use_flint=False)
            a_lo, a_hi = eval_builtin_interval(name, xf, use_flint=True)
            assert d_lo <= d_hi
            # Intervals must overlap and stay tightly accurate (< 1e-30).
            assert max(d_lo, a_lo) <= min(d_hi, a_hi), f"disjoint intervals for {name}({xf})"
            assert float(d_hi - d_lo) < 1e-30


def test_verify_existing_paper_certs_with_pure_python():
    cert_dir = ROOT / "results" / "certs"
    if not cert_dir.exists():
        pytest.skip("paper certs directory not present")
    sample = cert_dir / "exp2_bf16_d2_horner.cert"
    if not sample.exists():
        pytest.skip("sample cert missing")
    out = verify_cert(sample, use_flint=False)
    assert out["ok"] and out["leaves"] > 0

    # Negative corruption test: truncated cert must raise.
    raw = zlib.decompress(sample.read_bytes())
    with pytest.raises((ValueError, zlib.error, struct.error)):
        verify_cert(zlib.compress(raw[:-8]), use_flint=False)


def test_safe_expr_compiler_and_cli(capsys, tmp_path):
    fn = compile_math_expr("1 / (1 + exp(-x))")
    assert fn(0.0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        compile_math_expr("__import__('os').system('echo bad')")

    assert cli_main(["list"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert "bf16" in listed["formats"] and "exp2" in listed["functions"]

    cert_file = tmp_path / "exp2_d2.cert"
    rc = cli_main(
        [
            "synth",
            "--fn",
            "exp2",
            "--domain",
            "0,0.99609375",
            "--fmt",
            "bf16",
            "--degree",
            "2",
            "--certify",
            "--cert-out",
            str(cert_file),
            "--ptx",
            "sm_120",
            "--json",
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
    """Compile dynamically emitted PTX for every shape and verify 100% bit-exact GPU parity."""
    try:
        cu = ct.WinDLL("nvcuda.dll")
    except OSError:
        pytest.skip("nvcuda.dll not available on this host")

    assert cu.cuInit(0) == 0
    dev = ct.c_int()
    assert cu.cuDeviceGet(ct.byref(dev), 0) == 0
    major, minor = ct.c_int(), ct.c_int()
    assert cu.cuDeviceGetAttribute(ct.byref(major), 75, dev) == 0
    assert cu.cuDeviceGetAttribute(ct.byref(minor), 76, dev) == 0
    sm = major.value * 10 + minor.value
    target = "sm_120" if sm >= 120 else ("sm_90" if sm >= 90 else "sm_80")

    ctx_ptr = ct.c_void_p()
    assert cu.cuCtxCreate_v2(ct.byref(ctx_ptr), 0, dev) == 0
    try:
        cases = [
            ("exp2", (0.0, 0.99609375), "bf16", 2, "exp2_unit", "horner", False),
            ("exp2", (0.0, 0.9990234375), "fp16", 3, "exp2_unit", "horner", False),
            ("cos", (-1.5, 1.5), "bf16", 2, "even", "horner", True),
            ("sin", (-1.5, 1.5), "bf16", 3, "odd_factorized", "estrin", True),
            ("tanh", (-2.0, 2.0), "bf16", 3, "tanh_capped", "horner", True),
            ("sigmoid", (-4.0, 4.0), "bf16", 3, "centered_odd", "horner", True),
            ("gelu", (-3.0, 3.0), "bf16", 3, "x_times_centered_odd", "horner", True),
            (lambda x: math.log1p(math.exp(x)), (-1.5, 2.0), "bf16", 2, "general_horner", "horner", False),
        ]
        for idx, (fn_t, dom, fmt, deg, shape, tree, clamp_flag) in enumerate(cases):
            res = synthesize(
                fn_t, dom, fmt=fmt, degree=deg, shape=shape, tree=tree, radius=16, timeout=8.0
            )
            kname = f"dyn_k_{idx}"
            ptx = res.to_ptx(target, name=kname, include_clamp=clamp_flag)

            mod = ct.c_void_p()
            rc = cu.cuModuleLoadDataEx(ct.byref(mod), ptx.encode("ascii") + b"\x00", 0, None, None)
            assert rc == 0, f"PTX JIT failed (rc={rc}) for {shape}/{tree}/{fmt}:\n{ptx}"
            try:
                func = ct.c_void_p()
                assert cu.cuModuleGetFunction(ct.byref(func), mod, kname.encode("ascii")) == 0
                xs = list(res._input_encodings or [])
                if shape == "x_times_centered_odd":
                    # Include out-of-domain tail inputs to verify clamp tail bit-for-bit!
                    xs.extend([0x4100, 0xc100, 0x8000, 0x0000])
                if len(xs) % 2 == 1:
                    xs.append(xs[-1])
                expected = res.eval_bits(xs)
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
                    assert (
                        cu.cuLaunchKernel(func, blocks, 1, 1, 256, 1, 1, 0, None, params, None)
                        == 0
                    )
                    assert cu.cuCtxSynchronize() == 0
                    assert cu.cuMemcpyDtoH_v2(packed_out, d_out, ct.c_size_t(nbytes)) == 0
                    gpu_bits = []
                    for w in packed_out:
                        gpu_bits.append(w & 0xFFFF)
                        gpu_bits.append((w >> 16) & 0xFFFF)
                    mismatches = [
                        (xs[i], expected[i], gpu_bits[i])
                        for i in range(len(xs))
                        if expected[i] != gpu_bits[i]
                    ]
                    assert not mismatches, (
                        f"{len(mismatches)} GPU mismatches for {shape}/{tree}/{fmt}: "
                        f"first={mismatches[:3]}"
                    )
                finally:
                    cu.cuMemFree_v2(d_in)
                    cu.cuMemFree_v2(d_out)
            finally:
                cu.cuModuleUnload(mod)
    finally:
        cu.cuCtxDestroy_v2(ctx_ptr)
