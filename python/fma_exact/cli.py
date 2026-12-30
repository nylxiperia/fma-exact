"""Command-line interface for `fma-exact`."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .api import FORMATS, SHAPES, TREES, synthesize
from .builtins import compile_math_expr, list_functions
from .verify import verify_cert


def _parse_domain(spec: str) -> tuple[float, float]:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"domain must be 'lo,hi' (got {spec!r})")
    return (float(parts[0]), float(parts[1]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fma-exact",
        description="Globally certified discrete synthesis of native low-precision FMA polynomial programs.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_synth = sub.add_parser("synth", help="Synthesize an optimal low-precision FMA polynomial")
    g_fn = p_synth.add_mutually_exclusive_group(required=True)
    g_fn.add_argument("--fn", help="Built-in function name (see `fma-exact list`)")
    g_fn.add_argument("--expr", help="Safe math expression in x, e.g. '1/(1+exp(-x))'")
    p_synth.add_argument(
        "--domain",
        type=_parse_domain,
        required=True,
        help="Closed interval 'lo,hi' (use --domain=-2,2 for negative lower bounds)",
    )
    p_synth.add_argument("--fmt", default="bf16", choices=FORMATS, help="Target float format")
    p_synth.add_argument("--degree", type=int, default=3, help="Polynomial degree / inner coeff count")
    p_synth.add_argument("--shape", default="auto", choices=("auto", *SHAPES), help="Schedule shape")
    p_synth.add_argument("--tree", default="horner", choices=TREES, help="Evaluation tree")
    p_synth.add_argument("--mono", action="store_true", help="Enforce global nondecreasing monotonicity")
    p_synth.add_argument("--certify", action="store_true", help="Export and verify a Level-3 FMA1 certificate")
    p_synth.add_argument("--cert-out", type=Path, help="Write Level-3 .cert file to this path")
    p_synth.add_argument("--ptx", choices=("sm_80", "sm_90", "sm_120"), help="Emit packed PTX kernel")
    p_synth.add_argument("--triton", action="store_true", help="Emit Triton inline-PTX kernel")
    p_synth.add_argument("--c", action="store_true", help="Emit C/CUDA hex constant snippet")
    p_synth.add_argument("--timeout", type=float, default=30.0, help="Search timeout in seconds")
    p_synth.add_argument("--threads", type=int, default=None, help="Worker thread count")
    p_synth.add_argument("--radius", type=int, default=None, help="Ordinal box radius (default: global)")
    p_synth.add_argument("--json", action="store_true", help="Print JSON output")

    p_ver = sub.add_parser("verify-cert", help="Independently verify one or more Level-3 .cert files")
    p_ver.add_argument("files", nargs="+", type=Path, help="Path(s) to .cert files")

    sub.add_parser("list", help="List supported formats, shapes, trees, and built-in functions")

    args = parser.parse_args(argv)

    if args.cmd == "list":
        print(
            json.dumps(
                {
                    "formats": list(FORMATS),
                    "shapes": list(SHAPES),
                    "trees": list(TREES),
                    "functions": list_functions(),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "verify-cert":
        rows = []
        for p in args.files:
            row = dict(verify_cert(p))
            row.pop("error_bounds_exact", None)
            rows.append(row)
        print(json.dumps({"ok": True, "certificates": rows}, indent=2, allow_nan=False))
        return 0

    fn_target = args.fn if args.fn is not None else compile_math_expr(args.expr)
    want_cert = bool(args.certify or args.cert_out is not None)
    res = synthesize(
        fn_target,
        args.domain,
        fmt=args.fmt,
        degree=args.degree,
        shape=args.shape,
        tree=args.tree,
        monotone=args.mono,
        certify=want_cert,
        radius=args.radius,
        timeout=args.timeout,
        threads=args.threads,
    )

    cert_info = None
    if want_cert and res.cert_bytes is not None:
        cert_info = dict(res.verify_cert())
        cert_info.pop("error_bounds_exact", None)
        if args.cert_out is not None:
            res.save_cert(args.cert_out)

    exit_code = 1 if res.status == "INFEASIBLE" else 0
    if args.json:
        payload: dict[str, object] = {
            "status": res.status,
            "format": res.format,
            "shape": res.shape,
            "tree": res.tree,
            "domain": list(res.domain),
            "coeffs": list(res.coeffs),
            "hex_coeffs": res.hex_coeffs,
            "float_coeffs": res.float_coeffs,
            "max_error": res.max_error if math.isfinite(res.max_error) else None,
            "error_bounds": list(res.error_bounds) if res.error_bounds is not None else None,
            "monotone": res.monotone,
            "nodes": res.nodes,
            "elapsed_s": res.elapsed_s,
        }
        if cert_info is not None:
            payload["certificate"] = cert_info
        if args.ptx and res.coeffs:
            payload["ptx"] = res.to_ptx(args.ptx)
        if args.triton and res.coeffs:
            payload["triton"] = res.to_triton()
        if args.c and res.coeffs:
            payload["c"] = res.to_c()
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(res.summary())
        if cert_info is not None:
            print(
                f"cert verified: {cert_info['leaves']} leaves "
                f"({cert_info['forward']} forward, {cert_info['conflicts']} conflicts) "
                f"in {cert_info['seconds']}s"
            )
        if args.ptx and res.coeffs:
            print("\n" + res.to_ptx(args.ptx))
        if args.triton and res.coeffs:
            print("\n" + res.to_triton())
        if args.c and res.coeffs:
            print("\n" + res.to_c())
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
