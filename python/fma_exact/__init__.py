"""FMA-Exact: globally certified discrete synthesis of native low-precision FMA polynomials."""

from __future__ import annotations

__version__ = "0.2.0"

try:
    from . import _core as _core_mod
except ModuleNotFoundError as _exc:
    if _exc.name not in ("fma_exact._core", "_core"):
        raise
    _IMPORT_ERR = _exc
    _core_mod = None

if _core_mod is not None:
    from ._core import decode_u16, encode_f64, eval_schedule, fma_rn
    from .api import FORMATS, SHAPES, TREES, SynthesisResult, list_formats, synthesize
else:
    def _missing(*_args, **_kwargs):
        raise ImportError(
            "Native extension `fma_exact._core` is not installed. "
            "Install via `pip install fma-exact` or build locally with `maturin develop --release`."
        ) from _IMPORT_ERR

    FORMATS = ("bf16", "fp16", "e4m3", "e5m2")
    SHAPES = (
        "general_horner",
        "exp2_unit",
        "even",
        "odd_factorized",
        "tanh_capped",
        "centered_odd",
        "free_offset",
        "x_times_centered_odd",
    )
    TREES = ("horner", "estrin")
    SynthesisResult = None  # type: ignore[assignment,misc]
    decode_u16 = encode_f64 = eval_schedule = fma_rn = synthesize = _missing  # type: ignore[assignment]

    def list_formats() -> list[str]:
        return list(FORMATS)


from .builtins import list_functions
from .verify import verify_cert

__all__ = [
    "FORMATS",
    "SHAPES",
    "TREES",
    "SynthesisResult",
    "__version__",
    "decode_u16",
    "encode_f64",
    "eval_schedule",
    "fma_rn",
    "list_formats",
    "list_functions",
    "synthesize",
    "verify_cert",
]
