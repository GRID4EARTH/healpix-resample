"""The optional compiled kernels (``healpix_resample._rust``) and the choice of
backend shared by the resamplers that have Rust kernels."""

from __future__ import annotations

import os
import warnings

import torch

try:  # compiled kernels (Rust), optional
    from healpix_resample import _rust
except ImportError:  # pragma: no cover - depends on the build
    _rust = None
if os.environ.get("HEALPIX_RESAMPLE_NO_RUST"):  # run as if not installed (tests)
    _rust = None

_WARNED: set = set()


def resolve_backend(backend: str, device: torch.device, owner: str, warn: bool = True) -> str:
    """``"rust"`` or ``"torch"`` for ``backend`` in ``("auto", "rust",
    "torch")`` on ``device``.

    ``"auto"`` is Rust on CPU when the extension is installed, torch
    otherwise (with ``warn``, a warning once per ``owner`` when it is missing on CPU)
    and always torch on a GPU. ``"rust"`` without the extension raises
    ``ImportError``, on a GPU ``ValueError``.
    """
    if backend not in ("auto", "rust", "torch"):
        raise ValueError("backend must be 'auto', 'rust' or 'torch'")
    if backend == "rust":
        if _rust is None:
            raise ImportError("backend='rust' needs the compiled extension healpix_resample._rust")
        if device.type != "cpu":
            raise ValueError("backend='rust' runs on CPU; use backend='torch' with a GPU device")
        return "rust"
    if backend == "auto" and device.type == "cpu":
        if _rust is not None:
            return "rust"
        if warn and owner not in _WARNED:
            warnings.warn(
                f"healpix_resample._rust is not installed: {owner} uses the slower torch "
                "code on CPU (install a wheel, or build from source with a Rust toolchain)",
                RuntimeWarning,
                stacklevel=4,
            )
            _WARNED.add(owner)
    return "torch"


def threads() -> int:
    """Threads for the Rust kernels: torch's intra-op count, so that
    ``torch.set_num_threads`` sets both."""
    return torch.get_num_threads()
