"""Compare #94 under the current PSF default and explicit historical stopping.

Run with ``python -m healpix_resample.diagnostics.psf_sparse_stability``.
The optional dense reference is for this small diagnostic only, not a proposed
production solver. Observation residuals measure fit, not reconstruction truth.
"""
import argparse
import importlib.metadata
import inspect
import json
import math
from pathlib import Path
import platform
import warnings

import numpy as np
import torch

from healpix_resample import PSFResampler
from healpix_resample.psf import PSFConvergenceWarning, UnderdeterminedPSFWarning, _rmatmul


def issue_94_samples():
    """The exact nonconstant, 3-arcsecond WGS84 example from issue #94."""
    radius = 6371000.0
    latc, lon0, step = 70.7107, 6.855, 1200
    k = np.arange(int((latc - .006) * step), int((latc + .006) * step) + 1)
    j = np.arange(int((lon0 - .02) * step), int((lon0 + .02) * step) + 1)
    lat, lon = np.meshgrid(k / step, j / step, indexing="ij")
    x = (lon - lon0) * np.pi / 180 * radius * np.cos(np.radians(latc))
    y = (lat - latc) * np.pi / 180 * radius
    values = .8 * y + .4 * x + 60 * np.sin(x / 150) * np.cos(y / 170)
    return lon.ravel(), lat.ravel(), values.ravel()


def dense_reference(op, values, lam=0.0, conservative=False):
    """Independent float64 weighted least squares, minimum correction at lam=0.

    With raw weights A = M Dx and Dy = diag(A 1), solve
    min ||sqrt(Dy) (MT.T delta - residual)||^2 + lam ||sqrt(Dx) delta||^2
    by SVD of the whitened rectangular operator, not its normal equations.
    Input geometry must be fully supported with finite, unbatched observations.
    This reference intentionally uses float64 arithmetic on the stored operators.
    """
    from scipy.linalg import svd

    m = op.M.to_dense().cpu().double().numpy()
    mt = op.MT.to_dense().cpu().double().numpy()
    dx = op.cell_weight.cpu().double().numpy()
    dy = (m * dx).sum(axis=1)
    if not (np.all(dx > 0) and np.all(dy > 0)):
        raise ValueError("The dense reference requires positive sample and cell weights")
    y = np.asarray(values, dtype=np.float64)
    x_ref = y @ m
    rectangular = np.sqrt(dy)[:, None] * mt.T / np.sqrt(dx)[None, :]
    u, s, vt = svd(rectangular, full_matrices=False)
    cutoff = np.finfo(np.float64).eps * max(rectangular.shape) * s[0]
    live = s > cutoff
    factors = np.zeros_like(s)
    if lam == 0:
        factors[live] = 1 / s[live]
    else:
        factors = s / (s * s + lam)
    target = np.sqrt(dy) * (y - x_ref @ mt)
    whitened = vt.T @ (factors * (u.T @ target))
    if conservative:
        areas = op.area.cpu().double().numpy()
        target_sum = np.sum(y * areas) / np.sum(areas) * op.K
        c = 1 / np.sqrt(dx)
        null_c = c - vt[live].T @ (vt[live] @ c)
        if lam == 0:
            direction = null_c
        else:
            direction = vt[live].T @ ((vt[live] @ c) / (s[live] ** 2 + lam)) + null_c / lam
        denominator = c @ direction
        if denominator <= np.finfo(np.float64).eps * (c @ c):
            raise ValueError("Conservation reference requires a resolvable correction direction")
        whitened += direction * ((target_sum - x_ref.sum() - c @ whitened) / denominator)
    correction = whitened / np.sqrt(dx)
    return x_ref + correction, {
        "rank": int(live.sum()),
        "nullity": int(op.K - live.sum()),
        "largest_singular_value": float(s[0]),
        "smallest_retained_singular_value": float(s[live][-1]),
    }


def _number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def precision_stop_tolerance(op, requested_tol):
    """Effective tolerance for the explicit PSF precision_aware option."""
    if not isinstance(op, PSFResampler):
        raise TypeError("The precision-stop experiment is restricted to PSFResampler")
    if not math.isfinite(float(requested_tol)) or requested_tol < 0:
        raise ValueError("The experimental tolerance must be finite and nonnegative")
    return max(float(requested_tol), 10 * torch.finfo(op.dtype).eps)


def experimental_precision_resample(op, values, **options):
    """Historical diagnostic entry point, now using the public PSF opt-in."""
    if not isinstance(op, PSFResampler):
        raise TypeError("The precision-stop experiment is restricted to PSFResampler")
    return op.resample(values, **{**options, "precision_aware": True})


def measure_case(op, values, name, *, precision_stop=False, **options):
    """Measure a public solve or the explicit diagnostic experiment."""
    default_tol = inspect.signature(PSFResampler.resample).parameters["tol"].default
    requested_tol = options.get("tol", default_tol)
    default_policy = inspect.signature(PSFResampler.resample).parameters["precision_aware"].default
    precision_aware = precision_stop or options.get("precision_aware", default_policy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UnderdeterminedPSFWarning)
        result = (experimental_precision_resample(op, values, **options) if precision_stop
                  else op.resample(values, **options))
    h = torch.as_tensor(result.cell_data, device=op.device, dtype=op.dtype)[None]
    y = torch.as_tensor(values, device=op.device, dtype=op.dtype)[None]
    m_t, mt_t = op._cg_transposes()
    m = op.M if m_t is None else None
    mt = op.MT if mt_t is None else None
    reference = _rmatmul(y, m, m_t)
    # Evaluate the observation residual in float64 using the stored operator;
    # avoids hiding cancellation in a float32 projection of a huge solution.
    projection = _rmatmul(h.double(), op.MT.double())
    rmse = ((projection - y.double()).square().mean()).sqrt()
    b = _rmatmul(y.double() - _rmatmul(reference.double(), op.MT.double()), op.M.double())
    true_r = (_rmatmul(y.double() - projection, op.M.double())
              - options.get("lam", 0.0) * (h.double() - reference.double()))

    def norm(v):
        return torch.sqrt((v * v * op.cell_weight.double()).sum())

    history = np.asarray(result.cg_residual_norms)
    target_mean = (y.double() * op.area.double()).sum() / op.area.double().sum()
    return {
        "name": name,
        "options": options,
        "precision_stop_experiment": precision_stop,
        "precision_aware": precision_aware,
        "requested_tol": requested_tol,
        "effective_tol": precision_stop_tolerance(op, requested_tol) if precision_aware else requested_tol,
        "finite_outputs": int(torch.isfinite(h).sum()),
        "max_abs_output": _number(h.abs().max()),
        "observation_rmse": _number(rmse),
        "output_mean": _number(h.double().mean()),
        "area_weighted_input_mean": _number(target_mean),
        "conservation_mean_error": _number(h.double().mean() - target_mean),
        "cg_iterations": int(result.cg_niters),
        "last_subsolve_relative_recursive_residual": _number(
            history[-1].item() / history[0].item()) if history[0].item() else 0.0,
        # A constrained optimum need not have zero unconstrained gradient.
        "relative_true_normal_residual": (
            _number(norm(true_r) / norm(b))
            if options.get("clip") is None and not options.get("conservative") else None),
        "underdetermined_warning": any(
            isinstance(w.message, UnderdeterminedPSFWarning) for w in caught),
        "convergence_warnings": [str(w.message) for w in caught
                                 if isinstance(w.message, PSFConvergenceWarning)],
    }


def run_diagnostic(include_dense=False, precision_stop_experiment=False):
    lon, lat, values = issue_94_samples()
    measurements = []
    for dtype in (torch.float32, torch.float64):
        op = PSFResampler(lon, lat, level=18, nest=True, ellipsoid="WGS84",
                          device="cpu", dtype=dtype, verbose=False)
        cases = [measure_case(op, values, "defaults"),
                 measure_case(op, values, "legacy stopping", precision_aware=False),
                 measure_case(op, values, "explicit damping", lam=1e-3),
                 measure_case(op, values, "explicit input bounds", clip=("input", "input")),
                 measure_case(op, values, "explicit tolerance", tol=1e-6)]
        sweep = [measure_case(op, values, f"iteration cap {n}", max_iter=n)
                 for n in (10, 20, 30, 40, 50, 100)]
        if precision_stop_experiment:
            for name, options in (
                ("precision stop", {}),
                ("precision stop with Jacobi", {"jacobi": True}),
                ("precision stop with conservation", {"conservative": True}),
                ("precision stop with Jacobi and conservation", {"jacobi": True, "conservative": True}),
            ):
                if options:
                    cases.append(measure_case(op, values, name.replace("precision stop", "baseline"),
                                              precision_aware=False, **options))
                cases.append(measure_case(op, values, name, precision_stop=True, **options))
            sweep += [measure_case(op, values, f"precision stop iteration cap {n}",
                                  precision_stop=True, max_iter=n)
                      for n in (10, 20, 30, 40, 50, 100)]
        row = {"dtype": str(dtype), "samples": op.N, "cells": op.K,
               "input_min": float(values.min()), "input_max": float(values.max()),
               "cases": cases, "iteration_sweep": sweep}
        if include_dense:
            # Match the input precision used by the public solve.
            rounded = torch.as_tensor(values, dtype=dtype).double().numpy()
            solution, spectrum = dense_reference(op, rounded)
            prediction = solution @ op.MT.to_dense().double().numpy()
            row["dense_reference"] = {
                **spectrum, "max_abs_output": float(np.abs(solution).max()),
                "observation_rmse": float(np.sqrt(np.mean((prediction - rounded) ** 2))),
            }
            if precision_stop_experiment:
                conserved, _ = dense_reference(op, rounded, conservative=True)
                row["conservative_dense_reference"] = {
                    "max_abs_output": float(np.abs(conserved).max()),
                    "observation_rmse": float(np.sqrt(np.mean((
                        conserved @ op.MT.to_dense().double().numpy() - rounded) ** 2))),
                    "output_mean": float(conserved.mean()),
                }
        measurements.append(row)
    return {
        "issue": "https://github.com/GRID4EARTH/healpix-resample/issues/94",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "numpy", "scipy", "healpix-geo")},
        "torch_threads": torch.get_num_threads(),
        "measurements": measurements,
        "limitations": [
            "One synthetic CPU geometry; no real-swath or GPU accuracy claim.",
            "precision_aware=True is the default; explicit False retains historical stopping.",
            "The stopping floor and convergence warnings do not certify scientific validity.",
            "Small observation residual does not prove a unique or accurate field.",
            "Bounds constrain the fit; the reported last CG subsolve is not a KKT certificate.",
            "Dense SVD references the stored operators in float64, not an exact-arithmetic model.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-reference", action="store_true")
    parser.add_argument("--precision-aware", "--precision-stop-experiment",
                        dest="precision_stop_experiment", action="store_true",
                        help="compare the explicit PSF precision_aware option with historical stopping")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run_diagnostic(include_dense=args.dense_reference,
                            precision_stop_experiment=args.precision_stop_experiment)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
