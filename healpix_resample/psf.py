"""
psf.py

GPU-friendly sparse HEALPix regridding from unstructured lon/lat samples
to a subset of HEALPix pixels at a target resolution (nside = 2**level).

Core ideas:
- Use HEALPix local neighbourhoods (healpix_geo.kth_neighbourhood) to avoid N×npix distance matrices.
- Build sparse operators M (samples -> grid) and MT (grid -> samples) with Gaussian weights.
- Solve a damped least-squares problem with Conjugate Gradient (CG) on normal equations.

This module is designed for large N and batched values (B,N) on CUDA.
"""

from typing import Any, Callable, Generic, Optional, Tuple, Dict
from dataclasses import replace

import math
import numbers
import warnings
from healpix_resample._api import constructor_aliases, damping_alias

import healpix_geo
import numpy as np
import torch

from healpix_resample._bounds import _clip_bounds
from healpix_resample._convergence import (
    PSFConvergenceWarning as PSFConvergenceWarning,
    PSFConvergenceMonitor, cg_convergence, bounded_convergence,
)
from healpix_resample.base import ResampleResults, VectorResampleResults, T_Array, estimate_pixel_area
from healpix_resample.knn import KNeighborsResampler, _safe_normalize, _sigma_level_m, _lonlat_to_xyz


def _scale_to_target(h, lo, hi, target, lsum):
    """``resample(..., conservative="scale")``: scale each row of the bounded
    fit ``h`` (S, K) towards the bound its sum moved away from, so that
    ``lsum(h') == target`` (S, 1). ``lo``, ``hi`` are the row bounds (S, 1).

    ``h' = a + s (h - a)``, with ``a = lo`` when the sum is above the target
    and ``a = hi`` when it is below, and ``s`` in [0, 1]: ``h'`` stays inside
    ``[lo, hi]`` and keeps the shape of ``h``. Returns ``(h', ok)``; ``ok``
    (S, 1) is False for the rows that scaling cannot correct (bound not
    finite, target out of reach): there ``h'`` is ``h``."""
    n = lsum(torch.ones_like(h))
    cur = lsum(h)
    anchor = torch.where(cur > target, lo, hi)
    a_sum = anchor * n
    denom = cur - a_sum
    nonzero = denom != 0
    s = torch.where(nonzero, (target - a_sum) / torch.where(nonzero, denom, 1.0), 1.0)
    ok = (torch.isfinite(anchor) & torch.isfinite(s) & (s >= 0) & (s <= 1)
          & (nonzero | (cur == target)))
    s = torch.where(ok, s, torch.ones_like(s))
    anchor = torch.where(ok, anchor, torch.zeros_like(anchor))
    return anchor + s * (h - anchor), ok


class UnderdeterminedPSFWarning(UserWarning):
    """The undamped, unbounded PSF system has more cells than samples."""


def _csr_transpose(A: torch.Tensor) -> torch.Tensor:
    """Transpose of the sparse matrix ``A`` (coalesced COO or CSR), stored as CSR.

    The entries of ``A`` are in row-major order, so a stable sort of their
    column indices puts them in the row-major order of the transpose: the same
    CSR as ``A.t().coalesce().to_sparse_csr()``, without sorting both indices.
    """
    n_rows, n_cols = A.shape
    if A.layout == torch.sparse_csr:
        rows = torch.repeat_interleave(
            torch.arange(n_rows, device=A.device), torch.diff(A.crow_indices())
        )
        cols, vals = A.col_indices(), A.values()
    else:
        rows, cols = A.indices()
        vals = A.values()
    order = torch.argsort(cols, stable=True)
    crow = torch.zeros(n_cols + 1, dtype=torch.long, device=A.device)
    crow[1:] = torch.cumsum(torch.bincount(cols, minlength=n_cols), 0)
    return _csr_tensor(crow, rows[order], vals[order], (n_cols, n_rows))


def _csr_tensor(crow: torch.Tensor, col: torch.Tensor, vals: torch.Tensor, size) -> torch.Tensor:
    """``torch.sparse_csr_tensor`` with int32 indices when they fit (as scipy
    keeps them): :class:`_ScipyCSR` then shares them instead of copying both
    index arrays, and the indices take half the memory."""
    if max(int(col.numel()), *size) < 2**31:
        crow, col = crow.to(torch.int32), col.to(torch.int32)
    return torch.sparse_csr_tensor(crow, col, vals, size=size)


def _rmatmul(v: torch.Tensor, A: torch.Tensor, A_t: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``v @ A`` for the row vectors ``v`` (B, n) and the sparse ``A`` (n, m).

    With ``A_t``, the transpose of ``A`` stored as CSR (:func:`_csr_transpose`),
    it is computed as ``(A_t @ v.T).T``: a CSR x dense product. ``v @ A``
    makes torch convert ``A`` on every call: on a chunk of 1.65 M samples and
    4.2 M cells, one Conjugate Gradient step ``(v @ MT) @ M`` takes 2.4 s that
    way and 0.17 s with the transposes (one thread).
    """
    if A_t is None:
        return v @ A
    if isinstance(A_t, _ScipyCSR):
        return A_t.rmatmul(v)
    return (A_t @ v.T).T


class _ScipyCSR:
    """A CPU CSR matrix (a transpose from :func:`_csr_transpose`) whose
    products with dense torch tensors run in scipy, without copies of the
    operands (scipy shares the arrays when the indices are int32, see
    :func:`_csr_tensor`). scipy's CSR x dense kernel is several times faster
    than torch's on CPU (a chunk of a few million samples, one thread: 0.04 s
    instead of 0.17 s for one vector); the sums are the same, in another order."""

    def __init__(self, A: torch.Tensor):
        import scipy.sparse

        self.dtype = A.dtype
        self.matrix = scipy.sparse.csr_matrix(
            (A.values().numpy(), A.col_indices().numpy(), A.crow_indices().numpy()),
            shape=tuple(A.shape),
        )

    def rmatmul(self, v: torch.Tensor) -> torch.Tensor:
        """``(A @ v.T).T`` for the row vectors ``v`` (B, n)."""
        out = self.matrix @ v.detach().numpy().T
        return torch.from_numpy(np.ascontiguousarray(out.T)).to(self.dtype)


def conjugate_gradient(
    A_mv: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    x0: Optional[torch.Tensor] = None,
    max_iter: int = 200,
    tol: float = 1e-6,
    verbose: bool = True,
    weight: Optional[torch.Tensor] = None,
    preconditioner: Optional[torch.Tensor] = None,
    diagnostics: bool = False,
    roundoff_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Solve A x = b with Conjugate Gradient, using only matvec A_mv(v).

    ``preconditioner``, if given, is the inverse of a positive diagonal (K,)
    (e.g. of ``A`` itself: Jacobi). A diagonal is self-adjoint in the weighted
    inner product as well, so the preconditioned iteration keeps the weighted
    Conjugate Gradient's guarantees; it stops on the same weighted residual
    ``tol * |b|``. Without it, the iteration is the plain one, unchanged.
    No autograd (uses torch.no_grad).

    ``diagnostics=True`` adds read-only fresh-residual assessment to ``info``;
    it never changes the iterate or emits a warning here. ``roundoff_scale``
    optionally accounts for cancellation in the caller's RHS formation.

    ``A_mv`` (as built by :func:`least_squares_cg` for :class:`PSFResampler`) is
    self-adjoint and positive-definite with respect to the *weighted* inner
    product ``<u, v>_w = sum(u * v * weight)`` on the HEALPix-cell space
    (weight = per-cell column-weight ``Dx`` used to normalize ``M``), **not**
    with respect to the plain Euclidean inner product. Pass ``weight`` so CG's
    own dot products use the inner product the operator is actually SPD in —
    with ``weight=None`` (Euclidean), CG's classical convergence guarantees do
    not formally apply to this operator, even though it often still behaves
    reasonably in practice.

    Returns:
        x: solution
        info: dict with residual history, iterations and optional convergence assessment
    """
    def _wdot(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # <u, v>_weight = sum_k u_k v_k weight_k, reduced over the last (K) axis, kept per batch row
        # one temporary and a matrix-vector product
        uv = u * v
        return torch.sum(uv, dim=-1) if weight is None else uv @ weight

    if x0 is None:
        x = torch.zeros_like(b)
    else:
        x = x0.clone()
        # A is SPD, so a row whose right-hand side is zero has the solution 0:
        # set it now, whatever the warm start, and that row is then converged
        # with a zero residual.
        zero_rhs = torch.sum(b * b, dim=-1) == 0
        if bool(zero_rhs.any()):
            x[zero_rhs] = 0

    r = b - A_mv(x)          # residual
    z = r if preconditioner is None else r * preconditioner
    p = z.clone()
    rs_old = _wdot(r, r)
    rz_old = rs_old if preconditioner is None else _wdot(r, z)

    # Each batch row stops on its own tolerance, tol * |b_row| (#151): the
    # residual check of `cg_convergence` is per row too. A row that has
    # converged takes zero steps while the others go on. With one row this
    # is the former test, max(|r|) <= tol * |b|, unchanged bit for bit.
    b_row = torch.sqrt(_wdot(b, b))
    b_norm = torch.sqrt(torch.sum(b_row * b_row))
    done = b_row == 0
    bad_curvature = torch.zeros_like(rs_old, dtype=torch.bool)
    if b_norm == 0:
        info = {"residual_norms": b.new_zeros((1, *rs_old.shape)),
                "niters": torch.tensor(0, device=b.device)}
        if diagnostics:
            info["convergence"] = cg_convergence(A_mv, b, x, info["residual_norms"], weight,
                                                 tol, 0, max_iter, "zero_rhs", bad_curvature, roundoff_scale)
        return x, info

    residual_norms = [torch.sqrt(rs_old)]
    stop_reason = "iteration_limit"

    for k in range(max_iter):
        Ap = A_mv(p)
        denom = _wdot(p, Ap)
        if diagnostics:
            bad_curvature |= (denom <= 0) & (rs_old > 0)
        if torch.max(denom.abs()) < 1e-30:
            stop_reason = "breakdown"
            break  # breakdown (shouldn't happen for SPD unless numerical issues)

        # A batch row can have nothing left to solve while the others still
        # iterate (zero right-hand side, or a row of the bounded solve below
        # whose cells are all held at a bound): its denominator is then 0.
        # Give it a zero step instead of the 0/0 = nan that would otherwise
        # reach x.
        alpha = torch.where(denom != 0, rz_old / torch.where(denom != 0, denom, 1.0), 0.0)
        # a row that has converged does not move
        alpha = torch.where(done, torch.zeros_like(alpha), alpha)
        # in place, without the (B, K) temporaries of alpha * p and alpha * Ap
        x.addcmul_(alpha.reshape(-1, 1), p)
        r.addcmul_(alpha.reshape(-1, 1), Ap, value=-1.0)
        rs_new = _wdot(r, r)

        residual_norms.append(torch.sqrt(rs_new))

        # stopping criterion: relative residual of each row, in the same
        # weighted norm as rs_new
        done = done | (torch.sqrt(rs_new) <= tol * b_row)
        if bool(done.all()):
            rs_old = rs_new
            stop_reason = "converged"
            break

        if preconditioner is None:
            z, rz_new = r, rs_new
        else:
            z = r * preconditioner
            rz_new = _wdot(r, z)
        beta = torch.where(rz_old != 0, rz_new / torch.where(rz_old != 0, rz_old, 1.0), 0.0)
        # keep the direction of a converged row bounded (it takes no step)
        beta = torch.where(done, torch.zeros_like(beta), beta)
        p.mul_(beta.reshape(-1, 1)).add_(z)
        rs_old = rs_new
        rz_old = rz_new
        if k%4==0 and verbose:
            # rs_old has one entry per batch row (shape (B,), or 0-d when B==1);
            # print the worst-case (max) row so this works for both unbatched and
            # batched (B>1) inputs.
            print('Itt %d : %.4g'%(k, float(rs_old.max())))

    info = {
        "residual_norms": torch.stack(residual_norms),
        "niters": torch.tensor(len(residual_norms) - 1, device=b.device),
    }
    if diagnostics:
        info["convergence"] = cg_convergence(A_mv, b, x, info["residual_norms"], weight,
                                             tol, len(residual_norms) - 1, max_iter,
                                             stop_reason, bad_curvature, roundoff_scale)
    if verbose:
        print('Final Itt %d : %.4g'%(k, float(rs_old.max())))
    return x, info


def _masked(r: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """``r`` with the masked samples (0 in ``mask``) set to 0; ``r`` if no mask.
    In place: ``r`` is always a fresh product (``_rmatmul``, a difference)."""
    return r if mask is None else r.mul_(mask)


@torch.no_grad()
def least_squares_cg(M,
        MT,
        y,
        x_ref,
        x0,
        max_iter = 200,
        tol = 1e-6,
        damp = 0.0,
        verbose: bool = True,
        weight: Optional[torch.Tensor] = None,
        M_t: Optional[torch.Tensor] = None,
        MT_t: Optional[torch.Tensor] = None,
        preconditioner: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        diagnostics: bool = False,
        ):
    """
    Solve for delta in a damped least-squares problem without forming dense matrices.

    ``M`` and ``MT`` are *not* Euclidean transposes of one another (each is
    normalized against a different axis of the raw weight matrix), but ``MT``
    is exactly the adjoint of ``M`` with respect to a pair of weighted inner
    products: ``<.,.>_Dy`` on the sample space (weight = per-sample row-sum
    used to normalize ``MT``) and ``<.,.>_Dx`` on the HEALPix-cell space
    (weight = per-cell column-sum used to normalize ``M``, passed here as
    ``weight``). Concretely ``MT = Dx @ M.T @ Dy^-1`` (in this module's
    row-vector convention). This solves the stationarity condition of the
    *weighted* least-squares problem

        delta_hat = argmin_delta || delta @ MT - r_ref ||^2_Dy + damp * || delta ||^2_Dx

    where ``r_ref = y - x_ref @ MT`` is the sample-space residual, which is
    exactly:

        (MT-then-M + damp*I) delta = (y - x_ref @ MT) @ M

    i.e. the same linear system as a naive (unweighted) Tikhonov normal
    equation, but its correct interpretation -- and the correct inner product
    for the Conjugate Gradient solver below -- uses ``Dx = weight`` (see
    :func:`conjugate_gradient`).

    Shapes:
        M      : (N, K) sparse CSR
        MT     : (K, N) sparse CSR
        y      : (B, N)
        x_ref  : (B, K)
        delta  : (B, K)
        weight : (K,) or None -- Dx, the per-cell weight columns of M were
        normalized by; None falls back to the (formally unjustified)
        Euclidean inner product.
        M_t, MT_t : optional transposes of ``M`` and ``MT`` stored as CSR
        (``_csr_transpose``); with them the products run as CSR x dense
        (see ``_rmatmul``), same result, much faster.
        mask : (B, N) or None -- 1 for a sample that carries data, 0 for one
        that does not (its value is not fitted). It multiplies the sample-space
        residual in the right-hand side and in the operator,
        ``(M^T diag(mask) M + damp I) delta = ((y - x_ref @ MT) * mask) @ M``,
        so a masked sample has no weight in the fit. A 0/1 diagonal in sample
        space keeps the operator self-adjoint and positive semi-definite in the
        same inner products. None: every sample counts (unchanged).
    """

    # b = M^T y
    projected = _rmatmul(x_ref, MT, MT_t)
    b = _rmatmul(_masked(y - projected, mask), M, M_t)
    roundoff_scale = (_rmatmul(_masked(y.abs() + projected.abs(), mask), M, M_t)
                      if diagnostics else None)
    def A_mv(v: torch.Tensor) -> torch.Tensor:
        # (M^T M + damp I) v
        return _rmatmul(_masked(_rmatmul(v, MT, MT_t), mask), M, M_t) + damp * v

    x, info = conjugate_gradient(
        A_mv=A_mv, b=b, x0=x0, max_iter=max_iter, tol=tol, verbose=verbose, weight=weight,
        preconditioner=preconditioner, diagnostics=diagnostics, roundoff_scale=roundoff_scale,
    )
    return x, info


@torch.no_grad()
def bounded_least_squares_cg(M,
        MT,
        y,
        x_ref,
        x0,
        lower: torch.Tensor,
        upper: torch.Tensor,
        max_iter = 200,
        tol = 1e-6,
        damp = 0.0,
        max_outer: int = 10,
        verbose: bool = True,
        weight: Optional[torch.Tensor] = None,
        M_t: Optional[torch.Tensor] = None,
        MT_t: Optional[torch.Tensor] = None,
        preconditioner: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        diagnostics: bool = False,
        ):
    """
    Same damped weighted least-squares problem as ``least_squares_cg``,
    under the box constraint ``lower <= delta <= upper`` (cell by cell).

    The unconstrained problem is solved by
    :func:`~healpix_resample.psf.least_squares_cg`.

    The bounds are hard constraints of the fit, not a clip of its result.
    An active-set loop around the same weighted CG:

    1. **Hold.** A cell at a bound whose gradient points out of the box is
       *active*: it is held at that bound and its CG search direction is
       zeroed. With ``r = b - A delta`` (``-r`` is the gradient in the ``Dx``
       metric, and ``Dx`` is a positive diagonal so the sign is the same in
       any metric), a cell is active at its lower bound when ``r_k <= 0`` and
       at its upper bound when ``r_k >= 0``.
    2. **Solve.** CG on the free cells only, for the step ``d`` that cancels
       the residual there with the active cells fixed. The active cells still
       enter the forward model ``delta @ MT``: the samples they cannot explain
       any more leave a residual that the free neighbours take up. That is
       how a cell held at 0 constrains its neighbours, and how the energy a
       cell held at its upper bound cannot carry is spread around it.
    3. **Clamp.** Cells the step takes out of the box are clamped to the
       bound they crossed and become active at the next pass.
    4. **Release.** Repeat until a pass clamps nothing and no active cell
       has a gradient pointing back into the box (Karush-Kuhn-Tucker
       conditions), or until ``max_outer`` passes.

    Restricting the operator to the free cells keeps it self-adjoint and
    positive-definite in the ``Dx`` metric (``Dx`` is diagonal), so the
    inner solve is the same :func:`conjugate_gradient` as the unbounded fit.

    Shapes:
        lower, upper : (B, K), bounds on ``delta`` (``-inf``/``+inf`` where a
        side is not constrained). Everything else (``M_t``, ``MT_t`` and
        ``mask`` included) as in :func:`least_squares_cg`.

    Returns:
        delta: (B, K)
        info: dict with ``residual_norms`` (all inner CG iterations, stacked),
        ``niters`` (their total), ``n_outer`` and the final ``at_lower`` /
        ``at_upper`` masks (B, K) of the cells held at a bound.
    """
    projected = _rmatmul(x_ref, MT, MT_t)
    b = _rmatmul(_masked(y - projected, mask), M, M_t)
    roundoff_scale = (_rmatmul(_masked(y.abs() + projected.abs(), mask), M, M_t)
                      if diagnostics else None)

    def A_mv(v: torch.Tensor) -> torch.Tensor:
        return _rmatmul(_masked(_rmatmul(v, MT, MT_t), mask), M, M_t) + damp * v

    x = torch.minimum(torch.maximum(x0, lower), upper)
    if b.shape[-1] == 0:
        # no cell to fit (K = 0, see KNeighborsResampler with out_cell_ids)
        empty = torch.zeros_like(x, dtype=torch.bool)
        return x, {
            "residual_norms": torch.zeros((1, b.shape[0]), device=b.device, dtype=b.dtype),
            "niters": torch.tensor(0, device=b.device),
            "n_outer": 0,
            "at_lower": empty,
            "at_upper": empty,
        }
    # Tolerance of the KKT sign tests, per batch row: without it, a gradient
    # that is zero up to rounding would hold and release the same cell at
    # every pass.
    eps = max(float(tol), 100.0 * torch.finfo(b.dtype).eps)
    kkt_tol = eps * b.abs().amax(dim=-1, keepdim=True)

    residual_norms = []
    cg_diagnostics = []
    niters = torch.tensor(0, device=b.device)
    n_outer = 0
    for n_outer in range(1, max_outer + 1):
        ax = A_mv(x)
        r = b - ax
        at_lower = (x <= lower) & (r <= kkt_tol)
        at_upper = (x >= upper) & (r >= -kkt_tol)
        free = ~(at_lower | at_upper)
        free_f = free.to(b.dtype)

        def A_free(v: torch.Tensor) -> torch.Tensor:
            return free_f * A_mv(free_f * v)

        d, info = conjugate_gradient(
            A_mv=A_free, b=free_f * r, max_iter=max_iter, tol=tol,
            verbose=verbose, weight=weight, preconditioner=preconditioner, diagnostics=diagnostics,
            roundoff_scale=free_f * (roundoff_scale + ax.abs()) if diagnostics else None,
        )
        if diagnostics:
            cg_diagnostics.append(info["convergence"])
        residual_norms.append(info["residual_norms"].reshape(-1, b.shape[0]))
        niters = niters + info["niters"]

        x_new = x + free_f * d
        crossed = (x_new < lower) | (x_new > upper)
        x = torch.minimum(torch.maximum(x_new, lower), upper)

        if bool(crossed.any()):
            continue
        r = b - A_mv(x)
        release = (at_lower & (r > kkt_tol)) | (at_upper & (r < -kkt_tol))
        if not bool(release.any()):
            break

    if verbose:
        print('Bounded fit: %d pass(es), %d CG iterations' % (n_outer, int(niters)))

    r = b - A_mv(x)
    info = {
        "residual_norms": torch.cat(residual_norms, dim=0),
        "niters": niters,
        "n_outer": n_outer,
        "at_lower": (x <= lower) & (r <= kkt_tol),
        "at_upper": (x >= upper) & (r >= -kkt_tol),
    }
    if diagnostics:
        info["cg_diagnostics"] = cg_diagnostics
        info["bounded_convergence"] = bounded_convergence(b, x, r, lower, upper,
                                                          kkt_tol, n_outer, max_outer, roundoff_scale)
    return x, info




class PSFResampler(KNeighborsResampler, Generic[T_Array]):
    @constructor_aliases
    def __init__(
        self,
        lon_deg,
        lat_deg,
        level: int,
        *,
        out_cell_ids=None,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        verbose: bool = False,
        ellipsoid: str = "WGS84",
        Npt: int = 9,
        sigma_m=None,
        threshold: float = 0.1,
        area: Optional[T_Array] = None,
        fill_missing_out_cells: bool = False,
        **kwargs,
    ):
        """
        PSF regridding Set.

        Parameters
        ----------
        fill_missing_out_cells : bool
            Only relevant when ``out_cell_ids`` is supplied. Some requested
            output cells can end up with too little real kernel support (an
            empty or near-empty column of ``M``, or -- separately -- some
            input samples with too little real link weight in ``MT``) --
            e.g. when ``out_cell_ids`` force-includes cells the KNN search
            wouldn't have retained on its own. This originated as a targeted
            patch for a specific use case (river mouths in ocean models,
            where an approximate value was preferred over a gap), but the
            fallback it triggers is expensive: an unvectorized Python loop
            computing a full distance search per affected cell/sample
            (``comp_matrix``'s ``bad_k`` handling), which can be very slow
            for more than a handful of affected cells -- exactly the
            situation you can hit when combining ``out_cell_ids`` with
            :func:`~healpix_resample.subset_for_parent_cell`.

            - ``False`` (the default): skip that fallback entirely. Output
              cells that don't have enough real support are left as ``nan``
              in ``resample()``'s result rather than filled with an
              approximate nearest-single-sample value -- correct, and fast.
            - ``True``: restore the original fallback-fill behaviour exactly
              (approximate but non-NaN values for weakly-supported cells).
              Opt into this only if you specifically need a value rather
              than a gap for those cells, and can tolerate the extra
              construction cost when many cells/samples are affected.
        area : array-like, "auto", or None
            Per-sample pixel area/weight of the *native* (source) grid, shape
            ``(N,)``. This is baked directly into the source-to-HEALPix
            operator ``M`` (a.k.a. ``B`` in the accompanying paper) -- larger
            source pixels contribute proportionally more to a HEALPix cell's
            reconstructed value -- making the reconstruction a *conservative
            rebinning* rather than a plain local average. The HEALPix side
            needs no such weight since HEALPix cells are equal-area
            (iso-surface) by construction. This does not by itself guarantee
            *exact* global conservation (see ``resample(..., conservative=True)``
            for that); it removes the local bias a plain unweighted average
            would otherwise introduce.

            - If omitted (``None``, the default) or ``"auto"``: the area is
              estimated automatically from the grid's geometry, assuming
              samples share latitude "rings" as in regular lat/lon grids or
              reduced Gaussian grids (e.g. ECMWF's N-grids -- see
              :func:`~healpix_resample.base.estimate_pixel_area`). If no such
              structure is detected (e.g. a grid regular in a different
              projection such as UTM, or scattered points), silently falls
              back to a uniform weight of ``1.0`` per sample -- the same as
              the current, unweighted behaviour.
            - If an explicit array: used as-is (own convention/units; only
              ratios matter).
        """
        # Ensure ring_search_max >= ring_search_init(Npt) so the KNN search
        # loop in healpix_weighted_nearest actually executes.
        #
        # healpix_weighted_nearest computes:
        #   r_min            = ceil((sqrt(Npt) - 1) / 2)
        #   ring_search_init = max(1, r_min + 1)
        #
        # KNeighborsResampler's default ring_search_max=2 is too small for
        # Npt >= 16 (needs ring_search_init=3) -- when that happens the
        # search loop's `while r <= ring_search_max` condition is false
        # before its first iteration, every sample's `hi` stays at -1 for
        # every slot, and *every* retained cell then looks "never selected
        # by any sample's own Npt-nearest search" and gets pruned --
        # surfacing as KNeighborsResampler's "dropping N retained cell(s)"
        # warning at N == essentially the whole operator. BicubicResampler
        # and NearestResampler already auto-correct this (see their
        # __init__); PSFResampler didn't, which went unnoticed while every
        # caller used the historical default Npt=9 (small enough that
        # ring_search_init=2 == the old ring_search_max=2 by coincidence).
        # It starts mattering as soon as Npt grows past ~9 -- e.g. via
        # healpix_resample.recommend_npt() for a PSF wider than one cell.
        # Auto-correct here only when the caller hasn't supplied
        # ring_search_max explicitly -- copied from
        # NearestResampler.__init__ (nearest.py:67-84).
        if "ring_search_max" not in kwargs:
            r_min = int(math.ceil((math.sqrt(Npt) - 1.0) / 2.0))
            ring_search_init_needed = max(1, r_min + 1)
            # +2 margin so the loop has room to grow and find Npt candidates
            kwargs["ring_search_max"] = ring_search_init_needed + 2

        N = lon_deg.numel() if isinstance(lon_deg, torch.Tensor) else len(lon_deg)
        if device is None:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)
        radius = float(kwargs.get("radius", 6371000.0))

        if area is None or (isinstance(area, str) and area == "auto"):
            estimated = estimate_pixel_area(lon_deg, lat_deg, radius=radius)
            if estimated is not None:
                if verbose:
                    print(
                        "[PSFResampler] area not provided: auto-estimated from "
                        "shared-latitude-ring grid structure."
                    )
                area_t = torch.as_tensor(estimated, dtype=dtype, device=dev)
            else:
                if verbose:
                    print(
                        "[PSFResampler] area not provided and no shared-latitude-ring "
                        "structure detected: falling back to a uniform weight of 1.0 "
                        "per sample."
                    )
                area_t = torch.ones(N, dtype=dtype, device=dev)
        else:
            area_t = area if isinstance(area, torch.Tensor) else torch.as_tensor(area)
            area_t = area_t.to(dev, dtype=dtype).reshape(-1)
            if area_t.numel() != N:
                raise ValueError(
                    f"area must have {N} elements (one per sample), got {area_t.numel()}"
                )
        # Set before super().__init__() -- KNeighborsResampler.__init__ calls
        # comp_matrix() internally at construction time, and comp_matrix()
        # (below) needs self.area and self.fill_missing_out_cells to already
        # exist.
        self.area = area_t
        self.fill_missing_out_cells = bool(fill_missing_out_cells)
        # sample coordinates (radians, float64), for the local frames of
        # resample_vector: 16 bytes per sample
        self._sample_lonlat_rad = tuple(
            torch.deg2rad(torch.as_tensor(a).detach().reshape(-1).to(dev, dtype=torch.float64))
            for a in (lon_deg, lat_deg)
        )

        super().__init__(
            lon_deg=lon_deg,
            lat_deg=lat_deg,
            level=level,
            out_cell_ids=out_cell_ids,
            device=device,
            dtype=dtype,
            verbose=verbose,
            ellipsoid=ellipsoid,
            Npt=Npt,
            sigma_m=sigma_m,
            threshold=threshold,
            **kwargs,
        )

    def comp_matrix(self):
        # --- weights per sample->cell link
        # w = exp(-2*d^2/sigma^2)
        w_raw = torch.exp((-2.0) * (self.d_m * self.d_m) / (self.sigma_m * self.sigma_m))

        # Conservative rebinning: bake the native-grid (source) pixel area into
        # the raw weights before normalization. Multiplying by self.area here
        # (uniform 1.0 if not supplied -- see __init__) and letting M and MT
        # both be built from these area-weighted raw weights, rather than only
        # weighting M, is what keeps MT == the *unweighted* adjoint of M w.r.t.
        # the plain (non-area) construction: the per-sample area factor cancels
        # out of MT's own per-sample normalization algebraically (norm_row[i]
        # gains a factor of area[i], which then divides back out), leaving MT
        # unchanged while M becomes properly area-weighted -- exactly matching
        # "the output HEALPix grid is iso-surface, only the input needs
        # weighting". This also preserves the Dx-weighted adjoint relation
        # MT = Dx @ M.T @ Dy^-1 (see conjugate_gradient()/least_squares_cg()),
        # since that relation holds for *any* nonnegative raw weight matrix,
        # area-weighted or not.
        w = w_raw * self.area.unsqueeze(1)

        # Build (N,K) operator M and (K,N) operator MT.
        # We avoid numpy bincount; use torch.bincount on GPU.

        # idx: (N,Npt) row indices 0..N-1
        idx = torch.arange(self.N, device=self.device, dtype=torch.long)[:, None].expand(self.N, self.Npt)

        # -------- M : (N,K)  (normalized per column / per healpix cell)
        # norm_col[k] = sum_{i links to k} w[i,k]
        flat_hi = self.hi.reshape(-1)
        flat_w = w.reshape(-1)
        flat_w_raw = w_raw.reshape(-1)
        valid = flat_hi >= 0
        flat_hi_v = flat_hi[valid]
        flat_w_v = flat_w[valid]
        flat_w_raw_v = flat_w_raw[valid]
        flat_idx_v = idx.reshape(-1)[valid]
        # the links to the cells tied with a sample's Npt-th nearest one
        if self.tie_rows.numel():
            w_raw_tie = torch.exp((-2.0) * (self.tie_d * self.tie_d) / (self.sigma_m * self.sigma_m))
            flat_hi_v = torch.cat([flat_hi_v, self.tie_hi])
            flat_w_v = torch.cat([flat_w_v, w_raw_tie * self.area[self.tie_rows]])
            flat_w_raw_v = torch.cat([flat_w_raw_v, w_raw_tie])
            flat_idx_v = torch.cat([flat_idx_v, self.tie_rows])

        norm_col = torch.bincount(flat_hi_v, weights=flat_w_v, minlength=self.K).to(self.dtype)
        # norm_col_raw: the *area-independent* accumulated weight per cell --
        # used below (not norm_col) for the out_cell_ids support threshold, so
        # `threshold`'s meaning ("enough kernel support") doesn't silently
        # rescale with the units/magnitude of `area`.
        norm_col_raw = torch.bincount(flat_hi_v, weights=flat_w_raw_v, minlength=self.K).to(self.dtype)
        # weight divided by column sum.
        #
        # A column (or, below, a row) can have a zero sum even though it has
        # links: every one of its raw Gaussian weights underflowed to 0 -- in
        # float32 exp(-2 d^2 / sigma^2) is 0 past d ~ 7 sigma, which happens
        # for a sample whose nearest *requested* cells (out_cell_ids) are all
        # far away. 0 / 0 would put NaN into M / MT and poison every CG
        # iteration in resample() (the whole output came back NaN, #77).
        # Those links carry no information anyway: give them a weight of 0.
        wM = _safe_normalize(flat_w_v, norm_col[flat_hi_v])

        cell_out_ids = getattr(self, "cell_out_ids", None)
        if cell_out_ids is None:
            cell_out_ids = getattr(self, "out_cell_ids", None)
        if cell_out_ids is None or not self.fill_missing_out_cells:
            if self._comp_transposes_directly(
                flat_idx_v, flat_hi_v, flat_w_v, wM, norm_col, norm_col_raw, cell_out_ids
            ):
                return

        rowsM = flat_idx_v
        colsM = flat_hi_v
        indicesM = torch.stack([rowsM, colsM], dim=0)
        M_coo = torch.sparse_coo_tensor(
            indicesM,
            wM.to(self.dtype),
            size=(self.N, self.K),
            device=self.device,
            dtype=self.dtype,
        ).coalesce()

        # --- after initial M_coo = ... .coalesce()

        # -------- MT : (K,N) (normalized per row / per input sample)
        # norm_row[i] = sum_{k links from i} w[i,k]
        norm_row = torch.bincount(flat_idx_v, weights=flat_w_v, minlength=self.N).to(self.dtype)
        norm_row_raw = torch.bincount(flat_idx_v, weights=flat_w_raw_v, minlength=self.N).to(self.dtype)
        wMT = _safe_normalize(flat_w_v, norm_row[flat_idx_v])
            
        indicesMT = torch.stack([colsM, rowsM], dim=0)  # (hi, idx)
        MT_coo = torch.sparse_coo_tensor(
                indicesMT,
                wMT.to(self.dtype),
                size=(self.K, self.N),
                device=self.device,
                dtype=self.dtype,
            ).coalesce()
            
        
        cell_out_ids = getattr(self, "cell_out_ids", None)
        if cell_out_ids is None:
            cell_out_ids = getattr(self, "out_cell_ids", None)

        # Uncomputable output cells (requested via out_cell_ids but with too
        # little real kernel support to trust): resample() forces these to
        # NaN, unless fill_missing_out_cells=True restores the old
        # approximate-fallback behaviour instead. None when there's nothing
        # to flag (no out_cell_ids, or every requested cell has enough
        # support).
        self.uncomputable_out_cells = None

        if cell_out_ids is not None:
            # weak/empty columns in M (per output healpix cell k) -- compared
            # against the area-independent raw weight sum, so `threshold`
            # keeps its original meaning ("enough kernel support") regardless
            # of the magnitude/units of `area`.
            bad_k = torch.nonzero(norm_col_raw <= self.threshold).reshape(-1)

            if bad_k.numel() > 0 and not self.fill_missing_out_cells:
                # Fast path (default): don't run the expensive per-cell
                # fallback below at all. Leave these columns exactly as
                # computed (weak or empty) and record them so resample()
                # can force their output to nan -- see
                # fill_missing_out_cells's docstring in __init__.
                self.uncomputable_out_cells = bad_k.clone()

            if bad_k.numel() > 0 and self.fill_missing_out_cells:

                # Require geometry buffers (unit vectors)
                if (not hasattr(self, "xyz_samples")) or (not hasattr(self, "xyz_cells")):
                    raise RuntimeError(
                        "Fallback for missing out_cell_ids columns requires "
                        "self.xyz_samples (N,3) and self.xyz_cells (K,3)."
                    )

                # We'll REPLACE these columns: remove their current entries first
                I = M_coo.indices()
                V = M_coo.values()
                rows0 = I[0]
                cols0 = I[1]

                bad_set = set(int(x) for x in bad_k.detach().cpu().numpy().astype(np.int64))
                keep_mask = torch.ones_like(cols0, dtype=torch.bool)
                for kb in bad_set:
                    keep_mask &= (cols0 != int(kb))

                base_rows = rows0[keep_mask]
                base_cols = cols0[keep_mask]
                base_vals = V[keep_mask]

                # Fallback parameters (bilinear spirit)
                Npt_fallback = 1          # like bilinear
                eps = 1e-6
                sigma = float(self.sigma_m) if hasattr(self, "sigma_m") else 1.0

                add_rows, add_cols, add_vals = [], [], []
                
                # For each bad column, pick the closest source sample
                fallback_area = []
                for kb in range(len(bad_k)):
                    kb = int(kb)
                    # cosine similarity between all samples and the cell center
                    # (N,) = (N,3) @ (3,)
                    u = self.xyz_samples              # (N,3)
                    v = self.xyz_cells[bad_k[kb]]            # (3,)

                    dots = torch.sum((u - v)*(u - v), dim=1)    # (N,)


                    # take top-Npt_fallback closest (largest dot = smallest angular distance)
                    topv, topi = torch.topk(dots, k=min(Npt_fallback, self.N), largest=False)

                    add_rows.append(topi.to(torch.long))
                    add_cols.append(bad_k[kb:kb+1].clone().to(device=self.device, dtype=torch.long))
                    add_vals.append(torch.ones([1], dtype=self.dtype,device=self.device))
                    # this fallback column's raw weight is that single sample's
                    # own area (consistent units with area-weighted norm_col
                    # elsewhere), rather than a flat 1.0 -- see below.
                    fallback_area.append(self.area[topi[0]])

                add_rows = torch.cat(add_rows, dim=0)
                add_cols = torch.cat(add_cols, dim=0)
                add_vals = torch.cat(add_vals, dim=0)

                # rebuild M and coalesce
                new_rows = torch.cat([base_rows, add_rows], dim=0)
                new_cols = torch.cat([base_cols, add_cols], dim=0)
                new_vals = torch.cat([base_vals, add_vals], dim=0)

                M_coo = torch.sparse_coo_tensor(
                    torch.stack([new_rows, new_cols], dim=0),
                    new_vals,
                    size=(self.N, self.K),
                    device=self.device,
                    dtype=self.dtype,
                ).coalesce()

                # These columns now carry a single raw (unnormalized) fallback
                # link instead of their original (sub-threshold) weight sum --
                # correct Dx (norm_col) to match: the area of the single
                # sample used for the fallback link (matching the units of
                # area-weighted norm_col elsewhere; falls back to 1.0 when
                # area is uniform, same as before). See conjugate_gradient /
                # least_squares_cg docstrings for how Dx is used.
                norm_col = norm_col.clone()
                norm_col[bad_k] = torch.stack(fallback_area)

            if self.fill_missing_out_cells and self.K > 0:
                # Repair both directions from ONE raw link matrix. Updating
                # M and MT independently destroys weighted adjointness and
                # can make bounded CG diverge in mixed-mask batches.
                links = M_coo.indices()
                rows, cols = links[0], links[1]
                raw = M_coo.values() * norm_col[cols]
                row_weight = torch.bincount(rows, weights=raw, minlength=self.N).to(self.dtype)
                weak = (row_weight <= self.threshold * self.area) & (self.area > 0)
                weak_rows = torch.nonzero(weak).reshape(-1)
                if weak_rows.numel():
                    keep = ~weak[rows]
                    rows, cols, raw = rows[keep], cols[keep], raw[keep]
                    targets = []
                    for sample in weak_rows:
                        distance = ((self.xyz_cells - self.xyz_samples[sample]) ** 2).sum(dim=1)
                        targets.append(torch.argmin(distance))
                    rows = torch.cat([rows, weak_rows])
                    cols = torch.cat([cols, torch.stack(targets)])
                    raw = torch.cat([raw, self.area[weak_rows]])
                shared = torch.sparse_coo_tensor(
                    torch.stack([rows, cols]), raw, size=(self.N, self.K),
                    dtype=self.dtype, device=self.device,
                ).coalesce()
                rows, cols = shared.indices()
                raw = shared.values()
                norm_col = torch.bincount(cols, weights=raw, minlength=self.K).to(self.dtype)
                norm_row = torch.bincount(rows, weights=raw, minlength=self.N).to(self.dtype)
                M_coo = torch.sparse_coo_tensor(
                    torch.stack([rows, cols]), _safe_normalize(raw, norm_col[cols]),
                    size=(self.N, self.K), dtype=self.dtype, device=self.device,
                ).coalesce()
                MT_coo = torch.sparse_coo_tensor(
                    torch.stack([cols, rows]), _safe_normalize(raw, norm_row[rows]),
                    size=(self.K, self.N), dtype=self.dtype, device=self.device,
                ).coalesce()

        # Dx: the raw (pre-normalization) per-cell weight columns of M were
        # divided by -- i.e. the weighted inner product <.,.>_Dx that MT is
        # the adjoint of M for (MT = Dx @ M.T @ Dy^-1). Needed by resample()
        # to run Conjugate Gradient in the inner product it is actually SPD
        # in -- see conjugate_gradient()/least_squares_cg() docstrings.
        self.cell_weight = norm_col

        # Only the transposes of M and MT, as CSR, are kept: the Conjugate
        # Gradient and the reference field use them (see _rmatmul). M (COO)
        # and MT (CSR) are built from them on first access.
        self._M_t = _csr_transpose(M_coo)
        del M_coo
        self._MT_t = _csr_transpose(MT_coo)
        del MT_coo
        self._M = None
        self._MT = None

    def _comp_transposes_directly(
        self, rows, cols, w, wM, norm_col, norm_col_raw, cell_out_ids
    ) -> bool:
        """The CSR transposes of M and MT (what the Conjugate Gradient uses)
        built straight from the links (rows: samples, cols: cells), without
        the COO matrices and their sorts: entry by entry the transposes
        ``comp_matrix`` builds through ``coalesce`` and ``_csr_transpose``,
        with far fewer temporaries (the peak memory of a chunk of a few
        million samples). False, and nothing set, if a link appears twice (the COO path
        then sums them)."""
        N, K = self.N, self.K
        # (cell, sample) order: the rows of M.T; (sample, cell) order: the rows of MT.T
        key = cols * N + rows
        order_kn = torch.argsort(key, stable=True)
        sorted_key = key[order_kn]
        del key
        if sorted_key.numel() > 1 and bool((sorted_key[1:] == sorted_key[:-1]).any()):
            return False
        del sorted_key
        crow = torch.zeros(K + 1, dtype=torch.long, device=self.device)
        crow[1:] = torch.cumsum(torch.bincount(cols, minlength=K), 0)
        self._M_t = _csr_tensor(crow, rows[order_kn], wM.to(self.dtype)[order_kn], (K, N))
        del order_kn, crow

        norm_row = torch.bincount(rows, weights=w, minlength=N).to(self.dtype)
        wMT = _safe_normalize(w, norm_row[rows])
        del norm_row
        order_nk = torch.argsort(rows * K + cols, stable=True)
        crow = torch.zeros(N + 1, dtype=torch.long, device=self.device)
        crow[1:] = torch.cumsum(torch.bincount(rows, minlength=N), 0)
        self._MT_t = _csr_tensor(crow, cols[order_nk], wMT.to(self.dtype)[order_nk], (N, K))
        del order_nk, crow, wMT

        # as comp_matrix: the requested cells with too little kernel support
        self.uncomputable_out_cells = None
        if cell_out_ids is not None:
            bad_k = torch.nonzero(norm_col_raw <= self.threshold).reshape(-1)
            if bad_k.numel() > 0 and not self.fill_missing_out_cells:
                self.uncomputable_out_cells = bad_k.clone()
        self.cell_weight = norm_col
        self._M = None
        self._MT = None
        return True

    @property
    def M(self) -> torch.Tensor:
        """Sparse COO ``(N, K)`` operator, samples -> cells; built on first
        access from its transpose."""
        if getattr(self, "_M", None) is None and getattr(self, "_M_t", None) is not None:
            self._M = _csr_transpose(self._M_t).to_sparse_coo().coalesce()
        return self._M

    @M.setter
    def M(self, value: torch.Tensor) -> None:
        self._M = value
        self._M_t = None

    @property
    def MT(self) -> torch.Tensor:
        """Sparse CSR ``(K, N)`` operator, cells -> samples (``invert()``);
        built on first access from its transpose."""
        if getattr(self, "_MT", None) is None and getattr(self, "_MT_t", None) is not None:
            self._MT = _csr_transpose(self._MT_t)
        return self._MT

    @MT.setter
    def MT(self, value: torch.Tensor) -> None:
        self._MT = value
        self._MT_t = None

    def _cg_transposes(self) -> Tuple[Any, Any]:
        """Transposes of ``M`` and ``MT`` stored as CSR, for the Conjugate
        Gradient products (see :func:`_rmatmul`): the ones ``comp_matrix``
        keeps, or computed again after ``M`` / ``MT`` were set; wrapped for
        scipy on CPU."""
        if getattr(self, "_M_t", None) is None:
            self._M_t = _csr_transpose(self.M)
        if getattr(self, "_MT_t", None) is None:
            self._MT_t = _csr_transpose(self.MT)
        key = (id(self._M_t), id(self._MT_t))
        if getattr(self, "_cg_t_key", None) != key:
            transposes = (self._M_t, self._MT_t)
            if self.device.type == "cpu":
                transposes = tuple(_ScipyCSR(A) for A in transposes)
            self._cg_t = transposes
            self._cg_t_key = key
        return self._cg_t

    def _cg_diagonal(self, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Diagonal of the Conjugate Gradient operator without damping,
        ``v -> (v @ MT) @ M``: ``d_k = sum_n MT[k, n] M[n, k]`` (K,). Built once.

        With ``mask`` (B, N), 1 for a sample that carries data and 0 for one
        that does not, the diagonal of the masked operator, one per row:
        ``d_bk = sum_n MT[k, n] M[n, k] mask[b, n]`` (B, K)."""
        if mask is None and getattr(self, "_cg_diag", None) is not None:
            return self._cg_diag
        import scipy.sparse

        M_t, MT_t = (
            self._M_t if getattr(self, "_M_t", None) is not None else _csr_transpose(self.M),
            self._MT_t if getattr(self, "_MT_t", None) is not None else _csr_transpose(self.MT),
        )

        def sp(A):
            return scipy.sparse.csr_matrix(
                (A.values().cpu().numpy(), A.col_indices().cpu().numpy(),
                 A.crow_indices().cpu().numpy()),
                shape=tuple(A.shape),
            )

        # (K, N): the terms MT[k, n] M[n, k] of the diagonal, summed over n.
        # Not kept (about the size of the operator): a call with a mask builds
        # them again.
        terms = sp(M_t).multiply(sp(MT_t).T).tocsr()
        if mask is None:
            d = np.asarray(terms.sum(axis=1)).reshape(-1)
            self._cg_diag = torch.as_tensor(d, dtype=self.dtype, device=self.device)
            return self._cg_diag
        d = np.asarray(terms @ mask.to(self.dtype).cpu().numpy().T)            # (K, B)
        return torch.as_tensor(d, dtype=self.dtype, device=self.device).T      # (B, K), a view

    def _jacobi(self, lam: float, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Inverse diagonal of ``MT M + lam`` (1 where it is 0), (K,), or one
        per row (B, K) with a sample ``mask`` (see :meth:`_cg_diagonal`)."""
        d = self._cg_diagonal(mask) + lam
        return torch.where(d > 0, 1.0 / torch.where(d > 0, d, 1.0), 1.0)

    @torch.no_grad()
    @damping_alias
    def resample(
        self,
        val: T_Array,
        *,
        lam: float = 0.0,
        max_iter: int = 100,
        tol: float = 1e-8,
        x0: Optional[torch.Tensor] = None,
        return_info: bool = False,
        conservative: "bool | str" = False,
        clip=None,
        max_outer: int = 10,
        jacobi: bool = False,
        min_valid_weight: float = 0.5,
        return_coverage: bool = False,
        precision_aware: bool = True,
    ) -> ResampleResults[T_Array]:
        """Estimate the HEALPix field from unstructured samples.

        Args:
            val: (B,N) or (N,) values at lon/lat sample points
            lam: Tikhonov regularization strength (damping) used in CG
            max_iter, tol: CG parameters
            precision_aware: enable PSF-only precision-aware stopping
                threshold. Uses ``max(tol, 10 * torch.finfo(self.dtype).eps)``
                for every PSF CG subsolve, including bounded and conservation
                solves. A requested tolerance below this floor is raised.
                True by default; False restores historical stopping.
                Does not change lam, clip, CG updates or
                the output dtype. This threshold is not an accuracy guarantee.
            jacobi: precondition the Conjugate Gradient with the inverse
                diagonal of its operator (``MT M + lam``, see
                `_cg_diagonal`): fewer iterations to the same ``tol``
                (the result agrees to that tolerance, not bit for bit)
            x0: optional initial guess for the *delta* around x_ref, shape (B,K)
            return_info: whether to return CG diagnostics
            conservative: if True, apply an exact linear-equality correction
                (minimum-distortion in the same Dx-weighted metric CG uses) so
                that the unweighted mean of the output HEALPix field exactly
                matches the area-weighted mean of the input samples:
                ``mean(hval) == sum(val*area)/sum(area)``. Because HEALPix
                cells are equal-area, this is equivalent to conserving the
                total area-integrated quantity. See ``area`` in ``__init__``.
                In a batch row with NaN samples the mean is taken over the
                cells that are returned (not NaN, see "NaN handling") and the
                sums over the valid samples: the returned cells meet the
                target exactly, also with the default ``min_valid_weight``.
                Off by default -- does not change existing behaviour.
                ``"scale"`` (with ``clip``): the same target, met by scaling
                the bounded fit towards the bound the mean moved away from
                (see "Bounded fit"); keeps the shape of a sparse field.
            clip: ``None`` (the default: unconstrained fit, existing
                behaviour) or a pair ``(lo, hi)`` of hard bounds on the
                output, imposed inside the fit rather than applied to its
                result (see "Bounded fit" below). Each side is ``None`` (that
                side is not constrained), a number, or ``"input"`` (the min,
                or max, of the row's valid input samples). For example
                ``clip=(0.0, None)`` for a non-negative field,
                ``clip=(None, 1.0)`` for an upper bound only, and
                ``clip=("input", "input")`` to stay within the input range.
            max_outer: with ``clip``, the maximum number of hold/solve/release
                passes of the bounded fit; each pass runs one CG of up to
                ``max_iter`` iterations.
            min_valid_weight: a number in ``[0, 1]`` (default ``0.5``). In a
                batch row that holds NaN samples, an output cell whose share
                of valid kernel weight is below this value is returned as
                NaN (see "NaN handling" below). ``0.0`` only masks the cells
                that have no valid weight at all, ``1.0`` only keeps cells
                whose whole support is valid. Rows without any NaN sample
                are never masked.

        Coverage diagnostics
        --------------------
        return_coverage=True returns valid_weight_fraction with the same shape
        as cell_data: (valid @ M) / (1 @ M), using nonnegative reference weights
        (Gaussian links plus nearest-sample links when filling is requested).
        Cells with no geometric support have fraction zero. All-NaN rows have
        zero coverage. Coverage is not a confidence probability or uncertainty;
        low-coverage cells can still be masked by min_valid_weight. Disabling
        this option preserves the solve and avoids the additional products.
        GroupBy reports geometric sample_count separately, including NaNs.

        Sparse sampling
        ---------------
        With lam=0, more cells than input samples triggers
        UnderdeterminedPSFWarning, with or without ``clip``: bounds hold only
        the cells that reach them and leave the others undetermined, so they
        do not make the fit unique; damping (``lam > 0``) does. This
        structural count check does not detect every ill-conditioned system
        and does not change the solution. For a source coarser than the
        target, such as ERA5 on its N320 grid to level 8, use a small damping
        (``lam=0.03`` was measured) and physical bounds where the field has
        them; see the PSF user guide.

        Numerical convergence
        ---------------------
        PSFConvergenceWarning aggregates failed fresh-residual checks, CG
        breakdown/nonfinite arithmetic, and failed bounded KKT/conservation
        checks once per call, with original batch row IDs and solve budgets.
        Checks allow scale-dependent roundoff and do not alter iterates.
        Successful convergence on the last iteration is not a failure.
        Expected missing-data NaNs are excluded. Diagnostics add a fresh
        operator product per CG subsolve and do not certify physical validity.

        Bounded fit
        -----------
        With ``clip``, the fit solves the same weighted least-squares problem
        under ``lo <= hval <= hi`` (see :func:`bounded_least_squares_cg`). A
        cell that the fit would push out of the box is held at the bound and
        removed from the free unknowns, but its value still enters the
        forward model: the samples it can no longer explain leave a residual
        that the free neighbouring cells take up. A cell held at 0 thus pulls
        its neighbours down a little instead of being zeroed after the fact,
        and the energy a cell held at its upper bound cannot carry is spread
        to the cells around it.

        A lower bound such as ``0`` is usually physical (reflectances,
        concentrations, precipitation). An upper bound is a stronger choice:
        a sharp, bright feature smoothed by the PSF of the input is
        legitimately reconstructed above the input values, so capping it at
        the input maximum spreads that energy over its neighbours and widens
        the feature.

        With ``conservative=True``, the conservation correction is computed
        on the free cells only, and cells it would take out of the box are
        held at their bound before the correction is computed again, so the
        output satisfies both the bounds and the conservation constraint
        whenever the target is reachable within the box.

        A bound raises the mean of a sparse field: the negative lobes of the
        fit around small positive features are held at 0, and their mass
        stays (``cl`` at 50 hPa in ERA5: +29 %). ``conservative=True`` removes
        it with the shape ``H^-1 1`` restricted to the free cells, which
        distorts small isolated features. ``conservative="scale"`` instead
        scales the bounded fit towards the bound it moved away from, per row:
        ``h' = lo + s (h - lo)`` when the mean is too high, ``h' = hi - s (hi
        - h)`` when it is too low, with ``s`` in [0, 1] chosen to meet the
        target. The field stays in its box, the shape (and the large-scale
        correlation) of the bounded fit is kept, and no solve is added. A row
        whose needed bound is not finite, or whose target is out of reach
        (``s`` outside [0, 1]), gets the correction of ``conservative=True``.

        The number of cells held at each bound is returned in
        ``ResampleResults.n_clipped_low`` and ``n_clipped_high``. A row of
        ``val`` without any valid sample is returned as NaN, as without
        ``clip``, and counts 0 in both.

        NaN handling
        ------------
        NaN-valued samples in ``val`` are filtered out *before* the CG solve,
        not masked from the output afterwards. This matters specifically for
        ``PSFResampler``: ``least_squares_cg``/``conjugate_gradient`` compute
        ``alpha``/``beta`` from ``_wdot``, a sum over *all* K cells for each
        batch row (see ``conjugate_gradient`` docstring). A single unfiltered
        NaN sample would make ``x_ref = y @ M`` (and everything derived from
        it) NaN in every cell whose support includes that sample, and the
        very first ``_wdot`` reduction would then turn the CG update for the
        *entire* batch row into NaN -- not just the cells near the bad
        sample, unlike ``BilinearResampler``/``NearestResampler``.

        Concretely: NaN samples are replaced by ``0`` (per batch row) so that
        no NaN enters the products, and they carry no weight in the fit. With
        ``v`` the valid mask of the row (1 for a sample, 0 for a NaN sample),
        the reference field is the mean of the valid samples,
        ``x_ref = (y @ M) / share`` where ``share = (v @ M) / (1 @ M)`` is the
        share of valid weight of the cell (1 without NaN, so ``x_ref = y @ M``
        there), and the system solved for ``delta`` is
        ``(M^T diag(v) M + lam I) delta = ((y - x_ref @ MT) * v) @ M``: the
        residual of a NaN sample is not fitted. The same holds with ``clip``
        (the bounded fit), with ``conservative=True`` (the correction uses the
        masked operator, and its constraint is on the cells that are
        returned) and with ``jacobi=True`` (one diagonal per row). The sparse
        operators ``M`` and ``MT`` are the ones built at construction, whatever
        the NaN pattern of the row, and rows with different patterns can be
        resampled in one call. A NaN sample behaves as if it were absent
        (the cells next to it are those of the system with its rows deleted)
        for ``lam -> 0``. With ``lam > 0`` the damping towards ``x_ref`` acts
        with the full kernel weight: in a cell with a share of valid weight
        below 1 the regularisation towards the reference field is stronger,
        by the factor ``1 / share``, than if the NaN samples were absent
        (equal for ``lam -> 0``). A resampler built from the valid samples
        only also normalises the kernel weights of the samples next to the
        gap over its own cells, so the two are not equal there to better than
        a few per cent of the kernel weight.

        Input without NaN samples goes through the unchanged operations
        (bit for bit the same cell data and ``cg_niters``). In a batch with
        mixed rows, a row without NaN samples equals the same row resampled
        alone to the solver tolerance, not bit for bit: each row stops on its
        own tolerance (#151), but the iterations it shares with the other
        rows of the call follow a different path.

        Cost with NaN samples (only when some row has them): a float
        ``(B, N)`` mask, the in-place product of the residual with it in each
        CG iteration (no new array), a ``(B, K)`` boolean, and for the
        reference field two ``(P, K)`` temporaries for the ``P`` rows with NaN.
        With ``jacobi=True`` one preconditioner per row, ``(B, K)`` instead of
        ``(K,)``, and its setup builds the ``(K, N)`` sparse terms of the
        diagonal again in each call (they are not kept) with a ``(B, K)``
        product, transient. With ``conservative=True`` the correction solves
        one right-hand side per row, ``(S, K)`` arrays for the target, the
        mask of the returned cells and the correction, and ``S`` times the
        matrix products of the single right-hand side of an input without NaN.
        For float32, ``B = 20``, ``N = 2e6``, ``K = 4e6`` (``(B, N)`` 160 MB,
        ``(B, K)`` 320 MB, sizes from the shapes, not measured): mask 160 MB,
        boolean 80 MB, reference temporaries up to 640 MB, ``jacobi`` 320 MB
        kept and about 1 GB transient, ``conservative`` 3 x 320 MB. On a
        10000-sample test grid (one thread) one row with NaN samples took 3 to
        10 % longer than the same row without; ``conservative=True`` with 8
        rows, one with NaN samples, 1.7 times as long.

        Cells with little valid weight stay badly determined, as they rest on
        few valid samples. To keep such cells from passing as data, the share
        of valid weight of each output cell is computed per batch row, ``(valid @ M) / (1 @ M)``
        (the operator that gives ``x_ref`` applied to the valid mask, divided
        by the same operator applied to all-ones, so it does not depend on how
        ``M`` is normalized), and the cells whose share is below
        ``min_valid_weight`` are set to NaN after the solve. A cell with no
        valid weight at all (share ``<= 0``) is always set to NaN, also with
        ``min_valid_weight=0.0``; otherwise a cell is masked when its share is
        below ``min_valid_weight`` by more than a rounding tolerance (so that
        ``1.0`` does not mask cells that are fully valid). Rows without NaN
        samples skip this step and are unchanged. With ``clip``, the masked
        cells are not counted in ``n_clipped_low`` / ``n_clipped_high``. With
        ``conservative=True`` the constraint is on the cells that are
        returned, so cells that are masked (and cells without valid weight) do
        not take part in it; the cells flagged uncomputable below are left out
        of it too. ``min_valid_weight`` bounds how little valid support a
        returned cell has.

        The default ``min_valid_weight=0.5`` changes earlier results: cells
        less than half covered by valid samples, at the edge of a NaN area,
        used to come back diluted towards 0 and are now NaN;
        ``min_valid_weight=0.0`` keeps them (computed from the valid samples
        only).

        Batch rows where *every* sample is NaN are handled separately: they
        are excluded from the CG solve entirely (rather than relying on the
        ``0/0`` that an all-zero row would otherwise produce inside
        ``conjugate_gradient``, which is not guaranteed to resolve to NaN
        without corrupting the stopping test of the other rows there) and their ``hval`` row is set
        directly to ``nan``. ``cg_residual_norms``/``cg_niters`` reflect only
        the rows that actually went through a CG solve; if every row is
        all-NaN, ``cg_niters`` is ``0`` and ``cg_residual_norms`` is ``nan``.

        Uncomputable ``out_cell_ids`` cells also read as NaN by default
        --------------------------------------------------------------------
        Separately from sample-side NaN handling above: if this instance was
        constructed with ``out_cell_ids`` and ``fill_missing_out_cells=False``
        (the default), any requested cell with too little real kernel
        support is forced to ``nan`` here, for every batch row, rather than
        filled with an approximate value -- see ``fill_missing_out_cells`` in
        ``__init__``.

        Returns:
            hval: (B,K) or (K,)
            (optional) info: CG information dict
        """
        if not isinstance(precision_aware, bool):
            raise ValueError("precision_aware must be a boolean")
        solve_tol = tol
        if precision_aware:
            if (isinstance(tol, bool) or not isinstance(tol, numbers.Real)
                    or not math.isfinite(float(tol)) or tol < 0):
                raise ValueError("precision-aware tolerance must be finite and nonnegative")
            solve_tol = max(float(tol), 10 * torch.finfo(self.dtype).eps)
        if (
            isinstance(min_valid_weight, bool)
            or not isinstance(min_valid_weight, numbers.Real)
            or not 0.0 <= float(min_valid_weight) <= 1.0
        ):
            raise ValueError(
                f"min_valid_weight must be a number in [0, 1], got {min_valid_weight!r}."
            )
        if lam == 0 and self.K > self.N:
            warnings.warn(
                "Potentially underdetermined PSF fit: more output cells than input "
                "samples with lam=0; use explicit damping (e.g. lam=0.03). Bounds "
                "(clip) hold only the cells that reach them and do not make the fit "
                "unique. This count check is not a condition-number estimate.",
                UnderdeterminedPSFWarning, stacklevel=2,
            )
        if not isinstance(return_coverage, bool):
            raise ValueError("return_coverage must be a boolean")
        y = val if isinstance(val, torch.Tensor) else torch.as_tensor(val)
        y = y.to(self.device, dtype=self.dtype)
        clean_shape=False
        if y.ndim == 1:
            clean_shape=True
            y = y[None, :]

        # --- NaN filtering (see "NaN handling" in the docstring above) -----
        nan_mask = torch.isnan(y)
        valid = ~nan_mask
        y_filled = torch.where(valid, y, torch.zeros_like(y))

        # Rows with no valid sample at all can't go through the shared CG
        # loop (its stopping criteria are computed across all batch rows at
        # once -- see conjugate_gradient()); exclude them up front and patch
        # NaN back in afterwards instead.
        row_has_data = valid.any(dim=-1)                      # (B,)
        B = y.shape[0]

        # reference field (B,K) -- from the NaN-filled input, so a bad
        # sample only zeroes its own (normalized) contribution instead of
        # poisoning x_ref with NaN.
        M_t, MT_t = self._cg_transposes()
        # the operators themselves only where no transpose is used
        M_op = self.M if M_t is None else None
        MT_op = self.MT if MT_t is None else None
        x_ref = _rmatmul(y_filled, M_op, M_t)

        # Cells whose share of valid weight is too low, per row, to be masked
        # after the solve. Only rows with some, but not all, NaN samples need
        # it (all-NaN rows are NaN already; full rows stay untouched).
        low_valid = has_valid = None
        partial = row_has_data & nan_mask.any(dim=-1)
        if bool(partial.any()):
            psel = torch.nonzero(partial, as_tuple=False).reshape(-1)
            ones = torch.ones((1, y.shape[1]), device=self.device, dtype=self.dtype)
            total_w = _rmatmul(ones, M_op, M_t)                          # (1,K)
            valid_w = _rmatmul(valid[psel].to(self.dtype), M_op, M_t)    # (P,K)
            has_w = total_w > 0
            share = valid_w / torch.where(has_w, total_w, torch.ones_like(total_w))
            share_tol = 100 * torch.finfo(self.dtype).eps
            mvw = float(min_valid_weight)
            low = (share <= 0) | (share < mvw - share_tol)
            low = low & has_w
            low_valid = torch.zeros(B, x_ref.shape[1], dtype=torch.bool, device=self.device)
            low_valid[psel] = low
            # NaN samples carry no weight: the reference field is the mean of
            # the valid samples only, ``y @ M`` renormalised by the share of
            # valid weight (1 where every sample is valid, so rows without NaN
            # keep ``y @ M``). A cell without valid weight keeps 0.
            x_ref[psel] = x_ref[psel].div_(torch.where(share > 0, share, torch.ones_like(share)))
            # per batch row, a cell with some valid weight (for the
            # conservative correction below)
            has_valid = torch.ones(B, x_ref.shape[1], dtype=torch.bool, device=self.device)
            has_valid[psel] = share > 0

        if x0 is None:
            x0 = torch.zeros_like(x_ref)
        else:
            x0 = x0.to(self.device, dtype=self.dtype)

        hval = torch.full_like(x_ref, float("nan"))
        cg_residual_norms = torch.full((1, B), float("nan"), device=self.device, dtype=self.dtype)
        cg_niters = torch.tensor(0, device=self.device)
        n_clipped_low = n_clipped_high = None
        convergence = PSFConvergenceMonitor(tol, solve_tol, max_iter, max_outer)
        if conservative not in (False, True, "scale"):
            raise ValueError(
                f"conservative must be False, True or 'scale', got {conservative!r}."
            )
        if conservative == "scale" and clip is None:
            raise ValueError(
                "conservative='scale' scales the field towards a bound: it needs clip, "
                "e.g. clip=(0.0, None); use conservative=True without bounds."
            )
        if clip is not None and lam == 0 and self.K > self.N:
            # #182: without damping, the bounded fit of more cells than samples
            # has no unique solution; the active-set loop then stops at its
            # limits with cells pinned at the bounds, and the result depends
            # on the solver path.
            convergence.bounded_hint = (
                "The bounded fit (clip) ran with lam=0 and more cells than "
                "samples: without damping it has no unique solution, cells can "
                "stay pinned at the bounds, and the result depends on the solver "
                "path. A small damping (lam of 1e-3 to 1e-2) makes it converge.")
        if clip is not None:
            _clip_bounds(clip, y, valid)  # validate the argument even if no row has data
            if int(max_outer) < 1:
                raise ValueError(f"max_outer must be at least 1, got {max_outer!r}.")
            n_clipped_low = torch.zeros(B, dtype=torch.int64, device=self.device)
            n_clipped_high = torch.zeros(B, dtype=torch.int64, device=self.device)

        if bool(row_has_data.any()):
            sel = torch.nonzero(row_has_data, as_tuple=False).reshape(-1)
            # 1 for the samples that carry data, only if some row has NaN
            # samples (rows without any have a mask of ones: unchanged)
            mask_sel = valid[sel].to(self.dtype) if has_valid is not None else None
            pinv = self._jacobi(float(lam), mask_sel) if jacobi else None
            y_sel = y_filled[sel]
            x_ref_sel = x_ref[sel]
            x0_sel = x0[sel]

            if clip is None:
                delta, info = least_squares_cg(
                    M=M_op,
                    MT=MT_op,
                    y=y_sel,
                    x_ref=x_ref_sel,
                    x0=x0_sel,
                    max_iter=max_iter,
                    tol=solve_tol,
                    damp=float(lam),
                    verbose=self.verbose,
                    weight=self.cell_weight,
                    M_t=M_t,
                    MT_t=MT_t,
                    preconditioner=pinv,
                    mask=mask_sel,
                    diagnostics=True,
                )
                convergence.add(info, "fit", sel)
            else:
                # bounds on hval, per row (S,1), turned into bounds on delta (S,K)
                lo_sel, hi_sel = _clip_bounds(clip, y[sel], valid[sel])
                delta, info = bounded_least_squares_cg(
                    M=M_op,
                    MT=MT_op,
                    y=y_sel,
                    x_ref=x_ref_sel,
                    x0=x0_sel,
                    lower=lo_sel - x_ref_sel,
                    upper=hi_sel - x_ref_sel,
                    max_iter=max_iter,
                    tol=solve_tol,
                    damp=float(lam),
                    max_outer=max_outer,
                    verbose=self.verbose,
                    weight=self.cell_weight,
                    M_t=M_t,
                    MT_t=MT_t,
                    preconditioner=pinv,
                    mask=mask_sel,
                    diagnostics=True,
                )
                convergence.add(info, "bounded_fit", sel)
                held_lo, held_hi = info["at_lower"], info["at_upper"]

            hval[sel] = delta + x_ref_sel
            cg_residual_norms = info["residual_norms"]  # (iters+1, len(sel)) -- valid rows only
            cg_niters = info["niters"]

            if conservative:
                # Single scalar equality constraint sum_k(hval_k) == F_target, with
                # F_target chosen so the constraint is equivalent to conserving
                # sum(val*area) (HEALPix cells being equal-area, this reduces to
                # matching the area-weighted input mean -- see resample() docstring).
                # NaN samples are excluded from both the numerator and the
                # area normalization -- otherwise a NaN sample's area would
                # still count towards "total area" while contributing 0 to
                # the weighted sum, silently biasing target_mean downward.
                #
                # Minimum-Dx-distortion correction from the KKT system of the
                # *constrained* weighted least-squares problem (constraint
                # appended to Eq. for delta, not a post-hoc projection of the
                # unconstrained delta): with c = 1_K and Dx = diag(cell_weight),
                # the correction direction is w = H^-1 (Dx^-1 c), NOT H^-1 c --
                # i.e. the extra CG solve below must use a Dx^-1-weighted
                # right-hand side, or the result satisfies the constraint but is
                # *not* the minimum-distortion correction the derivation claims.
                area = self.area
                valid_sel = valid[sel]                                                     # (S,N)
                area_b = area[None, :].expand(valid_sel.shape[0], -1)
                area_valid_sum = (area_b * valid_sel).sum(dim=-1, keepdim=True)             # (S,1)
                target_mean = (y_sel * area_b).sum(dim=-1, keepdim=True) / area_valid_sum   # (S,1)
                if mask_sel is None:
                    live_f = None
                    F_target = target_mean * self.K                                         # (S,1)
                else:
                    # the constraint is on the cells that are returned (those
                    # with enough valid weight): 1 there, 0 elsewhere, per row
                    live_f = (has_valid[sel] & ~low_valid[sel]).to(self.dtype)       # (S,K)
                    if self.uncomputable_out_cells is not None and self.uncomputable_out_cells.numel() > 0:
                        live_f[:, self.uncomputable_out_cells] = 0.0
                    F_target = target_mean * live_f.sum(dim=-1, keepdim=True)

                def _lsum(t: torch.Tensor) -> torch.Tensor:
                    # sum over the cells of the constraint, per row (S,1)
                    return t.sum(dim=-1, keepdim=True) if live_f is None else (t * live_f).sum(dim=-1, keepdim=True)

                def _Hmv(v: torch.Tensor) -> torch.Tensor:
                    return _rmatmul(_masked(_rmatmul(v, MT_op, MT_t), mask_sel), M_op, M_t) + float(lam) * v

                def _magnitude(values):
                    return values.abs().sum(dim=-1, keepdim=True) if live_f is None else (values.abs() * live_f).sum(dim=-1, keepdim=True)

                dxinv_c = (1.0 / self.cell_weight).unsqueeze(0)  # (1,K) = Dx^-1 @ 1_K
                if live_f is not None:
                    # the masked operator is one per row, and the cells that
                    # are not returned (among them those without valid weight,
                    # out of the range of H when lam = 0) are left out
                    dxinv_c = dxinv_c * live_f                                              # (S,K)
                if clip is None:
                    needs_correction = convergence.needs_constraint(_lsum(hval[sel]), F_target, _magnitude(hval[sel]))
                    w, correction_info = conjugate_gradient(
                        A_mv=_Hmv, b=dxinv_c, max_iter=max_iter, tol=solve_tol,
                        verbose=False, weight=self.cell_weight, diagnostics=True,
                    )                                                                      # (1,K)
                    convergence.add(correction_info, "conservation", sel, needs_correction)

                    mu = (F_target - _lsum(hval[sel])) / _lsum(w)                            # (S,1)
                    hval[sel] = hval[sel] + mu * w                                          # (S,K)
                else:
                    # Same correction, restricted to the cells the bounded fit
                    # left free (the held cells stay at their bound). Free
                    # cells the correction would take out of the box are held
                    # at the bound they cross and the correction is computed
                    # again, so the held set only grows: at most K rounds, in
                    # practice a few. With conservative="scale", only the rows
                    # that scaling cannot correct take this path.
                    base = hval[sel]
                    scaled = ok = None
                    if conservative == "scale":
                        scaled, ok = _scale_to_target(base, lo_sel, hi_sel, F_target, _lsum)
                    held_lo0, held_hi0 = held_lo, held_hi
                    for _ in range(0 if ok is not None and bool(ok.all()) else self.K + 1):
                        needs_correction = convergence.needs_constraint(_lsum(base), F_target, _magnitude(base))
                        free_f = (~(held_lo | held_hi)).to(self.dtype)

                        def _Hfree(v: torch.Tensor) -> torch.Tensor:
                            return free_f * _Hmv(free_f * v)

                        w, correction_info = conjugate_gradient(
                            A_mv=_Hfree, b=free_f * dxinv_c, max_iter=max_iter, tol=solve_tol,
                            verbose=False, weight=self.cell_weight, diagnostics=True,
                        )                                                                  # (S,K)
                        convergence.add(correction_info, "bounded_conservation", sel, needs_correction)
                        w_sum = _lsum(w)
                        gap = F_target - _lsum(base)
                        mu = torch.where(w_sum != 0, gap / torch.where(w_sum != 0, w_sum, 1.0), 0.0)
                        cand = base + mu * w
                        below = (free_f > 0) & (cand < lo_sel)
                        above = (free_f > 0) & (cand > hi_sel)
                        if not bool((below | above).any()):
                            break
                        held_lo = held_lo | below
                        held_hi = held_hi | above
                        base = torch.where(below, lo_sel, torch.where(above, hi_sel, base))
                    if ok is None:
                        hval[sel] = cand
                    elif bool(ok.all()):
                        hval[sel] = scaled
                    else:
                        hval[sel] = torch.where(ok, scaled, cand)
                        # the scaled rows keep the held cells of the bounded fit
                        held_lo = torch.where(ok, held_lo0, held_lo)
                        held_hi = torch.where(ok, held_hi0, held_hi)

                convergence.constraint(_lsum(hval[sel]), F_target, _magnitude(hval[sel]), sel)

            if clip is not None:
                # remove the rounding of x_ref + (bound - x_ref)
                hval[sel] = torch.minimum(torch.maximum(hval[sel], lo_sel), hi_sel)
                n_clipped_low = torch.zeros(B, dtype=torch.int64, device=self.device)
                n_clipped_high = torch.zeros(B, dtype=torch.int64, device=self.device)
                if self.uncomputable_out_cells is not None and self.uncomputable_out_cells.numel() > 0:
                    held_lo[:, self.uncomputable_out_cells] = False
                    held_hi[:, self.uncomputable_out_cells] = False
                if low_valid is not None:
                    held_lo = held_lo & ~low_valid[sel]
                    held_hi = held_hi & ~low_valid[sel]
                n_clipped_low[sel] = held_lo.sum(dim=-1)
                n_clipped_high[sel] = held_hi.sum(dim=-1)

            convergence.field(hval[sel], sel)

        convergence.warn()

        if low_valid is not None:
            hval[low_valid] = float("nan")

        # Force nan for output cells flagged as uncomputable at construction
        # time (out_cell_ids-requested cells with too little real kernel
        # support -- see fill_missing_out_cells in __init__). Applied last,
        # after the CG solve and any conservative correction: those cells'
        # CG-produced values (if any) are not meaningful regardless of what
        # the solve happened to converge to, and applying this before the
        # conservative correction would let a handful of nan cells poison
        # every other cell's correction via hval[sel].sum(). Note this means
        # conservative=True's global constraint is still computed *including*
        # these cells' (pre-nan) contribution -- a known, minor interaction
        # this flag doesn't attempt to fully resolve (a batch with NaN samples
        # does leave them out of the constraint, see the correction above).
        if self.uncomputable_out_cells is not None and self.uncomputable_out_cells.numel() > 0:
            hval[:, self.uncomputable_out_cells] = float("nan")

        coverage = None
        if return_coverage:
            # Reuse the existing reference operator: no neighbour reconstruction.
            total = _rmatmul(torch.ones((1, self.N), device=self.device, dtype=self.dtype), M_op, M_t)
            valid_weights = _rmatmul(valid.to(self.dtype), M_op, M_t)
            coverage = torch.where(total > 0, valid_weights / torch.where(total > 0, total, 1.), 0.)

        if val is not None and val.ndim == 1:
            hval = hval[0]
            if coverage is not None:
                coverage = coverage[0]
            if n_clipped_low is not None:
                n_clipped_low, n_clipped_high = n_clipped_low[0], n_clipped_high[0]

        cell_ids = self.cell_ids

        if not isinstance(val, torch.Tensor):
            if coverage is not None:
                coverage = coverage.cpu().numpy()
            hval= hval.cpu().numpy()
            cell_ids = cell_ids.cpu().numpy()
            cg_residual_norms = cg_residual_norms.cpu().numpy()
            cg_niters = cg_niters.cpu().numpy()
            if n_clipped_low is not None:
                n_clipped_low = n_clipped_low.cpu().numpy()
                n_clipped_high = n_clipped_high.cpu().numpy()

        return ResampleResults(
            cell_data=hval,
            cell_ids=cell_ids,
            cg_residual_norms=cg_residual_norms,
            cg_niters=cg_niters,
            n_clipped_low=n_clipped_low,
            n_clipped_high=n_clipped_high,
            valid_weight_fraction=coverage,
        )

    @torch.no_grad()
    def resample_subset(self, val: T_Array, out_cell_ids, **resample_kwargs) -> ResampleResults[T_Array]:
        """Solve the complete local PSF domain, then return requested cells.

        Build this operator **without constructor out_cell_ids**, using samples
        from the tile and a sufficiently wide halo. Unlike restricting the
        constructor's unknowns, this keeps halo cells in the forward model and
        normalizations. All solver options are forwarded to ``resample``;
        no default is changed. Initial guesses must have this operator's K cells.

        ``out_cell_ids`` must be a unique 1-D sequence of valid integer IDs in
        this operator's level/indexing scheme. Results preserve the requested
        order and input NumPy/Torch type; dtype, device and batch shape follow
        ``resample``. IDs absent
        from the solved domain have NaN data and zero coverage; no fallback is
        performed. The operator and its cached matrices are not modified.

        CG histories and clipping counts describe the **complete solve domain**
        (``self.cell_ids``), including halo cells. Coverage is cropped with data.
        Likewise conservative=True constrains the complete solve, not the crop:
        independent tiles are not guaranteed globally conservative or identical
        to a global inversion. Validate halo size and preserve source area weights
        when filtering a grid; recomputing automatic areas on a subset can change
        the problem. A large input halo alone cannot fix constructor restriction.
        """
        if self.out_cell_ids is not None:
            raise ValueError("Build the PSF solve domain without constructor out_cell_ids before resample_subset")
        try:
            requested = torch.as_tensor(out_cell_ids, device=self.device)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("out_cell_ids must be a 1-D sequence of integer HEALPix IDs") from exc
        if requested.ndim != 1 or (requested.numel() and (
                requested.is_floating_point() or requested.is_complex() or requested.dtype == torch.bool)):
            raise ValueError("out_cell_ids must be a 1-D sequence of integer HEALPix IDs")
        requested = requested.to(dtype=torch.long).clone()
        if bool(((requested < 0) | (requested >= 12 * 4 ** self.level)).any()):
            raise ValueError("out_cell_ids contains an ID outside the operator's HEALPix level")
        if requested.unique().numel() != requested.numel():
            raise ValueError("out_cell_ids must not contain duplicate IDs")

        result = self.resample(val, **resample_kwargs)
        sorted_ids, order = torch.sort(self.cell_ids)
        positions = torch.searchsorted(sorted_ids, requested)
        found = positions < self.K
        if self.K:
            safe = positions.clamp(max=self.K - 1)
            found &= sorted_ids[safe] == requested
            indices = order[safe[found]]
        else:
            indices = requested[:0]

        def crop(array, fill):
            if array is None:
                return None
            shape = (*array.shape[:-1], requested.numel())
            if isinstance(array, torch.Tensor):
                selected = torch.full(shape, fill, device=array.device, dtype=array.dtype)
                selected[..., found] = array[..., indices]
            else:
                selected = np.full(shape, fill, dtype=array.dtype)
                selected[..., found.cpu().numpy()] = array[..., indices.cpu().numpy()]
            return selected

        return replace(
            result,
            cell_ids=requested if isinstance(val, torch.Tensor) else requested.cpu().numpy(),
            cell_data=crop(result.cell_data, float("nan")),
            valid_weight_fraction=crop(result.valid_weight_fraction, 0.),
            sample_count=crop(result.sample_count, 0),
        )

    # ------------------------------------------------------------------
    # Tangent vectors
    # ------------------------------------------------------------------

    def _cell_frames(self, cell_ids: torch.Tensor) -> torch.Tensor:
        """East, north and outward normal at the centres of ``cell_ids``,
        ``(3, 3, K)`` float64 (frame vector, Cartesian component, cell)."""
        ids = cell_ids.detach().cpu().numpy().astype(np.uint64)
        scheme = healpix_geo.nested if self.nest else healpix_geo.ring
        lon, lat = scheme.healpix_to_lonlat(ids, self.level, ellipsoid=self.ellipsoid)
        return _tangent_frames(
            torch.deg2rad(torch.as_tensor(np.asarray(lon, dtype=np.float64), device=self.device)),
            torch.deg2rad(torch.as_tensor(np.asarray(lat, dtype=np.float64), device=self.device)),
        )

    @torch.no_grad()
    @damping_alias
    def resample_vector(
        self,
        u: T_Array,
        v: T_Array,
        *,
        clip=None,
        conservative: bool = False,
        x0: Optional[torch.Tensor] = None,
        lam_div: float = 0.0,
        lam_curl: float = 0.0,
        divcurl=None,
        **resample_kwargs,
    ) -> VectorResampleResults[T_Array]:
        """Resample a tangent vector field given by its east and north components.

        Two components resampled as two scalars are wrong wherever the local
        east/north frame turns between a sample and the cell it informs: the
        error grows as ``sin(lat) * dlon`` and has no limit at the poles. Here
        the vector is resampled as a vector:

        1. **Embed.** With ``E = [e_east, e_north]`` (3 x 2) at each sample,
           the samples become the three Cartesian components
           ``c_i = E_i (u_i, v_i)``. Each component is a true scalar on the
           sphere, independent of any local frame.
        2. **Solve** the three components with the scalar fit of
           ``resample`` (same operator, same ``lam``, same weighted
           Conjugate Gradient), as ``3 * B`` rows of one call.
        3. **Project** at each cell centre: ``(u_j, v_j) = E_j^T h_j``. The
           part of ``h_j`` along the outward normal ``n_j`` is not part of a
           tangent field; it is returned as ``radial``.

        On WGS84 the frames use the geodetic latitude, at the samples and at
        the cell centres (the normal of the ellipsoid), with the same
        Cartesian embedding as the operator's distances. A sample exactly at
        a pole takes the frame of its own longitude, the convention of
        lon/lat grids; HEALPix has no cell centre at a pole.

        The fit is equivariant under a rotation of the field, up to the
        solver tolerance: the three component rows are solved in one batch,
        with the stopping rule of ``conjugate_gradient``.

        Args:
            u, v: eastward and northward components, ``(B, N)`` or ``(N,)``,
                same shape. A sample where either component is NaN is
                missing for both: the three Cartesian rows share one mask,
                and ``resample``'s NaN handling (``min_valid_weight``)
                then masks the same cells in ``u``, ``v`` and ``radial``.
            clip: not supported (must be ``None``). Box bounds on components
                depend on the frame; bound the speed afterwards if needed,
                ``n_speed_above_input`` counts the cells concerned. It can
                be nonzero near the edges of the sample domain even for a
                smooth field: those cells are extrapolated, and its margin
                covers rounding, not fit error.
            conservative: not supported (must be ``False``). A per-component
                integral is not conserved by the projection on the tangent
                plane.
            x0: optional initial guess for the deltas of the three Cartesian
                components around their reference field, ``(B, 3, K)``.
            lam_div, lam_curl: optional weights of a penalty on the
                divergence and the curl of the result (#149), ``0`` (off)
                by default. The fit then minimises, besides the data misfit
                and ``lam`` times the damping,
                ``lam_div |s div h|^2 + lam_curl |s curl h|^2``, with ``s``
                the angular size of a cell (so the weights are
                dimensionless, like ``lam``) and the same cell weights as
                the damping. The whole field is penalised, not only what the
                fit adds to the kernel average. Cells with a neighbour
                outside the solved cells, or masked in that field (NaN
                samples, ``min_valid_weight``), carry no penalty. With a penalty,
                only ``lam``, ``max_iter``, ``tol`` and ``min_valid_weight``
                are accepted, and the subset form is not available.
            divcurl: the divergence and curl matrices for the penalty, a pair
                ``(D, C)`` of torch sparse ``(K, 2K)`` matrices acting on
                ``(u, v)`` (all ``u``, then all ``v``) at the cells of the
                operator, in ``op.cell_ids`` order, per radian (unit
                sphere). ``None``: taken from healpix-analyse's
                ``HealPixDivCurl.sparse_matrix()``, proposed in
                healpix-analyse#158 (an ``ImportError`` says so if the
                installed version has no such method).
            **resample_kwargs: ``lam`` (or ``damping``), ``max_iter``,
                ``tol``, ``jacobi``, ``min_valid_weight``,
                ``return_coverage``, ``precision_aware``, ``max_outer``:
                as in ``resample``.

        Warnings from ``resample`` (``UnderdeterminedPSFWarning``,
        ``PSFConvergenceWarning``) apply; the batch rows they name are the
        ``3 * B`` component rows (``3 b`` to ``3 b + 2`` for field ``b``).

        Returns:
            :class:`~healpix_resample.base.VectorResampleResults`
        """
        if clip is not None:
            raise ValueError(
                "resample_vector does not support clip: box bounds on vector "
                "components depend on the local frame. Use "
                "n_speed_above_input to find cells above the input speed."
            )
        if conservative:
            raise ValueError(
                "resample_vector does not support conservative=True: the "
                "projection on the tangent plane does not keep a component integral."
            )
        out_cell_ids = resample_kwargs.pop("_out_cell_ids", None)
        numpy_in = not isinstance(u, torch.Tensor)
        ut = torch.as_tensor(u).to(self.device, dtype=torch.float64)
        vt = torch.as_tensor(v).to(self.device, dtype=torch.float64)
        if ut.shape != vt.shape:
            raise ValueError(f"u and v must have the same shape, got {tuple(ut.shape)} and {tuple(vt.shape)}")
        squeeze = ut.ndim == 1
        if squeeze:
            ut, vt = ut[None], vt[None]
        if ut.ndim != 2 or ut.shape[1] != self.N:
            raise ValueError(f"u and v must have shape (B, {self.N}) or ({self.N},), got {tuple(ut.shape)}")
        B = ut.shape[0]

        # joined mask: a sample is missing for both components
        valid = torch.isfinite(ut) & torch.isfinite(vt)
        frames_s = _tangent_frames(*self._sample_lonlat_rad)                      # (3, 3, N)
        c = ut[:, None, :] * frames_s[0][None] + vt[:, None, :] * frames_s[1][None]  # (B, 3, N)
        c = torch.where(valid[:, None, :], c, torch.full_like(c, float("nan")))
        rows = c.reshape(3 * B, self.N).to(self.dtype)

        if x0 is not None:
            x0 = torch.as_tensor(x0).to(self.device, dtype=self.dtype).reshape(3 * B, -1)
        for name, lam_x in (("lam_div", lam_div), ("lam_curl", lam_curl)):
            if not (math.isfinite(float(lam_x)) and float(lam_x) >= 0):   # NaN fails both
                raise ValueError(f"lam_div and lam_curl must be finite numbers >= 0, got {name}={lam_x!r}")
        penalised = float(lam_div) != 0 or float(lam_curl) != 0
        if not penalised and divcurl is not None:
            raise ValueError("divcurl is used only with lam_div > 0 or lam_curl > 0")
        kwargs = dict(resample_kwargs, x0=x0)
        if penalised:
            if out_cell_ids is not None:
                raise NotImplementedError(
                    "resample_vector_subset does not support lam_div / lam_curl yet")
            res = self._penalised_vector_fit(rows, B, float(lam_div), float(lam_curl), divcurl, **kwargs)
        elif out_cell_ids is None:
            res = self.resample(rows, **kwargs)
        else:
            res = self.resample_subset(rows, out_cell_ids, **kwargs)
        cell_ids = res.cell_ids
        K = cell_ids.shape[0]
        h = res.cell_data.reshape(B, 3, K).to(torch.float64)

        frames_c = self._cell_frames(cell_ids)                                     # (3, 3, K)
        u_out = (h * frames_c[0][None]).sum(dim=1)
        v_out = (h * frames_c[1][None]).sum(dim=1)
        radial = (h * frames_c[2][None]).sum(dim=1)

        speed_in = torch.where(valid, torch.hypot(ut, vt), torch.zeros_like(ut)).amax(dim=-1, keepdim=True)
        speed_out = torch.hypot(u_out, v_out)
        slack = 100 * torch.finfo(self.dtype).eps * speed_in
        above = torch.isfinite(speed_out) & (speed_out > speed_in + slack)
        n_above = above.sum(dim=-1)

        coverage = res.valid_weight_fraction
        if coverage is not None:
            coverage = coverage.reshape(B, 3, K)[:, 0]

        out_dtype = self.dtype
        u_out, v_out, radial = (a.to(out_dtype) for a in (u_out, v_out, radial))
        if squeeze:
            u_out, v_out, radial, n_above = u_out[0], v_out[0], radial[0], n_above[0]
            if coverage is not None:
                coverage = coverage[0]
        cg_residual_norms, cg_niters = res.cg_residual_norms, res.cg_niters
        if numpy_in:
            u_out, v_out, radial, n_above, cell_ids = (
                a.cpu().numpy() for a in (u_out, v_out, radial, n_above, cell_ids)
            )
            cg_residual_norms = cg_residual_norms.cpu().numpy()
            cg_niters = cg_niters.cpu().numpy()
            if coverage is not None:
                coverage = coverage.cpu().numpy()
        return VectorResampleResults(
            u=u_out, v=v_out, cell_ids=cell_ids, radial=radial,
            n_speed_above_input=n_above,
            cg_residual_norms=cg_residual_norms, cg_niters=cg_niters,
            valid_weight_fraction=coverage,
        )

    def _divcurl_penalty(self, lam_div: float, lam_curl: float, divcurl):
        """``(Q, Q_t, row_weight)`` of the penalty ``|Q (u, v)|^2_W``:
        the scaled divergence and curl rows of the interior cells,
        stacked (#149)."""
        K = self.K
        cell_ids = self.cell_ids
        if divcurl is None:
            divcurl = _healpix_analyse_divcurl(self, cell_ids)
        D, C = divcurl
        mats = []
        for name, m in (("divergence", D), ("curl", C)):
            m = m.to(self.device, dtype=torch.float64)
            if not m.is_sparse:
                m = m.to_sparse()
            m = m.coalesce()
            if tuple(m.shape) != (K, 2 * K):
                raise ValueError(f"the {name} matrix must have shape ({K}, {2 * K}), got {tuple(m.shape)}")
            mats.append(m)
        # cells with every neighbour among the solved cells, compared in the
        # NESTED scheme: healpix_geo.ring.neighbours returns NESTED ids
        ids = cell_ids.detach().cpu().numpy().astype(np.uint64)
        if not self.nest:
            ids = np.asarray(healpix_geo.ring.to_nested(ids, self.level)).astype(np.uint64)
        nb = np.asarray(healpix_geo.nested.neighbours(ids, self.level))
        interior = np.all((nb < 0) | np.isin(nb, ids.astype(np.int64)), axis=1)
        interior = torch.as_tensor(interior, device=self.device)
        cell = math.sqrt(4 * math.pi / (12 * 4 ** self.level))   # angular size of a cell
        parts, weights = [], []
        w = self.cell_weight.to(torch.float64) if self.cell_weight is not None else torch.ones(K, dtype=torch.float64, device=self.device)
        for lam_x, m in ((lam_div, mats[0]), (lam_curl, mats[1])):
            if lam_x == 0:
                continue
            r, c = m.indices()
            keep = interior[r]
            parts.append((r[keep], c[keep], m.values()[keep] * (cell * math.sqrt(lam_x))))
            weights.append(w)
        rows = torch.cat([p[0] + i * K for i, p in enumerate(parts)])
        cols = torch.cat([p[1] for p in parts])
        vals = torch.cat([p[2] for p in parts])
        Q = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals,
                                    size=(K * len(parts), 2 * K)).coalesce().to_sparse_csr()
        Q_t = torch.sparse_coo_tensor(torch.stack([cols, rows]), vals,
                                      size=(2 * K, K * len(parts))).coalesce().to_sparse_csr()
        return Q, Q_t, torch.cat(weights), interior

    _PENALISED_KWARGS = ("lam", "max_iter", "tol", "min_valid_weight")

    def _penalised_vector_fit(self, rows, B: int, lam_div: float, lam_curl: float, divcurl,
                              *, x0=None, **kwargs):
        """The fit of the three Cartesian components of ``B`` fields with the
        divergence / curl penalty (#149). The penalty couples the three
        components of a field, so each field is one Conjugate Gradient row of
        length ``3 K`` (in the Dx inner product, repeated per component).
        ``lam``, ``max_iter``, ``tol`` and ``min_valid_weight`` default to
        ``resample``'s defaults (read from its signature), and ``tol`` gets
        the same precision-aware floor as ``resample``'s default."""
        unsupported = set(kwargs) - set(self._PENALISED_KWARGS)
        if unsupported:
            raise ValueError(
                "with lam_div / lam_curl, resample_vector accepts only lam, max_iter, tol "
                f"and min_valid_weight; got {sorted(unsupported)}")
        opts = dict(_resample_defaults(), **kwargs)
        lam, max_iter, tol, min_valid_weight = (opts[k] for k in self._PENALISED_KWARGS)
        if (isinstance(min_valid_weight, bool) or not isinstance(min_valid_weight, numbers.Real)
                or not 0.0 <= float(min_valid_weight) <= 1.0):
            raise ValueError(f"min_valid_weight must be a number in [0, 1], got {min_valid_weight!r}.")
        solve_tol = tol
        if opts["precision_aware"]:
            if (isinstance(tol, bool) or not isinstance(tol, numbers.Real)
                    or not math.isfinite(float(tol)) or tol < 0):
                raise ValueError("precision-aware tolerance must be finite and nonnegative")
            solve_tol = max(float(tol), 10 * torch.finfo(self.dtype).eps)
        K, N = self.K, self.N
        Q, Q_t, qw, _ = self._divcurl_penalty(lam_div, lam_curl, divcurl)
        frames = self._cell_frames(self.cell_ids)[:2]                     # (2, 3, K): east, north
        w = (self.cell_weight if self.cell_weight is not None
             else torch.ones(K, dtype=self.dtype, device=self.device)).to(torch.float64)
        w3 = w.repeat(3)

        def to_uv(h):                       # (B, 3K) -> (B, 2K)
            h = h.reshape(-1, 3, K)
            return torch.cat([(h * frames[0]).sum(1), (h * frames[1]).sum(1)], dim=1)

        def from_uv(g):                     # adjoint of to_uv (Euclidean): (B, 2K) -> (B, 3K)
            gu, gv = g[:, :K], g[:, K:]
            return (gu[:, None, :] * frames[0] + gv[:, None, :] * frames[1]).reshape(-1, 3 * K)


        def penalty(h):                     # Dx^-1 P^T Q^T W Q P h
            q = (Q @ to_uv(h).T).T * row_w
            return from_uv((Q_t @ q.T).T) / w3

        y = rows.to(torch.float64)
        valid = torch.isfinite(y)
        y0 = torch.where(valid, y, torch.zeros_like(y))
        M_t, MT_t = self._cg_transposes()
        M_op = self.M if M_t is None else None
        MT_op = self.MT if MT_t is None else None
        dt = self.dtype

        def M_(v):
            return _rmatmul(v.to(dt), M_op, M_t).to(torch.float64)

        def MT_(v):
            return _rmatmul(v.to(dt), MT_op, MT_t).to(torch.float64)

        x_ref = M_(y0)                                                    # (3B, K)
        mask = valid.to(torch.float64)
        total = M_(torch.ones((1, N), dtype=torch.float64, device=self.device))
        share = M_(mask) / torch.where(total > 0, total, torch.ones_like(total))
        x_ref = x_ref / torch.where(share > 0, share, torch.ones_like(share))
        low = (share <= 0) | (share < float(min_valid_weight) - 100 * torch.finfo(dt).eps)
        low = low & (total > 0)
        # A masked cell is outside the domain of its field: no penalty on a
        # cell whose stencil reaches one (per field; the three component rows
        # share one mask).
        out = (low | ~valid.any(dim=1, keepdim=True)).reshape(B, 3, K)[:, 0].to(torch.float64)
        Q_abs = torch.sparse_csr_tensor(Q.crow_indices(), Q.col_indices(), Q.values().abs(), size=Q.shape)
        reach = (Q_abs @ torch.cat([out, out], dim=1).T).T > 0          # (B, rows)
        row_w = torch.where(reach, torch.zeros_like(reach, dtype=torch.float64), qw[None, :])

        def A_mv(d):                        # d: (B, 3K)
            r = d.reshape(-1, K)
            fit = M_(MT_(r) * mask).reshape(-1, 3 * K)
            return fit + lam * d + penalty(d)

        xr = x_ref.reshape(-1, 3 * K)
        b = M_((y0 - MT_(x_ref)) * mask).reshape(-1, 3 * K) - penalty(xr)
        x0 = None if x0 is None else x0.to(torch.float64).reshape(-1, 3 * K)
        delta, info = conjugate_gradient(A_mv, b, x0=x0, max_iter=max_iter, tol=solve_tol,
                                         verbose=self.verbose, weight=w3)
        h = (xr + delta).reshape(-1, K)
        h = torch.where(low, torch.full_like(h, float("nan")), h)
        h = torch.where(valid.any(dim=1, keepdim=True), h, torch.full_like(h, float("nan")))
        r = b - A_mv(delta)
        rel = torch.sqrt((r * r) @ w3) / torch.sqrt((b * b) @ w3).clamp_min(torch.finfo(torch.float64).tiny)
        bad = torch.nonzero(rel > 10 * solve_tol).reshape(-1).tolist()
        if bad:
            warnings.warn(
                f"penalised vector fit: fields {bad} did not reach tol={solve_tol} in "
                f"{int(info['niters'])} iterations (relative residual {float(rel.max()):.2e})",
                PSFConvergenceWarning, stacklevel=3)
        from types import SimpleNamespace
        return SimpleNamespace(cell_data=h.to(dt), cell_ids=self.cell_ids, valid_weight_fraction=None,
                               cg_residual_norms=info["residual_norms"], cg_niters=info["niters"])

    @torch.no_grad()
    def resample_vector_subset(self, u: T_Array, v: T_Array, out_cell_ids, **kwargs) -> VectorResampleResults[T_Array]:
        """:meth:`resample_vector` on the complete local solve domain, then
        the requested cells, as :meth:`resample_subset` does for scalars
        (same requirements on the operator and on ``out_cell_ids``). Cells
        absent from the solved domain are NaN in ``u``, ``v`` and ``radial``."""
        return self.resample_vector(u, v, _out_cell_ids=out_cell_ids, **kwargs)


def _resample_defaults() -> Dict[str, Any]:
    """Defaults of ``PSFResampler.resample``, so that the penalised vector fit
    (#149) cannot drift from them."""
    import inspect
    return {name: p.default for name, p in inspect.signature(PSFResampler.resample).parameters.items()
            if p.default is not inspect.Parameter.empty}


def _healpix_analyse_divcurl(op: "PSFResampler", cell_ids: torch.Tensor):
    """Divergence and curl matrices from healpix-analyse (healpix-analyse#158),
    per radian, acting on ``(u, v)`` with all ``u`` then all ``v``."""
    try:
        from healpix_analyse import HealPixDivCurl
    except ImportError as exc:
        raise ImportError(
            "lam_div / lam_curl need healpix-analyse for the divergence and curl "
            "matrices; install it or pass divcurl=(D, C)") from exc
    if not hasattr(HealPixDivCurl, "sparse_matrix"):
        raise ImportError(
            "lam_div / lam_curl need HealPixDivCurl.sparse_matrix() (healpix-analyse#158), "
            "which the installed healpix-analyse does not have; pass divcurl=(D, C) meanwhile")
    if not op.nest:
        raise ValueError("the healpix-analyse divergence and curl need NESTED cell ids (nest=True)")
    dc = HealPixDivCurl(op.level, cell_ids=cell_ids.detach().cpu().numpy(), ellipsoid=op.ellipsoid,
                        radius_m=1.0, dtype=torch.float64, device=op.device)
    return dc.sparse_matrix()


def _tangent_frames(lon_rad: torch.Tensor, lat_rad: torch.Tensor) -> torch.Tensor:
    """East, north and outward normal, ``(3, 3, n)`` (frame vector, Cartesian
    component, point), for longitudes and latitudes in radians. With the
    geodetic latitude the normal is the normal of the ellipsoid, and the same
    as the operator's embedding (``knn._lonlat_to_xyz``)."""
    sl, cl = torch.sin(lon_rad), torch.cos(lon_rad)
    sp, cp = torch.sin(lat_rad), torch.cos(lat_rad)
    east = torch.stack([-sl, cl, torch.zeros_like(sl)])
    north = torch.stack([-sp * cl, -sp * sl, cp])
    normal = torch.stack([cp * cl, cp * sl, sp])
    return torch.stack([east, north, normal])
  
