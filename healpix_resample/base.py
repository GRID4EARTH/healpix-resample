from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, Optional, TypeVar

import numpy as np
import torch


T_Array = TypeVar("T_Array", np.ndarray, torch.Tensor)


def estimate_pixel_area(
    lon_deg,
    lat_deg,
    radius: float = 6371000.0,
    min_points_per_ring: float = 3.0,
) -> Optional[np.ndarray]:
    """Estimate each sample's pixel area from shared-latitude "ring" structure.

    Many native lon/lat grids -- regular lat/lon grids, and reduced Gaussian
    grids such as ECMWF's N-grids (see the ERA5 tutorial) -- have samples that
    share *exact* latitude values, with the number of longitude points per
    ring possibly varying (e.g. shrinking towards the poles). When that
    structure is present, each sample's cell area can be computed exactly as
    a spherical zone: the latitudinal width from the midpoints with
    neighbouring rings, times the longitudinal width implied by how many
    samples share that ring.

    This does **not** detect grids that are regular in a different projection
    (e.g. a UTM pixel grid): after reprojection to lon/lat, such grids
    generally have no two samples sharing an exact latitude, so no ring
    structure is found.

    Parameters
    ----------
    lon_deg, lat_deg : array-like, shape (N,)
        Sample coordinates in degrees.
    radius : float
        Sphere radius; the returned area is in the same squared units
        (default: metres, giving an area in m^2).
    min_points_per_ring : float
        Minimum *average* number of samples per unique latitude value for the
        ring structure to be considered genuine rather than incidental
        (default 3 -- comfortably above 1, which would just mean every
        sample has a numerically-unique latitude).

    Returns
    -------
    numpy.ndarray, shape (N,), or None
        Per-sample area estimate, or ``None`` if no ring structure was
        detected -- callers should then fall back to a uniform weight.
    """
    lat = np.asarray(lat_deg, dtype=np.float64).reshape(-1)
    lon = np.asarray(lon_deg, dtype=np.float64).reshape(-1) % 360.0
    N = lat.size
    if N == 0:
        return None

    lat_u, lat_inv, lat_counts = np.unique(lat, return_inverse=True, return_counts=True)
    if lat_u.size == 0 or N / lat_u.size < min_points_per_ring:
        return None

    n_lon_per_point = lat_counts[lat_inv]
    dlon_rad = 2.0 * np.pi / n_lon_per_point

    J = lat_u.size
    bounds = np.empty(J + 1)
    bounds[0], bounds[-1] = -90.0, 90.0
    bounds[1:-1] = (lat_u[:-1] + lat_u[1:]) / 2.0
    sin_bounds = np.sin(np.radians(bounds))
    dsin = (sin_bounds[1:] - sin_bounds[:-1])[lat_inv]

    return (radius ** 2) * dsin * dlon_rad


@dataclass(frozen=True)
class ResampleResults(Generic[T_Array]):
    """Proxy to resampling results.

    Attributes
    ----------
    cell_data : numpy.ndarray or torch.Tensor
        Data values resampled on HEALPix cells
    cell_ids : numpy.ndarray or torch.Tensor
        HEALPix cell ids.
    cg_residual_norms : numpy.ndarray or torch.Tensor or None
        Conjugate gradient residual norms (if any).
    cg_niters : numpy.ndarray or torch.Tensor or None
        Conjugate gradient number of iterations (if any).
    n_clipped_low : numpy.ndarray or torch.Tensor or None
        PSF: cells held at the lower bound in the full solve domain (including
        the halo with resample_subset). Clough-Tocher: values strictly
        below the lower bound before output clipping. Per batch row;
        ``None`` when clipping is disabled.
    valid_weight_fraction : numpy.ndarray or torch.Tensor or None
        Optional PSF valid operator-weight fraction, same shape as cell_data.
        Zero denotes no geometric support or no valid observations. This is
        coverage, not a confidence probability or statistical uncertainty.
    sample_count : numpy.ndarray or torch.Tensor or None
        Geometric observations per cell, shape (K,), integer; includes NaN
        values and is shared across batch rows. Currently returned by GroupBy.
    n_clipped_high : numpy.ndarray or torch.Tensor or None
        PSF: cells held at the upper bound in the full solve domain (including
        the halo with resample_subset). Clough-Tocher: values strictly
        above the upper bound before output clipping. Per batch row;
        ``None`` when clipping is disabled.
    quality : numpy.ndarray or torch.Tensor or None
        Per-cell quality bits (uint8), same shape as cell_data. Currently
        returned by ScanResampler (see its ``QUALITY_*`` constants).
    residual : numpy.ndarray or torch.Tensor or None
        Per-cell fit residual, same shape as cell_data. Currently returned
        by ScanResampler: rms of map minus samples over the weighted samples
        located in the cell, NaN when there is none.

    """
    cell_data: T_Array
    cell_ids: T_Array
    cg_residual_norms: T_Array | None = None
    cg_niters: T_Array | None = None
    n_clipped_low: T_Array | None = None
    n_clipped_high: T_Array | None = None

    sample_count: T_Array | None = field(default=None, kw_only=True)

    valid_weight_fraction: T_Array | None = field(default=None, kw_only=True)

    quality: T_Array | None = field(default=None, kw_only=True)

    residual: T_Array | None = field(default=None, kw_only=True)

@dataclass(frozen=True)
class VectorResampleResults(Generic[T_Array]):
    """Results of :meth:`~healpix_resample.PSFResampler.resample_vector`.

    Attributes
    ----------
    u : numpy.ndarray or torch.Tensor
        Eastward component on the HEALPix cells, ``(B, K)`` or ``(K,)``, in
        the local frame of each cell (geodetic east on WGS84).
    v : numpy.ndarray or torch.Tensor
        Northward component, same shape and frame as ``u``.
    cell_ids : numpy.ndarray or torch.Tensor
        HEALPix cell ids, ``(K,)``.
    radial : numpy.ndarray or torch.Tensor
        Component of the fitted Cartesian vector along the outward normal of
        each cell, same shape as ``u``. The tangent field has none; it is the
        part of the fit that the projection on the tangent plane discards.
        Small compared with the speed where the samples constrain the cell.
    n_speed_above_input : numpy.ndarray or torch.Tensor
        Per batch row, number of returned cells whose speed exceeds the
        largest speed among the valid input samples (beyond rounding):
        the vector counterpart of ``n_clipped_high``, a count, not a clip.
        The margin covers rounding, not fit error: near the edges of the
        sample domain, where cells are extrapolated, the count can be
        nonzero even for a smooth field.
    cg_residual_norms : numpy.ndarray or torch.Tensor or None
        As in :class:`ResampleResults`, for the ``3 * B`` component rows of
        the solve (rows ``3 b``, ``3 b + 1``, ``3 b + 2`` are the x, y, z
        components of field ``b``), restricted to rows with valid samples.
    cg_niters : numpy.ndarray or torch.Tensor or None
        As in :class:`ResampleResults`, for the same solve.
    valid_weight_fraction : numpy.ndarray or torch.Tensor or None
        As in :class:`ResampleResults`, one per field (the three components
        share the sample mask).
    """
    u: T_Array
    v: T_Array
    cell_ids: T_Array
    radial: T_Array
    n_speed_above_input: T_Array
    cg_residual_norms: T_Array | None = None
    cg_niters: T_Array | None = None
    valid_weight_fraction: T_Array | None = field(default=None, kw_only=True)
