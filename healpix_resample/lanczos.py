"""
lanczos.py

Lanczos-a interpolation of a regular raster at HEALPix cell centres.

The source is a regular grid of pixels: a tile in a projected CRS (a
Sentinel-2 or Landsat UTM tile, given by its affine transform and CRS, or a
:class:`~healpix_resample.UTMGrid`), or a regular lon/lat grid. Each HEALPix
cell centre is located in the source's own pixel coordinates (``pyproj`` for
a projected CRS) and takes the value of the separable Lanczos-a kernel there::

    L(t) = sinc(t) sinc(t / a)   for |t| < a,   0 otherwise
    value = sum_{k, l} wy_k wx_l f[row_k, col_l]

over the ``2a x 2a`` pixels around the centre, with each 1-D weight vector
``wx``, ``wy`` normalised to sum to one. The value is exact at pixel centres
(``L(0) = 1``, ``L(n) = 0`` for the other integers) and a constant field is
reproduced exactly. A linear field is reproduced to at most 2 % (a = 3;
3.2 % for a = 2) of its change over one pixel: the normalised Lanczos
weights have a small first moment, which bilinear interpolation does not.

Lanczos keeps the fine texture of the raster that bilinear interpolation
smooths away: bilinear multiplies a wave of period ``P`` pixels by a factor
that depends on where the cell falls between pixels (0.81 on average and
0.71 at worst for ``P = 4``), Lanczos-3 keeps it between 1.00 and 1.02.
On fields that are smooth at the pixel scale (wavelengths of tens of
pixels) the two are equally accurate. The price is a small overshoot next
to sharp edges (the kernel is signed); see ``clip``.

The operator is a sparse ``(N, K)`` matrix with ``(2a)^2`` entries per
cell, built once, so :meth:`LanczosResampler.resample` is one sparse matmul,
on CPU or GPU, as for the other resamplers.

``pyproj`` is only needed for a source in a projected CRS
(``pip install healpix-resample[utm]``).
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import healpix_geo
import numpy as np
import torch

from healpix_resample._bounds import _clip_bounds
from healpix_resample.base import ResampleResults, T_Array

_EARTH_RADIUS = 6371000.0


def lanczos_kernel(t, a: int = 3):
    """Lanczos-a kernel ``sinc(t) sinc(t / a)`` for ``|t| < a``, 0 elsewhere
    (normalised sinc, ``sinc(0) = 1``). Accepts NumPy arrays or tensors."""
    if isinstance(t, torch.Tensor):
        return torch.where(t.abs() < a, torch.sinc(t) * torch.sinc(t / a), torch.zeros_like(t))
    t = np.asarray(t, dtype=np.float64)
    return np.where(np.abs(t) < a, np.sinc(t) * np.sinc(t / a), 0.0)


def _pyproj():
    try:
        import pyproj
    except ImportError as exc:  # pragma: no cover - exercised only without pyproj
        raise ImportError(
            "LanczosResampler needs the optional dependency `pyproj` for a source "
            "in a projected CRS (pip install healpix-resample[utm], or `pyproj` "
            "from conda-forge in a conda/pixi environment)."
        ) from exc
    return pyproj


def _to_numpy(a) -> np.ndarray:
    if isinstance(a, torch.Tensor):
        return a.detach().cpu().numpy()
    return np.asarray(a)


def _affine_coefficients(transform) -> Tuple[float, ...]:
    """``(a, b, c, d, e, f)`` of an affine transform in rasterio / affine
    order: ``x = a col + b row + c``, ``y = d col + e row + f``, at the
    *corner* of pixel ``(row, col)``."""
    if all(hasattr(transform, k) for k in "abcdef"):
        coef = tuple(float(getattr(transform, k)) for k in "abcdef")
    else:
        flat = np.asarray(transform, dtype=np.float64).reshape(-1)
        if flat.size not in (6, 9):
            raise ValueError(
                "transform must be an affine.Affine or the 6 coefficients "
                "(a, b, c, d, e, f) in rasterio order"
            )
        coef = tuple(float(v) for v in flat[:6])
    if abs(coef[0] * coef[4] - coef[1] * coef[3]) == 0.0:
        raise ValueError("transform is singular")
    return coef


def _nested_to_ring(ids: np.ndarray, level: int, ellipsoid: str) -> np.ndarray:
    """Ring ids of nested cells (through their centres on ``healpix_geo``
    versions without ``nested.to_ring``)."""
    to_ring = getattr(healpix_geo.nested, "to_ring", None)
    if to_ring is not None:
        return np.asarray(to_ring(ids.astype(np.uint64), level)).astype(np.int64)
    lon, lat = healpix_geo.nested.healpix_to_lonlat(ids.astype(np.uint64), level, ellipsoid=ellipsoid)
    return np.asarray(healpix_geo.ring.lonlat_to_healpix(lon, lat, level, ellipsoid=ellipsoid)).astype(np.int64)


def _regular_axis(axis: np.ndarray, name: str) -> Tuple[float, float]:
    """First value and step of a regularly spaced 1-D axis."""
    if axis.size < 2:
        raise ValueError(f"the {name} axis needs at least 2 pixels")
    d = np.diff(axis)
    step = float((axis[-1] - axis[0]) / (axis.size - 1))
    if step == 0.0 or not np.allclose(d, step, rtol=1e-6, atol=1e-9 * abs(step)):
        raise ValueError(f"the {name} axis is not regularly spaced")
    return float(axis[0]), step


class LanczosResampler:
    """Separable Lanczos-a interpolation of a regular raster at HEALPix cell
    centres.

    The source geometry is given in one of three ways:

    - ``LanczosResampler(lon_deg, lat_deg, level)`` with the 1-D longitude and
      latitude axes of a regular lon/lat grid (no CRS, no ``pyproj``), or
      2-D per-pixel ``(H, W)`` longitudes and latitudes of a raster that is
      regular in ``crs`` (or in lon/lat when ``crs`` is None): the affine
      transform is fitted to them and checked;
    - ``LanczosResampler(level=level, transform=..., shape=(H, W), crs=...)``
      with the affine transform of the raster in rasterio order (an
      ``affine.Affine``, e.g. ``rasterio`` ``src.transform``, or its 6
      coefficients ``(a, b, c, d, e, f)``), for a Sentinel-2 tile for
      instance;
    - ``LanczosResampler.from_utm_grid(grid, level)`` with a
      :class:`~healpix_resample.UTMGrid`.

    Parameters
    ----------
    lon_deg, lat_deg : array-like, optional
        1-D axes (lengths ``W`` and ``H``) of a regular lon/lat grid, or 2-D
        ``(H, W)`` per-pixel coordinates in degrees (WGS84).
    level : int
        HEALPix level of the output.
    crs : optional
        CRS of the raster (EPSG code, string or ``pyproj.CRS``). ``None``:
        WGS84 longitude / latitude, the raster is regular in degrees.
        Needed, with ``transform``, for a projected raster.
    transform : optional
        Affine transform of the raster, an ``affine.Affine`` (rasterio
        ``src.transform``) or its 6 coefficients ``(a, b, c, d, e, f)``
        (pixel corner convention, as rasterio and GDAL): ``x = a col + b row + c``, ``y = d col + e row + f``.
        Rotated rasters are supported.
    shape : tuple of int, optional
        Raster shape ``(H, W)``, with ``transform``.
    a : int
        Lanczos order: the kernel spans ``2a`` pixels per axis. 3 (default)
        or 2 (sharper footprint, slightly more smoothing).
    out_cell_ids : array-like, optional
        Output cells (at ``level``, in the ``nest`` scheme). Default: every
        cell the kernel can fill, i.e. whose ``2a x 2a`` footprint lies
        inside the raster (with ``renormalize=True``: every cell whose
        centre lies inside the raster, pixel areas included).
    nest : bool
        Nested (default) or ring indexing.
    ellipsoid : str
        Ellipsoid of the HEALPix cell centres, passed to ``healpix_geo``.
        Their latitudes are converted to ``crs`` as WGS84 geodetic latitudes.
    renormalize : bool
        How missing pixels are handled (NaN values, or pixels outside the
        raster).

        - ``False`` (default): a cell whose ``2a x 2a`` footprint touches a
          NaN pixel or extends outside the raster is NaN. The other cells
          use the full kernel, so their values do not depend on the mask.
        - ``True``: the weights are renormalised over the valid pixels of the
          footprint; the cell is NaN when the valid weights sum to less than
          ``min_weight``. Fills the edges of the raster and the borders of
          masked areas, at the cost of a less accurate kernel there.
    min_weight : float
        With ``renormalize=True``: smallest sum of valid (normalised)
        weights accepted. ``0.5`` (default) extends the valid area by about
        half a pixel beyond the last valid pixel centre.
    device : str or torch.device, optional
        Default: ``"cuda"`` when available, else ``"cpu"``.
    dtype : torch.dtype
        dtype of the operator and of the results.
    verbose : bool
        Print a one-line construction summary.

    Attributes
    ----------
    shape : tuple of int
        Raster shape ``(H, W)``; ``N = H * W``.
    N, K : int
        Number of source pixels and of output cells.
    cell_ids : torch.Tensor
        Output cells, ``(K,)``.
    pixel_coords : numpy.ndarray
        ``(K, 2)`` fractional ``(col, row)`` of each cell centre in the
        raster, pixel centres at integers.
    complete : torch.Tensor
        Bool ``(K,)``: the footprint of the cell lies inside the raster.
    M : torch.Tensor
        Sparse CSR ``(N, K)`` operator, ``cell_data = values @ M``.

    The values given to :meth:`resample` are the raster rows in order (row 0
    first, as stored, i.e. as ``transform`` or the latitude axis given them),
    ``(H, W)`` or flattened in C order ``(N,)``, optionally with leading
    batch dimensions: ``(B, H, W)`` or ``(B, N)``.
    """

    def __init__(
        self,
        lon_deg: Optional[T_Array] = None,
        lat_deg: Optional[T_Array] = None,
        level: Optional[int] = None,
        *,
        crs=None,
        transform=None,
        shape: Optional[Sequence[int]] = None,
        a: int = 3,
        out_cell_ids: Optional[T_Array] = None,
        nest: bool = True,
        ellipsoid: str = "WGS84",
        renormalize: bool = False,
        min_weight: float = 0.5,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float64,
        verbose: bool = False,
    ) -> None:
        if level is None:
            raise TypeError("LanczosResampler needs a HEALPix level")
        if int(a) != a or int(a) < 1:
            raise ValueError(f"a must be a positive integer, got {a!r}")
        self.a = int(a)
        self.level = int(level)
        self.nest = bool(nest)
        self.ellipsoid = str(ellipsoid)
        self.renormalize = bool(renormalize)
        self.min_weight = float(min_weight)
        self.dtype = dtype
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        self.device = torch.device(device)

        self._set_geometry(lon_deg, lat_deg, crs, transform, shape)
        H, W = self.shape
        self.N = H * W

        # --- output cells and their position in the raster
        if out_cell_ids is None:
            cell_ids = self._candidate_cells()
        else:
            cell_ids = _to_numpy(out_cell_ids).astype(np.int64).reshape(-1)
        col, row = self._cell_pixel_coords(cell_ids)
        if out_cell_ids is None:
            if self.renormalize:
                keep = (col >= -0.5) & (col <= W - 0.5) & (row >= -0.5) & (row <= H - 0.5)
            else:
                keep = self._complete(col, row)
            cell_ids, col, row = cell_ids[keep], col[keep], row[keep]
            order = np.argsort(cell_ids, kind="stable")
            cell_ids, col, row = cell_ids[order], col[order], row[order]
        self.K = int(cell_ids.size)
        self.pixel_coords = np.stack([col, row], axis=1)
        complete = self._complete(col, row)

        # --- (K, 2a, 2a) taps and separable weights, normalised per axis
        taps = np.arange(-self.a + 1, self.a + 1)
        finite = np.isfinite(col) & np.isfinite(row)
        c0 = np.floor(np.where(finite, col, 0.0))
        r0 = np.floor(np.where(finite, row, 0.0))
        ci = c0[:, None] + taps                      # (K, 2a)
        ri = r0[:, None] + taps
        wx = lanczos_kernel(ci - np.where(finite, col, 0.0)[:, None], self.a)
        wy = lanczos_kernel(ri - np.where(finite, row, 0.0)[:, None], self.a)
        wx /= wx.sum(axis=1, keepdims=True)
        wy /= wy.sum(axis=1, keepdims=True)
        w = wy[:, :, None] * wx[:, None, :]          # (K, 2a, 2a)
        inside = (
            ((ri >= 0) & (ri < H))[:, :, None] & ((ci >= 0) & (ci < W))[:, None, :] & finite[:, None, None]
        )
        node = ri[:, :, None].astype(np.int64) * W + ci[:, None, :].astype(np.int64)
        cols = np.broadcast_to(np.arange(self.K)[:, None, None], node.shape)
        rows_t = torch.as_tensor(node[inside])
        cols_t = torch.as_tensor(cols[inside])
        idx = torch.stack([rows_t, cols_t])
        self.n_links = int(rows_t.numel())
        self.M = torch.sparse_coo_tensor(
            idx, torch.as_tensor(w[inside]), size=(self.N, self.K)
        ).coalesce().to_sparse_csr().to(self.device, dtype=self.dtype)
        # footprint pattern (ones), to find the cells that touch a NaN pixel
        # even through a zero weight (at a pixel centre)
        self._P = torch.sparse_coo_tensor(
            idx, torch.ones(self.n_links, dtype=torch.float64), size=(self.N, self.K)
        ).coalesce().to_sparse_csr().to(self.device, dtype=self.dtype)
        self.complete = torch.as_tensor(complete, device=self.device)
        self.cell_ids = torch.as_tensor(cell_ids, dtype=torch.long, device=self.device)
        if verbose:
            print(
                f"[LanczosResampler] a={self.a}, {H}x{W} pixels -> {self.K:,} cells "
                f"({int(complete.sum()):,} complete), {self.n_links:,} links"
            )

    @classmethod
    def from_utm_grid(cls, grid, level: int, **kwargs) -> "LanczosResampler":
        """Build from a :class:`~healpix_resample.UTMGrid` (regular ``x``,
        ``y`` pixel-centre axes and CRS). The values are then ``(ny, nx)``
        in the order of ``grid.y`` and ``grid.x``."""
        x0, dx = _regular_axis(np.asarray(grid.x, dtype=np.float64), "x")
        y0, dy = _regular_axis(np.asarray(grid.y, dtype=np.float64), "y")
        transform = (dx, 0.0, x0 - dx / 2, 0.0, dy, y0 - dy / 2)
        return cls(level=level, transform=transform, shape=(len(grid.y), len(grid.x)),
                   crs=grid.crs, **kwargs)

    # ------------------------------------------------------------------ geometry
    def _set_geometry(self, lon_deg, lat_deg, crs, transform, shape) -> None:
        if crs is not None:
            pyproj = _pyproj()
            crs = pyproj.CRS.from_epsg(int(crs)) if isinstance(crs, (int, np.integer)) else pyproj.CRS.from_user_input(crs)
        self.crs = crs
        self._geographic = crs is None or bool(crs.is_geographic)
        if transform is not None:
            if lon_deg is not None or lat_deg is not None:
                raise ValueError("give either transform and shape, or lon_deg and lat_deg")
            if shape is None:
                raise ValueError("transform needs shape=(H, W)")
            coef = _affine_coefficients(transform)
            H, W = (int(s) for s in shape)
        elif lon_deg is None or lat_deg is None:
            raise ValueError("give the source geometry: lon_deg and lat_deg, or transform, shape and crs")
        else:
            lon = _to_numpy(lon_deg).astype(np.float64)
            lat = _to_numpy(lat_deg).astype(np.float64)
            if lon.ndim == 1 and lat.ndim == 1:
                if crs is not None and not self._geographic:
                    raise ValueError("1-D lon_deg / lat_deg are the axes of a lon/lat grid: leave crs=None")
                x0, dx = _regular_axis(lon, "longitude")
                y0, dy = _regular_axis(lat, "latitude")
                coef = (dx, 0.0, x0 - dx / 2, 0.0, dy, y0 - dy / 2)
                H, W = lat.size, lon.size
            elif lon.ndim == 2 and lon.shape == lat.shape:
                H, W = lon.shape
                coef = self._fit_transform(lon, lat)
            else:
                raise ValueError("lon_deg and lat_deg must be two 1-D axes or two (H, W) arrays")
        if H < 1 or W < 1:
            raise ValueError("empty raster")
        self.shape = (H, W)
        a_, b_, c_, d_, e_, f_ = coef
        # pixel-centre index (col, row) -> (x, y): x = A @ [col, row] + origin
        self._A = np.array([[a_, b_], [d_, e_]])
        self._origin = np.array([c_ + (a_ + b_) / 2, f_ + (d_ + e_) / 2])
        self._Ainv = np.linalg.inv(self._A)
        self.transform = coef
        # reference longitude for wrapping (geographic sources)
        self._x_mid = float((self._A @ np.array([(W - 1) / 2, (H - 1) / 2]) + self._origin)[0])

    def _fit_transform(self, lon: np.ndarray, lat: np.ndarray) -> Tuple[float, ...]:
        """Affine transform of per-pixel lon/lat, checked to a 1e-3 pixel."""
        H, W = lon.shape
        if H * W < 3 or H < 2 or W < 2:
            raise ValueError("per-pixel lon_deg / lat_deg need at least 2 x 2 pixels")
        if self._geographic:
            ref = lon[H // 2, W // 2]
            x = ref + (lon - ref + 180.0) % 360.0 - 180.0
            y = lat
        else:
            pyproj = _pyproj()
            fwd = pyproj.Transformer.from_crs(pyproj.CRS.from_epsg(4326), self.crs, always_xy=True)
            x, y = (np.asarray(v, dtype=np.float64) for v in fwd.transform(lon, lat))
        R, C = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
        G = np.stack([C.ravel(), R.ravel(), np.ones(H * W)], axis=1)
        (a_, b_, cx), *_ = np.linalg.lstsq(G, x.ravel(), rcond=None)
        (d_, e_, cy), *_ = np.linalg.lstsq(G, y.ravel(), rcond=None)
        A = np.array([[a_, b_], [d_, e_]])
        resid = np.stack([x.ravel(), y.ravel()], axis=1) - G @ np.array([[a_, d_], [b_, e_], [cx, cy]])
        err = np.abs(resid @ np.linalg.inv(A).T).max()
        if not np.isfinite(err) or err > 1e-3:
            where = "lon/lat" if self._geographic else str(self.crs)
            raise ValueError(
                f"lon_deg / lat_deg are not a regular grid in {where} (affine fit off by "
                f"{err:.3g} pixel): pass the CRS in which the raster is regular, or its transform"
            )
        # corner convention
        return (a_, b_, cx - (a_ + b_) / 2, d_, e_, cy - (d_ + e_) / 2)

    def _to_xy(self, lon: np.ndarray, lat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.crs is None or self._geographic and self.crs.equals("EPSG:4326"):
            x, y = lon.astype(np.float64), lat.astype(np.float64)
        else:
            pyproj = _pyproj()
            fwd = pyproj.Transformer.from_crs(pyproj.CRS.from_epsg(4326), self.crs, always_xy=True)
            x, y = (np.asarray(v, dtype=np.float64) for v in fwd.transform(lon, lat))
        if self._geographic:
            x = self._x_mid + (x - self._x_mid + 180.0) % 360.0 - 180.0
        return x, y

    def _to_lonlat(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.crs is None or self._geographic and self.crs.equals("EPSG:4326"):
            return x, y
        pyproj = _pyproj()
        inv = pyproj.Transformer.from_crs(self.crs, pyproj.CRS.from_epsg(4326), always_xy=True)
        lon, lat = inv.transform(x, y)
        return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)

    def _cell_pixel_coords(self, cell_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fractional (col, row) of the cell centres; NaN where undefined."""
        if cell_ids.size == 0:
            return np.zeros(0), np.zeros(0)
        hp = healpix_geo.nested if self.nest else healpix_geo.ring
        lon, lat = hp.healpix_to_lonlat(cell_ids.astype(np.uint64), self.level, ellipsoid=self.ellipsoid)
        x, y = self._to_xy(np.asarray(lon, np.float64), np.asarray(lat, np.float64))
        cr = (np.stack([x, y], axis=1) - self._origin) @ self._Ainv.T
        cr[~np.isfinite(cr).all(axis=1)] = np.nan
        return cr[:, 0], cr[:, 1]

    def _complete(self, col: np.ndarray, row: np.ndarray) -> np.ndarray:
        H, W = self.shape
        with np.errstate(invalid="ignore"):
            c0, r0 = np.floor(col), np.floor(row)
            return (c0 - self.a + 1 >= 0) & (c0 + self.a <= W - 1) & (r0 - self.a + 1 >= 0) & (r0 + self.a <= H - 1)

    def _pixel_size_m(self) -> float:
        size = float(np.sqrt(abs(np.linalg.det(self._A))))
        if self._geographic:
            return size * np.pi / 180.0 * _EARTH_RADIUS
        return size * float(self.crs.axis_info[0].unit_conversion_factor)

    def _candidate_cells(self) -> np.ndarray:
        """Cells whose centre may lie in the raster: those around a strided
        set of raster points, at a level whose cells are larger than both the
        pixels and the sampling step, then their children at ``level``."""
        H, W = self.shape

        def cell_m(lv):
            return float(np.sqrt(4.0 * np.pi / (12.0 * 4.0**lv)) * _EARTH_RADIUS)

        pix = self._pixel_size_m()
        coarse = self.level
        while coarse > 0 and cell_m(coarse) < 2.0 * max(pix, cell_m(self.level)):
            coarse -= 1
        stride = max(1, int(cell_m(coarse) / (2.0 * pix)))
        cs = np.unique(np.r_[np.arange(0, W, stride), W - 1, -0.5, W - 0.5])
        rs = np.unique(np.r_[np.arange(0, H, stride), H - 1, -0.5, H - 0.5])
        C, R = np.meshgrid(cs, rs)
        xy = np.stack([C.ravel(), R.ravel()], axis=1) @ self._A.T + self._origin
        lon, lat = self._to_lonlat(xy[:, 0], xy[:, 1])
        ok = np.isfinite(lon) & np.isfinite(lat)
        nested = healpix_geo.nested
        c = np.unique(nested.lonlat_to_healpix(lon[ok], lat[ok], coarse, ellipsoid=self.ellipsoid))
        ids = np.asarray(nested.kth_neighbourhood(c, coarse, ring=1)).ravel()
        ids = np.unique(ids[ids >= 0]).astype(np.uint64)
        if coarse < self.level:
            ids = np.asarray(nested.zoom_to(ids, coarse, self.level)).ravel()
        if not self.nest:
            ids = _nested_to_ring(ids, self.level, self.ellipsoid)
        return np.unique(ids).astype(np.int64)

    # ------------------------------------------------------------------ resample
    @torch.no_grad()
    def resample(self, val: T_Array, *, clip=None) -> ResampleResults[T_Array]:
        """Interpolate the raster at the cell centres.

        Args:
            val: raster values, ``(H, W)``, ``(N,)``, ``(B, H, W)`` or
                ``(B, N)`` (see the class docstring for the order). NaN
                marks missing pixels.
            clip: None (default) or a pair ``(lo, hi)``, as for
                :class:`~healpix_resample.CloughTocherResampler`: each side is
                None, a number or ``"input"`` (the per-row min / max of the
                valid input). Removes the small overshoot of the signed
                kernel next to sharp edges (e.g. ``clip=(0.0, None)`` for
                reflectances). NaN cells stay NaN.

        Returns:
            :class:`~healpix_resample.base.ResampleResults` with
            ``cell_data`` ``(K,)`` (one raster) or ``(B, K)``, NaN where the
            cell is invalid (see ``renormalize``), and ``n_clipped_low`` /
            ``n_clipped_high`` (per row, values strictly outside the bounds
            before clipping) when ``clip`` is set.
        """
        H, W = self.shape
        y = val if isinstance(val, torch.Tensor) else torch.as_tensor(np.asarray(val))
        y = y.to(self.device, dtype=self.dtype)
        if y.ndim >= 2 and tuple(y.shape[-2:]) == (H, W) and H > 1:
            single = y.ndim == 2
            y = y.reshape(-1, self.N)
        elif y.ndim in (1, 2) and y.shape[-1] == self.N:
            single = y.ndim == 1
            y = y.reshape(-1, self.N)
        else:
            raise ValueError(f"values must be (H, W), (N,), (B, H, W) or (B, N) with (H, W) = {self.shape}, "
                             f"got shape {tuple(y.shape)}")

        valid = ~torch.isnan(y)
        bounds = None if clip is None else _clip_bounds(clip, y, valid)
        all_valid = bool(valid.all())
        num = (y if all_valid else torch.where(valid, y, torch.zeros_like(y))) @ self.M
        nan = torch.full_like(num, float("nan"))
        if self.renormalize:
            den = valid.to(self.dtype) @ self.M
            tol = 8 * torch.finfo(self.dtype).eps
            ok = den >= self.min_weight - tol
            hval = torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), nan)
        else:
            ok = self.complete[None, :].expand_as(num)
            if not all_valid:
                ok = ok & ((~valid).to(self.dtype) @ self._P == 0)
            hval = torch.where(ok, num, nan)

        n_clipped_low = n_clipped_high = None
        if bounds is not None:
            lower, upper = bounds
            n_clipped_low = (hval < lower).sum(dim=-1)
            n_clipped_high = (hval > upper).sum(dim=-1)
            hval = torch.minimum(torch.maximum(hval, lower), upper)

        cell_ids = self.cell_ids
        if not isinstance(val, torch.Tensor):
            hval = hval.cpu().numpy()
            cell_ids = cell_ids.cpu().numpy()
            if n_clipped_low is not None:
                n_clipped_low = n_clipped_low.cpu().numpy()
                n_clipped_high = n_clipped_high.cpu().numpy()
        if single:
            hval = hval[0]
            if n_clipped_low is not None:
                n_clipped_low, n_clipped_high = n_clipped_low[0], n_clipped_high[0]
        return ResampleResults(cell_data=hval, cell_ids=cell_ids,
                               n_clipped_low=n_clipped_low, n_clipped_high=n_clipped_high)

    def get_cell_ids(self):
        return self.cell_ids.cpu().numpy()
