"""Resampling of along-track samples on the HEALPix cells crossed by the track.

Altimeters, profilers, ship or float tracks give *lines* of samples. The
other resamplers of this package are made for images: they average the
samples of each cell, or they fill cells beside the track that no sample
sees. :class:`ScanResampler` keeps only the cells crossed by the path of the
sensor and models each sample as the linear interpolation, *along the
track*, of the two path cells around it:

1. **Runs.** The samples are cut into runs of consecutive samples without a
   gap: a change of ``runs`` label, a time step larger than 1.5 times the
   median step, or a jump larger than 5 times the median spacing.
2. **Path.** The line between consecutive samples is followed (8 points per
   cell width) and the cells it crosses are listed in order. Only these
   cells are unknowns.
3. **Abscissa.** Each stretch of the path inside one cell (a *node*) gets the
   mean along-track abscissa of the points inside it.
4. **Forward model.** A sample at abscissa ``a`` between the nodes at
   ``a1 < a <= a2`` is ``s = (1 - w) m1 + w m2`` with
   ``w = (a - a1) / (a2 - a1)``: a sparse operator ``A`` with two weights per
   row.
5. **Inversion.** ``min ||W^1/2 (A (m_ref + d) - s)||^2 + lam' ||d||^2``
   around the weighted cell mean ``m_ref``, solved by conjugate gradients.
   ``lam' = lam * mean(diag(A^T W A))``, so ``lam`` does not depend on the
   units of the weights.
6. **Corners.** A path cell that frames no weighted sample takes the linear
   interpolation, along the path, of the nearest constrained nodes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import healpix_geo

try:  # compiled kernels (Rust), optional
    from healpix_resample import _rust
except ImportError:  # pragma: no cover - depends on the build
    _rust = None
import numpy as np
import scipy.sparse as sp
import torch

from healpix_resample.base import ResampleResults, T_Array
from healpix_resample.psf_geometry import cell_size_m

__all__ = [
    "ScanResampler",
    "ScanCategoricalResults",
    "level_for_spacing",
    "noise_from_differences",
    "QUALITY_INTERPOLATED",
    "QUALITY_FLAGGED_LEFT_OUT",
    "QUALITY_LARGE_RESIDUAL",
    "QUALITY_RUN_EDGE",
    "QUALITY_NO_VALUE",
]


@dataclass(frozen=True)
class ScanCategoricalResults(ResampleResults):
    """``ResampleResults`` of :meth:`ScanResampler.resample_categorical`.

    Attributes
    ----------
    distance_m : numpy.ndarray
        Along-track distance (metres) from each path cell to the sample whose
        class it took; NaN where the cell got ``fill_value``. Same shape as
        ``cell_data``.
    """

    distance_m: Optional[np.ndarray] = None

#: Mean Earth radius (metres) used for along-track distances.
EARTH_RADIUS_M = 6371008.8
# Distance put between two runs on the global abscissa, so that no sample is
# ever framed by nodes of another run.
_RUN_GAP_M = 1.0e9
_POINTS_PER_CELL = 8
_HUBER_K = 1.345

#: Quality bits of :meth:`ScanResampler.resample` (``ResampleResults.quality``).
QUALITY_INTERPOLATED = 1  # no used sample in the cell: value from the path around it
QUALITY_FLAGGED_LEFT_OUT = 2  # a sample of the cell was left out (weight 0 or NaN)
QUALITY_LARGE_RESIDUAL = 4  # the map departs from a sample of the cell by > 5 noise
QUALITY_RUN_EDGE = 8  # the cell is at the start or the end of a run
QUALITY_NO_VALUE = 16  # the cell has no value (NaN)
_LARGE_RESIDUAL_NOISES = 5.0


def noise_from_differences(values, ok=None, run_id=None) -> np.ndarray:
    """Robust noise of along-track samples from their first differences.

    ``1.4826 * MAD(diff) / sqrt(2)`` over consecutive valid samples of the
    same run, per column. ``values`` (N,) or (N, L); returns a float or (L,).
    """
    v = np.asarray(values, dtype=np.float64)
    one = v.ndim == 1
    v2 = v.reshape(v.shape[0], -1)
    ok2 = np.isfinite(v2) if ok is None else (np.asarray(ok).reshape(v2.shape[0], -1) & np.isfinite(v2))
    run = np.zeros(v2.shape[0], dtype=np.int64) if run_id is None else np.asarray(run_id)
    out = np.full(v2.shape[1], np.nan)
    for c in range(v2.shape[1]):
        sel = np.flatnonzero(ok2[:, c] & (run >= 0))
        if sel.size < 3:
            continue
        same = run[sel[1:]] == run[sel[:-1]]
        d = np.diff(v2[sel, c])[same]
        if d.size < 2:
            continue
        out[c] = 1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2.0)
    return float(out[0]) if one else out


def level_for_spacing(spacing_m: float, max_level: int = 29) -> int:
    """Coarsest HEALPix level whose cell width is at most ``spacing_m``."""
    if not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError(f"spacing must be a positive distance, got {spacing_m!r}")
    for level in range(max_level + 1):
        if cell_size_m(level) <= spacing_m:
            return level
    return max_level


def _unit_vectors(lon_deg, lat_deg) -> np.ndarray:
    lon, lat = np.radians(lon_deg), np.radians(lat_deg)
    c = np.cos(lat)
    return np.stack([c * np.cos(lon), c * np.sin(lon), np.sin(lat)], axis=-1)


def _lonlat(xyz: np.ndarray):
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    return np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y)))


def _arc_m(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    chord = np.linalg.norm(q - p, axis=-1)
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))


def _seconds(time) -> np.ndarray:
    t = np.asarray(time).reshape(-1)
    if np.issubdtype(t.dtype, np.datetime64):
        finite = ~np.isnat(t)
        out = np.full(t.shape, np.nan)
        if finite.any():
            out[finite] = (t[finite] - t[finite][0]) / np.timedelta64(1, "s")
        return out
    return t.astype(np.float64)


def _as_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


_WARNED_NO_RUST = False


def _resolve_backend(backend: str, device: torch.device) -> str:
    global _WARNED_NO_RUST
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
        if not _WARNED_NO_RUST:
            import warnings

            warnings.warn(
                "healpix_resample._rust is not installed: ScanResampler uses the slower torch "
                "solver on CPU (install a wheel, or build from source with a Rust toolchain)",
                RuntimeWarning,
                stacklevel=3,
            )
            _WARNED_NO_RUST = True
    return "torch"


class ScanResampler:
    """Resample along-track samples on the HEALPix cells crossed by the track.

    Parameters
    ----------
    lon_deg, lat_deg : array-like, shape (N,)
        Sample positions in degrees, in acquisition order. Samples with a
        non-finite position are ignored (they get no row in the operator).
    level : int or "auto"
        HEALPix level. ``"auto"``: one level finer than
        :func:`level_for_spacing` of the median along-track spacing, i.e.
        cells of a quarter to a half of the spacing. On EarthCARE CPR and
        ATLID profiles the coarser level gives back the samples to only
        ~1e-3 (relative rms), this one to 3e-6..5e-5.
    time : array-like, shape (N,), optional
        Sample times (``datetime64`` or seconds), used to cut runs at time
        gaps.
    runs : array-like, shape (N,), optional
        Explicit run label per sample; a change of label starts a new run.
    gap_factor, jump_factor : float
        A time step larger than ``gap_factor`` times the median step, or a
        jump larger than ``jump_factor`` times the median spacing, starts a
        new run. The default ``gap_factor=2.5`` keeps one run across a
        single dropped sample (a step of twice the median), which EarthCARE
        CPR does about once every 14 profiles.
    nest : bool
        Nested (default) or ring indexing.
    ellipsoid : str
        Ellipsoid of the HEALPix grid, as for the other resamplers.
    order : {"path", "cell"}
        Order of ``cell_ids``: first crossing along the path (default), or
        increasing cell id.
    device, dtype
        Where and in which precision the solve runs.
    backend : {"auto", "rust", "torch"}
        Solver. ``"rust"``: the compiled extension (CPU, multithreaded);
        ``"torch"``: the torch reference (CPU or GPU). ``"auto"``: Rust on
        CPU when the extension is installed, torch otherwise.

    Attributes
    ----------
    cell_ids : numpy.ndarray
        The cells crossed by the path, shape (K,).
    matrix : scipy sparse CSR matrix
        The forward operator, shape (N, K): at most two non-zero weights per
        row.
    run_id : numpy.ndarray, shape (N,)
        Run of each sample (-1 for samples with no valid position).
    abscissa_m : numpy.ndarray, shape (N,)
        Along-track abscissa of each sample within its run (metres).
    spacing_m : float
        Median along-track spacing (metres).
    """

    def __init__(
        self,
        lon_deg,
        lat_deg,
        level="auto",
        *,
        time=None,
        runs=None,
        gap_factor: float = 2.5,
        jump_factor: float = 5.0,
        nest: bool = True,
        ellipsoid: str = "WGS84",
        order: str = "path",
        device: str = "cpu",
        dtype: torch.dtype = torch.float64,
        backend: str = "auto",
    ):
        lon = _as_numpy(lon_deg).astype(np.float64).reshape(-1)
        lat = _as_numpy(lat_deg).astype(np.float64).reshape(-1)
        if lon.shape != lat.shape:
            raise ValueError("lon_deg and lat_deg must have the same size")
        if order not in ("path", "cell"):
            raise ValueError("order must be 'path' or 'cell'")
        self.N = lon.size
        self.nest = bool(nest)
        self.ellipsoid = str(ellipsoid)
        self.device = torch.device(device)
        self.dtype = dtype
        self.backend = _resolve_backend(backend, self.device)

        valid = np.isfinite(lon) & np.isfinite(lat)
        vidx = np.flatnonzero(valid)
        if vidx.size == 0:
            raise ValueError("no sample has a finite position")
        xyz = _unit_vectors(lon[vidx], lat[vidx])
        step = _arc_m(xyz[:-1], xyz[1:])

        # --- 1. runs
        brk = np.zeros(max(vidx.size - 1, 0), dtype=bool)
        if runs is not None:
            lab = _as_numpy(runs).reshape(-1)[vidx]
            brk |= lab[1:] != lab[:-1]
        if time is not None:
            t = _seconds(_as_numpy(time))[vidx]
            dt = np.diff(t)
            ok = np.isfinite(dt) & (dt > 0) & ~brk
            if ok.any():
                med_dt = np.median(dt[ok])
                brk |= ~np.isfinite(dt) | (dt <= 0) | (dt > gap_factor * med_dt)
        moving = (step > 0) & ~brk
        self.spacing_m = float(np.median(step[moving])) if moving.any() else float("nan")
        if np.isfinite(self.spacing_m):
            brk |= step > jump_factor * self.spacing_m

        if level == "auto":
            if not np.isfinite(self.spacing_m):
                raise ValueError("level='auto' needs at least two distinct sample positions")
            level = min(level_for_spacing(self.spacing_m) + 1, 29)
        self.level = int(level)

        vrun = np.concatenate([[0], np.cumsum(brk)]).astype(np.int64)
        self.n_runs = int(vrun[-1]) + 1
        a = np.zeros(vidx.size)
        if vidx.size > 1:
            inc = np.where(brk, 0.0, step)
            a[1:] = np.cumsum(inc)
            # restart the abscissa at 0 at the start of every run
            starts = np.flatnonzero(np.concatenate([[True], brk]))
            a -= np.repeat(a[starts], np.diff(np.concatenate([starts, [vidx.size]])))
        run_len = np.zeros(self.n_runs)
        np.maximum.at(run_len, vrun, a)
        offset = np.concatenate([[0.0], np.cumsum(run_len + _RUN_GAP_M)[:-1]])
        g = a + offset[vrun]  # global abscissa of the valid samples

        # --- 2. path: points every cell/8 of abscissa along each run. The
        # points sit on a fixed abscissa grid, so leaving a sample out of a
        # straight track does not move them.
        dstep = cell_size_m(self.level) / _POINTS_PER_CELL
        npts = (np.floor(run_len / dstep) + 1).astype(np.int64)
        tot = int(npts.sum())
        grun = np.repeat(np.arange(self.n_runs), npts)
        kk = np.arange(tot) - np.repeat(np.cumsum(npts) - npts, npts)
        gg = kk * dstep + offset[grun]
        jv = np.clip(np.searchsorted(g, gg, side="right") - 1, 0, vidx.size - 1)
        nxt = np.minimum(jv + 1, vidx.size - 1)
        stp = np.append(step, 0.0)[jv]
        inner = (jv + 1 < vidx.size) & (vrun[nxt] == grun) & (stp > 0)
        frac = np.where(inner, (gg - g[jv]) / np.where(stp > 0, stp, 1.0), 0.0)
        frac = np.clip(frac, 0.0, 1.0)
        p = (1.0 - frac)[:, None] * xyz[jv] + frac[:, None] * xyz[nxt]
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        # the samples themselves, so that the cell of every sample is a node
        p = np.concatenate([p, xyz])
        pg = np.concatenate([gg, g])
        prun = np.concatenate([grun, vrun])
        isgrid = np.concatenate([np.ones(tot, bool), np.zeros(vidx.size, bool)])
        srt = np.argsort(pg, kind="stable")
        p, pg, prun, isgrid = p[srt], pg[srt], prun[srt], isgrid[srt]
        plon, plat = _lonlat(p)
        hp = healpix_geo.nested if self.nest else healpix_geo.ring
        pcell = np.asarray(
            hp.lonlat_to_healpix(plon, plat, self.level, ellipsoid=self.ellipsoid)
        ).astype(np.int64)

        # --- 3. nodes: stretches of the path inside one cell
        new = np.ones(pcell.size, dtype=bool)
        new[1:] = (pcell[1:] != pcell[:-1]) | (prun[1:] != prun[:-1])
        nstart = np.flatnonzero(new)
        ncount = np.diff(np.concatenate([nstart, [pcell.size]]))
        node_cell = pcell[nstart]
        node_run = prun[nstart]
        # mean abscissa of the grid points of the stretch (of its samples
        # when the stretch is shorter than one grid step)
        ngrid = np.add.reduceat(isgrid.astype(np.float64), nstart)
        gsum = np.add.reduceat(np.where(isgrid, pg, 0.0), nstart)
        node_g = np.where(ngrid > 0, gsum / np.maximum(ngrid, 1), np.add.reduceat(pg, nstart) / ncount)

        # unknowns: one per distinct cell, in order of first crossing
        uniq, first, inv = np.unique(node_cell, return_index=True, return_inverse=True)
        perm = np.argsort(first, kind="stable") if order == "path" else np.arange(uniq.size)
        rank = np.empty_like(perm)
        rank[perm] = np.arange(perm.size)
        node_unknown = rank[inv]
        self.cell_ids = uniq[perm]
        pp_u = np.empty(uniq.size, dtype=np.int64)
        pp_u[np.argsort(first, kind="stable")] = np.arange(uniq.size)
        self._path_pos = pp_u[perm]
        self.K = int(self.cell_ids.size)

        # --- 4. forward operator: two path nodes around each sample
        i2 = np.searchsorted(node_g, g, side="left")
        i2c = np.clip(i2, 0, node_g.size - 1)
        i1c = np.clip(i2 - 1, 0, node_g.size - 1)
        has2 = (i2 < node_g.size) & (node_run[i2c] == vrun)
        has1 = (i2 > 0) & (node_run[i1c] == vrun)
        den = node_g[i2c] - node_g[i1c]
        both = has1 & has2 & (den > 0)
        w = np.zeros(vidx.size)
        w[both] = (g[both] - node_g[i1c][both]) / den[both]
        n1 = np.where(both | has1, i1c, i2c)  # only one node: weight 1 on it
        n2 = np.where(both, i2c, n1)
        w = np.where(both, w, 0.0)
        rows = np.concatenate([vidx, vidx])
        cols = np.concatenate([node_unknown[n1], node_unknown[n2]])
        vals = np.concatenate([1.0 - w, w])
        keep = vals != 0
        self.matrix = sp.csr_matrix(
            (vals[keep], (rows[keep], cols[keep])), shape=(self.N, self.K)
        )
        self.matrix.sum_duplicates()

        # bookkeeping for the corner fill and for users
        self._node_unknown = node_unknown
        self._node_run = node_run
        self._node_g = node_g
        # node -> unknown summing matrix, for the corner fill
        self._node_to_unknown = sp.csr_matrix(
            (np.ones(node_unknown.size), (node_unknown, np.arange(node_unknown.size))),
            shape=(self.K, node_unknown.size),
        )
        run_first = np.searchsorted(node_run, np.arange(self.n_runs), side="left")
        run_last = np.searchsorted(node_run, np.arange(self.n_runs), side="right") - 1
        self._node_run_first = run_first[node_run]
        self._node_run_last = run_last[node_run]
        self.run_id = np.full(self.N, -1, dtype=np.int64)
        self.run_id[vidx] = vrun
        self.abscissa_m = np.full(self.N, np.nan)
        self.abscissa_m[vidx] = a
        self._vidx, self._g, self._vrun = vidx, g, vrun
        # cell of each sample (a path cell: the samples are points of the path)
        scell = np.asarray(
            hp.lonlat_to_healpix(lon[vidx], lat[vidx], self.level, ellipsoid=self.ellipsoid)
        ).astype(np.int64)
        sorter = np.argsort(self.cell_ids)
        pos = np.clip(np.searchsorted(self.cell_ids, scell, sorter=sorter), 0, self.K - 1)
        sunk = sorter[pos]
        found = self.cell_ids[sunk] == scell
        self._sample_unknown = np.full(self.N, -1, dtype=np.int64)
        self._sample_unknown[vidx[found]] = sunk[found]
        self._S = sp.csr_matrix(
            (np.ones(int(found.sum())), (sunk[found], vidx[found])), shape=(self.K, self.N)
        )
        # unknowns holding the first or the last node of a run
        self._run_edge = np.zeros(self.K, dtype=bool)
        self._run_edge[node_unknown[run_first]] = True
        self._run_edge[node_unknown[run_last]] = True
        # longest along-track gap the corner fill bridges (and the distance
        # it extends the map past the last constrained cell of a run)
        spacing = self.spacing_m if np.isfinite(self.spacing_m) else cell_size_m(self.level)
        self.max_fill_gap_m = float(jump_factor * spacing)

        A = self.matrix
        At = A.T.tocsr()
        self._A = self._torch_csr(A)
        self._At = self._torch_csr(At)
        self._Asq_t = self._torch_csr(At.multiply(At).tocsr())

    # ------------------------------------------------------------------
    def _torch_csr(self, m: sp.csr_matrix) -> torch.Tensor:
        return torch.sparse_csr_tensor(
            torch.as_tensor(m.indptr, dtype=torch.int64),
            torch.as_tensor(m.indices, dtype=torch.int64),
            torch.as_tensor(m.data, dtype=self.dtype),
            size=m.shape,
            check_invariants=False,
        ).to(self.device)

    def at_samples(self, cell_data: T_Array) -> T_Array:
        """The map read back at the samples: ``A @ cell_data``.

        ``cell_data`` of shape (K,) gives (N,); (L, K) gives (L, N). Cells
        with NaN contribute NaN; samples with no valid position give 0.
        """
        if isinstance(cell_data, torch.Tensor):
            x = cell_data.to(self.device, self.dtype)
            one = x.ndim == 1
            out = (self._A @ x.reshape(-1, self.K).T).T
            return out[0] if one else out
        x = np.asarray(cell_data, dtype=np.float64)
        out = (self.matrix @ x.reshape(-1, self.K).T).T
        return out[0] if x.ndim == 1 else out

    # ------------------------------------------------------------------
    def _solve(self, s, w, lam, tol, max_iter):
        """Damped weighted fit around the weighted cell mean, all columns at once.

        ``s`` and ``w`` are (N, B). Returns m (K, B), supported (K, B),
        iterations (B,) and relative residuals (B,). Each column stops on
        its own tolerance.
        """
        if self.backend == "rust":
            return self._solve_rust(s, w, lam, tol, max_iter)
        A, At = self._A, self._At
        sup = At @ w
        supported = sup > 0
        # A >= 0, so At @ (w * z) is exactly 0 on unsupported unknowns: the
        # iterates stay 0 there without a mask.
        m_ref = (At @ (w * s)) / sup.clamp(min=torch.finfo(self.dtype).tiny)
        m_ref.masked_fill_(~supported, 0.0)
        wr = s - A @ m_ref
        wr.mul_(w)
        b = At @ wr
        del wr
        diag = self._Asq_t @ w
        nsup = supported.sum(0)
        mean_diag = (diag * supported).sum(0) / nsup.clamp(min=1)
        mean_diag = torch.where(nsup > 0, mean_diag, torch.ones_like(mean_diag))
        lam_eff = float(lam) * mean_diag  # (B,)

        B = s.shape[1]
        x = torch.zeros_like(b)
        res = b
        pdir = res.clone()
        rr = (res * res).sum(0)
        bnorm = torch.sqrt(rr)
        tol = max(float(tol), 10.0 * torch.finfo(self.dtype).eps)
        limit = tol * bnorm
        active = bnorm > 0
        niters = torch.zeros(B, dtype=torch.int64)
        for it in range(1, max_iter + 1):
            if not bool(active.any()):
                break
            t = A @ pdir
            t.mul_(w)
            Ap = At @ t
            del t
            Ap.add_(pdir * lam_eff)
            pAp = (pdir * Ap).sum(0)
            ok = active & (pAp > 0)
            alpha = torch.where(ok, rr / torch.where(ok, pAp, torch.ones_like(pAp)), torch.zeros_like(pAp))
            x.add_(pdir * alpha)
            res.sub_(Ap * alpha)
            del Ap
            rr_new = (res * res).sum(0)
            niters[active.cpu()] = it
            active = ok & (torch.sqrt(rr_new) > limit)
            beta = torch.where(active, rr_new / torch.where(rr > 0, rr, torch.ones_like(rr)), torch.zeros_like(rr))
            pdir.mul_(beta).add_(res)
            rr = rr_new
        rel = torch.where(bnorm > 0, torch.sqrt(rr) / torch.where(bnorm > 0, bnorm, torch.ones_like(bnorm)), torch.zeros_like(bnorm))
        x.add_(m_ref)
        return x, supported, niters, rel.cpu()

    def _solve_rust(self, s, w, lam, tol, max_iter):
        """:meth:`_solve` with the compiled extension: same system and same
        stopping rule, conjugate gradients preconditioned with the
        tridiagonal part of the system in path order (a few iterations)."""
        if not hasattr(self, "_csr64"):
            A = self.matrix
            At = A.T.tocsr()
            self._csr64 = tuple(
                np.ascontiguousarray(x, dtype=t)
                for m in (A, At)
                for x, t in ((m.indptr, np.int64), (m.indices, np.int64), (m.data, np.float64))
            )
        tol = max(float(tol), 10.0 * torch.finfo(self.dtype).eps)
        s64 = np.ascontiguousarray(s.numpy(), dtype=np.float64)
        w64 = np.ascontiguousarray(w.numpy(), dtype=np.float64)
        m, sup, niters, rel = _rust.scan_solve(
            *self._csr64, self.N, self.K, self._path_pos, s64, w64, float(lam), tol, int(max_iter),
            threads=torch.get_num_threads(),
        )
        # (B, K) from Rust; the (K, B) of the torch path is a transposed view
        return (
            torch.as_tensor(m, dtype=self.dtype).T,
            torch.as_tensor(sup).T,
            torch.as_tensor(niters),
            torch.as_tensor(rel),
        )

    def _fill_matrix(self, sup: np.ndarray):
        """Corner-fill operator for one support pattern ``sup`` (K,).

        Returns ``G`` (K, K) such that ``G @ m`` gives every unknown the mean,
        over its nodes, of the node values below, and the unknowns left
        without any value. A node of a constrained unknown keeps its value. A
        node between two constrained nodes of its run takes their linear
        interpolation along the path when they are at most
        ``max_fill_gap_m`` apart; a node before the first or after the last
        constrained node of its run takes that node's value within half that
        distance. Other nodes have no value.
        """
        nu, ng = self._node_unknown, self._node_g
        Nn = nu.size
        known = sup[nu]
        idx = np.arange(Nn)
        prev = np.maximum.accumulate(np.where(known, idx, -1))
        nxt = np.minimum.accumulate(np.where(known, idx, Nn)[::-1])[::-1]
        has_p = prev >= self._node_run_first
        has_n = nxt <= self._node_run_last
        pc = np.clip(prev, 0, Nn - 1)
        nc = np.clip(nxt, 0, Nn - 1)
        gp, gn = ng[pc], ng[nc]
        gap = self.max_fill_gap_m
        free = ~known
        both = free & has_p & has_n & (gn - gp <= gap)
        only_p = free & has_p & ~has_n & (ng - gp <= gap / 2)
        only_n = free & has_n & ~has_p & (gn - ng <= gap / 2)
        t = np.zeros(Nn)
        span = gn - gp
        t[both] = np.where(span[both] > 0, (ng[both] - gp[both]) / np.where(span[both] > 0, span[both], 1.0), 0.0)
        ik, ib, ip, inn = (np.flatnonzero(x) for x in (known, both, only_p, only_n))
        rows = np.concatenate([ik, ib, ib, ip, inn])
        cols = np.concatenate([nu[ik], nu[pc[ib]], nu[nc[ib]], nu[pc[ip]], nu[nc[inn]]])
        vals = np.concatenate([np.ones(ik.size), 1.0 - t[ib], t[ib], np.ones(ip.size), np.ones(inn.size)])
        F = sp.csr_matrix((vals, (rows, cols)), shape=(Nn, self.K))
        node_ok = (known | both | only_p | only_n).astype(np.float64)
        cnt = self._node_to_unknown @ node_ok
        inv = np.where(cnt > 0, 1.0 / np.where(cnt > 0, cnt, 1.0), 0.0)
        G = (sp.diags(inv) @ self._node_to_unknown @ F).tocsr()
        return G, cnt == 0

    def _fill_corners(self, m: np.ndarray, supported: np.ndarray) -> np.ndarray:
        """Fill the path cells without a weighted sample (see :meth:`_fill_matrix`).

        ``m`` and ``supported`` are (K, B); columns with the same support
        share one fill operator.
        """
        if bool(supported.all()):
            return m
        if (supported == supported[:, :1]).all():  # one support pattern for every column
            sup = supported[:, 0]
            Gh, hole, empty_h = self._fill_rows(sup)
            filled = Gh.astype(m.dtype, copy=False) @ m
            filled[empty_h] = np.nan
            out = m.copy()
            out[hole] = filled
            return out
        keys = np.packbits(supported, axis=0).T
        _, first, group = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        out = np.where(supported, m, np.nan).astype(m.dtype)
        for gi, c0 in enumerate(first):
            cols = np.flatnonzero(group.reshape(-1) == gi)
            sup = supported[:, c0]
            if sup.all():
                continue
            G, empty = self._fill_matrix(sup)
            G = G.astype(m.dtype)
            hole = ~sup
            filled = G[hole] @ m[:, cols]
            filled[empty[hole]] = np.nan
            out[np.ix_(hole, cols)] = filled
        return out

    def resample(
        self,
        values: T_Array,
        lam: float = 0.01,
        weights: Optional[T_Array] = None,
        robust: Optional[str] = None,
        tol: float = 1e-10,
        max_iter: int = 2000,
        robust_iter: int = 5,
        noise=None,
        quality: bool = True,
    ) -> ResampleResults[T_Array]:
        """Fit the path cells to the samples.

        Parameters
        ----------
        values : array-like, shape (N,) or (N, L)
            Sample values; with a second axis (the levels of a profile, or
            any batch), the operator is built once and every column is
            fitted with it, each with its own weights. NaN samples get a
            zero weight.
        lam : float
            Damping of the correction around the weighted cell mean,
            relative to the mean diagonal of ``A^T W A`` (per column).
        weights : array-like, shape (N,) or like ``values``, optional
            Sample weights; 0 leaves a sample out (for example a sample
            flagged by the product). A (N,) array applies to every column.
        robust : {None, "huber"}
            ``"huber"``: iteratively reweighted fit against spikes.
        tol, max_iter : conjugate-gradient stopping (relative residual,
            per column).
        robust_iter : number of reweighting passes with ``robust``.
        noise : float or (L,) array, optional
            Sample noise for the ``QUALITY_LARGE_RESIDUAL`` bit; default
            :func:`noise_from_differences` of the used samples.
        quality : bool
            Compute ``quality`` and ``residual`` (on CPU). ``False`` skips
            them (both ``None``), which saves a device-to-host copy on GPU.

        Returns
        -------
        ResampleResults
            ``cell_data`` (K,) for (N,) values, (L, K) for (N, L) values, on
            ``cell_ids``. Path cells with no weighted sample are filled along
            the path (see :meth:`_fill_corners`) or NaN. ``cg_niters`` and
            ``cg_residual_norms`` give the last solve, per column.
            ``quality`` (uint8, same shape as ``cell_data``) sums the bits
            ``QUALITY_INTERPOLATED`` (1), ``QUALITY_FLAGGED_LEFT_OUT`` (2),
            ``QUALITY_LARGE_RESIDUAL`` (4, map minus a sample of the cell
            beyond 5 noise), ``QUALITY_RUN_EDGE`` (8) and
            ``QUALITY_NO_VALUE`` (16). ``residual`` is the rms of map minus
            samples over the used samples in each cell, NaN without any.
        """
        is_torch = isinstance(values, torch.Tensor)
        s = torch.as_tensor(_as_numpy(values), dtype=self.dtype).to(self.device)
        if s.ndim not in (1, 2) or s.shape[0] != self.N:
            raise ValueError(f"values must be (N,) or (N, L) with N={self.N}, got {tuple(s.shape)}")
        one = s.ndim == 1
        if one:
            s = s[:, None]
        if weights is None:
            w = torch.ones_like(s)
        else:
            w = torch.as_tensor(_as_numpy(weights), dtype=self.dtype).to(self.device)
            if w.ndim == 1:
                w = w[:, None]
            if w.shape[0] != self.N or w.shape[1] not in (1, s.shape[1]):
                raise ValueError("weights must be (N,) or have the shape of values")
            if bool((w < 0).any()):
                raise ValueError("weights must be non-negative")
            w = w.expand_as(s).clone()
        w0 = w
        finite = torch.isfinite(s)
        w = torch.where(finite, w, torch.zeros_like(w))
        s = torch.where(finite, s, torch.zeros_like(s))
        if robust not in (None, "huber"):
            raise ValueError("robust must be None or 'huber'")

        m, supported, niter, rel = self._solve(s, w, lam, tol, max_iter)
        if robust == "huber":
            for _ in range(int(robust_iter)):
                e = s - self._A @ m
                on = w > 0
                if not bool(on.any()):
                    break
                eo = torch.where(on, e, torch.nan)
                med = torch.nanmedian(eo, dim=0).values
                sigma = 1.4826 * torch.nanmedian(torch.abs(eo - med), dim=0).values
                sigma = torch.nan_to_num(sigma, nan=0.0)
                c = _HUBER_K * sigma
                h = torch.where(
                    (torch.abs(e) <= c) | (c <= 0), torch.ones_like(e), c / torch.abs(e)
                )
                m, supported, niter, rel = self._solve(s, w * h, lam, tol, max_iter)

        sup_np = supported.cpu().numpy()
        if m.device.type == "cpu":
            out = self._fill_corners(m.numpy(), sup_np)  # (K, B)
        else:
            out = self._fill_corners_device(m, sup_np)  # (K, B) tensor, on the device
        self.supported = sup_np[:, 0] if one else sup_np.T
        if quality:
            out_np = out if isinstance(out, np.ndarray) else out.cpu().numpy()
            q, res_ = self._quality(
                out_np, sup_np, s.cpu().numpy(), w0.cpu().numpy() if weights is not None else None,
                finite.cpu().numpy(), noise,
            )
            q, res_ = q.T, res_.T
            if one:
                q, res_ = q[0], res_[0]
        else:
            q = res_ = None
        out = out.T  # (B, K)
        if one:
            out = out[0]

        if is_torch:
            cell_data = torch.as_tensor(out, dtype=self.dtype, device=self.device)
            cell_ids = torch.as_tensor(self.cell_ids, device=self.device)
            if q is not None:
                q = torch.as_tensor(q, device=self.device)
                res_ = torch.as_tensor(res_, dtype=self.dtype, device=self.device)
            niters, norms = niter, rel
        else:
            cell_data = out if isinstance(out, np.ndarray) else out.cpu().numpy()
            cell_ids = self.cell_ids.copy()
            niters, norms = niter.numpy(), rel.numpy()
        quality, residual = q, res_
        return ResampleResults(
            cell_data=cell_data,
            cell_ids=cell_ids,
            cg_residual_norms=norms,
            cg_niters=niters,
            quality=quality,
            residual=residual,
        )

    def _fill_rows(self, sup: np.ndarray):
        """Rows of the fill operator for the cells to fill, for the support
        pattern ``sup`` (K,): ``(G[hole], hole, rows of G[hole] that stay
        NaN)``. The last pattern is cached: repeated calls with the same
        flags (the usual case) do not rebuild it."""
        key = sup.tobytes()
        cached = getattr(self, "_fill_rows_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        G, empty = self._fill_matrix(sup)
        hole = np.flatnonzero(~sup)
        value = (G[hole].tocsr(), hole, np.flatnonzero(empty[hole]))
        self._fill_rows_cache = (key, value)
        return value

    def _fill_corners_device(self, m: torch.Tensor, supported: np.ndarray) -> torch.Tensor:
        """:meth:`_fill_corners` for a tensor on a device: the fill operator
        is built on CPU and applied there, without moving ``m`` to the host
        when all columns share one support pattern."""
        if bool(supported.all()):
            return m
        if not (supported == supported[:, :1]).all():
            out = self._fill_corners(m.cpu().numpy(), supported)
            return torch.as_tensor(out, device=m.device)
        sup = supported[:, 0]
        key = sup.tobytes()
        cached = getattr(self, "_fill_cache", None)
        if cached is None or cached[0] != key:
            Gh_np, hole, empty_h = self._fill_rows(sup)
            Gh = self._torch_csr(Gh_np)
            hole_t = torch.as_tensor(hole, device=m.device)
            empty_t = torch.as_tensor(empty_h, device=m.device)
            self._fill_cache = cached = (key, Gh, hole_t, empty_t)
        _, Gh, hole_t, empty_t = cached
        filled = Gh.to(m.dtype) @ m
        filled[empty_t] = torch.nan
        out = m.clone()
        out[hole_t] = filled
        return out

    def _quality(self, out, supported, s, w0, finite, noise):
        """Quality bits and residual per cell, (K, B) each (see ``QUALITY_*``)."""
        K, B = out.shape
        if w0 is None:
            used = finite
        else:
            used = finite & (np.broadcast_to(w0, finite.shape) > 0)
        left_out = ~used
        valid_pos = self._sample_unknown >= 0
        left_out[~valid_pos] = False
        # map at the samples; NaN cells only touch samples that are not used
        with np.errstate(invalid="ignore"):
            pred = self.matrix @ np.nan_to_num(out)
        e = np.where(used, pred - s, 0.0)
        S = self._S
        n_used = S @ used.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            residual = np.sqrt((S @ (e * e)) / n_used)
        residual[n_used == 0] = np.nan
        if noise is None:
            noise = noise_from_differences(np.where(used, s, np.nan), used, self.run_id)
        noise = np.broadcast_to(np.asarray(noise, dtype=np.float64).reshape(-1), (B,))
        # largest |map - sample| per cell: samples sorted by cell, segment max
        if not hasattr(self, "_seg"):
            rows = np.flatnonzero(valid_pos)
            order = rows[np.argsort(self._sample_unknown[rows], kind="stable")]
            cells = self._sample_unknown[order]
            starts = np.flatnonzero(np.r_[True, cells[1:] != cells[:-1]])
            self._seg = (order, starts, cells[starts])
        order, starts, seg_cells = self._seg
        absmax = np.zeros((K, B))
        if order.size:
            absmax[seg_cells] = np.maximum.reduceat(np.abs(e[order]), starts, axis=0)
        q = np.zeros((K, B), dtype=np.uint8)
        q[(n_used == 0) & np.isfinite(out)] |= QUALITY_INTERPOLATED
        q[(S @ left_out.astype(np.float64)) > 0] |= QUALITY_FLAGGED_LEFT_OUT
        with np.errstate(invalid="ignore"):
            q[absmax > _LARGE_RESIDUAL_NOISES * noise[None, :]] |= QUALITY_LARGE_RESIDUAL
        q[self._run_edge] |= QUALITY_RUN_EDGE
        q[~np.isfinite(out)] |= QUALITY_NO_VALUE
        return q, residual

    # ------------------------------------------------------------------
    def resample_categorical(
        self,
        values,
        weights=None,
        fill_value=None,
        max_distance_m: Optional[float] = None,
    ) -> ScanCategoricalResults:
        """Class fields along the track: nearest sample along the path.

        Each path cell takes the class of the nearest valid sample of its run,
        measured along the track from the cell's node (the mean abscissa of
        the stretch of path inside it). Classes are never mixed. A cell
        crossed several times keeps its nearest node's choice. When a node is
        exactly between two samples, the earlier sample wins.

        Parameters
        ----------
        values : array-like, shape (N,) or (N, L)
            Class labels (integers, or any NumPy dtype). With a float dtype,
            NaN samples are invalid.
        weights : array-like, shape (N,) or like ``values``, optional
            A sample with weight 0 (flagged) is never chosen.
        fill_value : optional
            Value of the cells with no valid sample within
            ``max_distance_m``: -1 for integer labels, NaN for floats, by
            default.
        max_distance_m : float, optional
            Farthest sample a cell may take; default half of
            ``max_fill_gap_m`` (the corner-fill rule of :meth:`resample`).

        Returns
        -------
        ScanCategoricalResults
            ``cell_data`` (K,) or (L, K) with the dtype of ``values``,
            ``cell_ids``, and ``distance_m`` of the same shape.
        """
        v = _as_numpy(values)
        if v.ndim not in (1, 2) or v.shape[0] != self.N:
            raise ValueError(f"values must be (N,) or (N, L) with N={self.N}, got {v.shape}")
        one = v.ndim == 1
        v2 = v.reshape(self.N, -1)
        L = v2.shape[1]
        if weights is None:
            ok = np.ones(v2.shape, dtype=bool)
        else:
            w = _as_numpy(weights)
            w = w.reshape(self.N, -1)
            if w.shape[1] not in (1, L):
                raise ValueError("weights must be (N,) or have the shape of values")
            ok = np.broadcast_to(w > 0, v2.shape).copy()
        if np.issubdtype(v2.dtype, np.floating):
            ok &= np.isfinite(v2)
        if fill_value is None:
            fill_value = np.nan if np.issubdtype(v2.dtype, np.inexact) else -1
        if max_distance_m is None:
            max_distance_m = self.max_fill_gap_m / 2.0

        nu, ng, nrun = self._node_unknown, self._node_g, self._node_run
        vidx, g, vrun = self._vidx, self._g, self._vrun
        Nn = nu.size
        out = np.full((L, self.K), fill_value, dtype=v2.dtype)
        dist = np.full((L, self.K), np.nan)
        for lev in range(L):
            sel = ok[vidx, lev]
            gs, rs = g[sel], vrun[sel]
            labels = v2[vidx[sel], lev]
            if gs.size == 0:
                continue
            i = np.searchsorted(gs, ng, side="right")
            ip = np.clip(i - 1, 0, gs.size - 1)
            inx = np.clip(i, 0, gs.size - 1)
            has_p = (i - 1 >= 0) & (rs[ip] == nrun)
            has_n = (i < gs.size) & (rs[inx] == nrun)
            dp = np.where(has_p, ng - gs[ip], np.inf)
            dn = np.where(has_n, gs[inx] - ng, np.inf)
            take_p = dp <= dn
            d = np.where(take_p, dp, dn)
            src = np.where(take_p, ip, inx)
            # per unknown, the node with the smallest distance
            order = np.lexsort((d, nu))
            firsts = order[np.concatenate([[True], nu[order][1:] != nu[order][:-1]])]
            k = nu[firsts]
            dk = d[firsts]
            good = dk <= max_distance_m
            out[lev, k[good]] = labels[src[firsts][good]]
            dist[lev, k[good]] = dk[good]
        if one:
            out, dist = out[0], dist[0]
        return ScanCategoricalResults(cell_data=out, cell_ids=self.cell_ids.copy(), distance_m=dist)
