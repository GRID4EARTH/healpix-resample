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
from typing import Optional

import healpix_geo
import numpy as np
import scipy.sparse as sp
import torch

from healpix_resample.base import ResampleResults, T_Array
from healpix_resample.psf_geometry import cell_size_m

__all__ = ["ScanResampler", "level_for_spacing"]

#: Mean Earth radius (metres) used for along-track distances.
EARTH_RADIUS_M = 6371008.8
# Distance put between two runs on the global abscissa, so that no sample is
# ever framed by nodes of another run.
_RUN_GAP_M = 1.0e9
_POINTS_PER_CELL = 8
_HUBER_K = 1.345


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
        Where and in which precision the solve runs (torch).

    Attributes
    ----------
    cell_ids : numpy.ndarray, shape (K,)
        The cells crossed by the path.
    matrix : scipy.sparse.csr_matrix, shape (N, K)
        The forward operator: at most two non-zero weights per row.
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
        self.run_id = np.full(self.N, -1, dtype=np.int64)
        self.run_id[vidx] = vrun
        self.abscissa_m = np.full(self.N, np.nan)
        self.abscissa_m[vidx] = a

        A = self.matrix
        At = A.T.tocsr()
        self._A = self._torch_csr(A)
        self._At = self._torch_csr(At)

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
        """The map read back at the samples: ``A @ cell_data`` (shape (N,)).

        Cells with NaN contribute NaN; samples with no valid position give 0.
        """
        if isinstance(cell_data, torch.Tensor):
            x = cell_data.to(self.device, self.dtype).reshape(-1, 1)
            return (self._A @ x).reshape(-1)
        return self.matrix @ np.asarray(cell_data, dtype=np.float64)

    # ------------------------------------------------------------------
    def _solve(self, s, w, lam, tol, max_iter):
        """Damped weighted fit around the weighted cell mean; returns m, support."""
        A, At = self._A, self._At
        sup = (At @ w[:, None]).reshape(-1)
        supported = sup > 0
        m_ref = torch.zeros(self.K, dtype=self.dtype, device=self.device)
        m_ref[supported] = (At @ (w * s)[:, None]).reshape(-1)[supported] / sup[supported]
        r = s - (A @ m_ref[:, None]).reshape(-1)
        mask = supported.to(self.dtype)
        b = (At @ (w * r)[:, None]).reshape(-1) * mask
        # diag(A^T W A) sets the scale of the damping
        Asq = torch.sparse_csr_tensor(
            self._At.crow_indices(), self._At.col_indices(), self._At.values() ** 2,
            size=self._At.shape,
            check_invariants=False,
        )
        diag = (Asq @ w[:, None]).reshape(-1)
        lam_eff = float(lam) * (diag[supported].mean().item() if bool(supported.any()) else 1.0)

        def op(x):
            return ((At @ (w * (A @ x[:, None]).reshape(-1))[:, None]).reshape(-1) + lam_eff * x) * mask

        x = torch.zeros_like(b)
        res = b.clone()
        pdir = res.clone()
        rr = torch.dot(res, res)
        bnorm = torch.sqrt(torch.dot(b, b)).item()
        niter = 0
        if bnorm > 0:
            for niter in range(1, max_iter + 1):
                Ap = op(pdir)
                alpha = rr / torch.dot(pdir, Ap)
                x = x + alpha * pdir
                res = res - alpha * Ap
                rr_new = torch.dot(res, res)
                if math.sqrt(rr_new.item()) <= tol * bnorm:
                    rr = rr_new
                    break
                pdir = res + (rr_new / rr) * pdir
                rr = rr_new
        rel = math.sqrt(rr.item()) / bnorm if bnorm > 0 else 0.0
        return m_ref + x, supported, niter, rel

    def _fill_corners(self, m: np.ndarray, supported: np.ndarray) -> np.ndarray:
        """Unconstrained path cells: linear interpolation along the path."""
        nu, nrun, ng = self._node_unknown, self._node_run, self._node_g
        nsup = supported[nu]
        val = np.full(nu.size, np.nan)
        for r in np.unique(nrun):
            sel = np.flatnonzero(nrun == r)
            known = sel[nsup[sel]]
            if known.size == 0:
                continue
            val[sel] = np.interp(ng[sel], ng[known], m[nu[known]])
        out = m.copy()
        hole = ~supported
        if hole.any():
            tot = np.bincount(nu, weights=np.nan_to_num(val), minlength=self.K)
            cnt = np.bincount(nu, weights=np.isfinite(val).astype(float), minlength=self.K)
            with np.errstate(invalid="ignore", divide="ignore"):
                filled = tot / cnt
            out[hole] = filled[hole]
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
    ) -> ResampleResults[T_Array]:
        """Fit the path cells to the samples.

        Parameters
        ----------
        values : array-like, shape (N,)
            Sample values. NaN samples get a zero weight.
        lam : float
            Damping of the correction around the weighted cell mean,
            relative to the mean diagonal of ``A^T W A``.
        weights : array-like, shape (N,), optional
            Sample weights; 0 leaves a sample out (for example a sample
            flagged by the product).
        robust : {None, "huber"}
            ``"huber"``: iteratively reweighted fit against spikes.
        tol, max_iter : conjugate-gradient stopping (relative residual).
        robust_iter : number of reweighting passes with ``robust``.

        Returns
        -------
        ResampleResults
            ``cell_data`` (K,) on ``cell_ids``; NaN on the cells of runs with
            no weighted sample. ``cg_niters`` and ``cg_residual_norms`` give
            the last solve.
        """
        is_torch = isinstance(values, torch.Tensor)
        s = torch.as_tensor(_as_numpy(values), dtype=self.dtype).reshape(-1).to(self.device)
        if s.numel() != self.N:
            raise ValueError(f"values has {s.numel()} samples, the operator {self.N}")
        if weights is None:
            w = torch.ones_like(s)
        else:
            w = torch.as_tensor(_as_numpy(weights), dtype=self.dtype).reshape(-1).to(self.device)
            if w.numel() != self.N:
                raise ValueError("weights must have the same size as values")
            if bool((w < 0).any()):
                raise ValueError("weights must be non-negative")
        finite = torch.isfinite(s)
        w = torch.where(finite, w, torch.zeros_like(w))
        s = torch.where(finite, s, torch.zeros_like(s))
        if robust not in (None, "huber"):
            raise ValueError("robust must be None or 'huber'")

        m, supported, niter, rel = self._solve(s, w, lam, tol, max_iter)
        if robust == "huber":
            for _ in range(int(robust_iter)):
                e = s - (self._A @ m[:, None]).reshape(-1)
                on = w > 0
                if not bool(on.any()):
                    break
                eo = e[on]
                sigma = 1.4826 * torch.median(torch.abs(eo - torch.median(eo))).item()
                if sigma <= 0:
                    break
                c = _HUBER_K * sigma
                h = torch.where(torch.abs(e) <= c, torch.ones_like(e), c / torch.abs(e))
                m, supported, niter, rel = self._solve(s, w * h, lam, tol, max_iter)

        m_np = m.cpu().numpy()
        sup_np = supported.cpu().numpy()
        out = self._fill_corners(m_np, sup_np)
        self.supported = sup_np

        if is_torch:
            cell_data = torch.as_tensor(out, dtype=self.dtype, device=self.device)
            cell_ids = torch.as_tensor(self.cell_ids, device=self.device)
            niters = torch.tensor([niter])
            norms = torch.tensor([rel])
        else:
            cell_data, cell_ids = out, self.cell_ids.copy()
            niters, norms = np.array([niter]), np.array([rel])
        return ResampleResults(
            cell_data=cell_data, cell_ids=cell_ids, cg_residual_norms=norms, cg_niters=niters
        )
