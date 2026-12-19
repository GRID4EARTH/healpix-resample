"""Overlapping spherical charts for the opt-in regional CT operator."""
import math
import warnings

import healpix_geo
import numpy as np
import torch
from scipy.spatial import ConvexHull, Delaunay, QhullError, cKDTree


class InsufficientHaloWarning(RuntimeWarning):
    """Some regional CT queries lack coverage or a full geometric data halo."""


def coordinates(lon, lat):
    """Canonical coordinates, including the physically unique exact poles."""
    lon, lat = np.asarray(lon, dtype=float).reshape(-1), np.asarray(lat, dtype=float).reshape(-1)
    if lon.shape != lat.shape or not np.isfinite(lon).all() or not np.isfinite(lat).all():
        raise ValueError("Regional CT needs matching finite longitude/latitude arrays")
    if np.any(np.abs(lat) > 90):
        raise ValueError("Regional CT latitudes must be in [-90, 90]")
    lon = np.remainder(lon, 360)
    lon = np.where(np.abs(lat) == 90, 0., lon)
    return lon, lat


def xyz(lon, lat):
    from healpix_resample.clough_tocher import _lonlat_to_xyz_np
    result = _lonlat_to_xyz_np(lon, lat)
    # cos(pi/2) is not exactly zero; pole labels must still be identical.
    pole = np.abs(lat) == 90
    result[pole, :2] = 0
    result[pole, 2] = np.sign(lat[pole])
    return result


def angles(points, center):
    return np.arctan2(np.linalg.norm(np.cross(points, center), axis=-1), points @ center)


DIAGNOSTIC_ARRAYS = ("covered", "halo_supported", "patch_count",
                     "nearest_sample_angle_rad", "effective_halo_angle_rad")


def report_halo(diagnostics, stage):
    uncovered = int((~diagnostics["covered"]).sum())
    insufficient = int((diagnostics["covered"] & ~diagnostics["halo_supported"]).sum())
    if uncovered or insufficient:
        warnings.warn(
            f"Regional CT {stage}: {uncovered} uncovered queries (returned as NaN), "
            f"{insufficient} covered queries without a full geometric halo; "
            f"halo=max({diagnostics['halo_resolutions']:g} HEALPix resolutions "
            f"({diagnostics['halo_angle_rad']:.6g} rad), local source spacing) per query: "
            "no contributing chart holds data around the query within that halo, "
            "or the nearest sample is farther than it. No automatic halo expansion. "
            f"Inspect {'regional_inverse_diagnostics' if stage == 'inverse' else 'regional_diagnostics'}; "
            "geometric support is not an accuracy certificate.",
            InsufficientHaloWarning, stacklevel=4,
        )


class RegionalCT:
    """A fixed spherical cover with lazily cached, query-independent charts.

    Chart cores are geodesic disks of radius twice the equivalent-area scale
    at region_level; data extend a further halo beyond each core. Smooth radial
    bumps are multiplied by C1 tapers at the actual source convex-hull edges.
    Thus a chart's contribution vanishes with zero derivative before leaving
    its valid domain. Normalization is continuous wherever total weight > 0.

    Halo support of a query uses the effective halo
    ``h = max(halo_resolutions * output resolution, local source spacing)``,
    where the local source spacing is the angular distance from the query's
    nearest sample to that sample's fourth nearest neighbour (the larger
    spacing of a rectangular grid). A query is halo supported when (a) at
    least one chart that contributes positive weight to it has the whole
    geodesic disk of radius ``h`` around it inside its source hull, so data
    surround the query within the halo; and (b) its nearest sample lies
    within ``h``, so the hull does not merely bridge a data hole. Charts that
    reach the query only through their blending margin do not clear the flag.
    The chart geometry, tapers and interpolated values do not depend on ``h``.
    """
    def __init__(self, lon, lat, level, region_level, halo_resolutions,
                 radius, dtype, device, grad_det_floor_rel):
        self.lon, self.lat = coordinates(lon, lat)
        if len(self.lon) < 3:
            raise ValueError("Regional CT needs at least three source positions")
        if len(np.unique(np.column_stack([self.lon, self.lat]), axis=0)) != len(self.lon):
            raise ValueError("Regional CT needs unique physical source positions, including exact poles")
        if isinstance(region_level, bool) or not isinstance(region_level, (int, np.integer)) or not 1 <= region_level <= 5:
            raise ValueError("region_level must be an integer in [1, 5]")
        if isinstance(halo_resolutions, bool) or not isinstance(halo_resolutions, (int, float)) or not math.isfinite(halo_resolutions) or halo_resolutions <= 0:
            raise ValueError("halo_resolutions must be finite and positive")
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Regional CT radius must be finite and positive")
        self.halo_resolutions = float(halo_resolutions)
        self.halo = self.halo_resolutions * math.sqrt(math.pi / 3) / (2 ** level)
        self.core = 2 * math.sqrt(math.pi / 3) / (2 ** region_level)
        if self.core + self.halo >= math.acos(.05):
            raise ValueError("Regional CT core plus halo exceeds the safe gnomonic hemisphere; use a finer region_level or output level")
        self.radius, self.dtype, self.device = radius, dtype, device
        self.region_level = region_level
        self.grad_det_floor_rel = grad_det_floor_rel
        self.source_xyz = xyz(self.lon, self.lat)
        self.source_tree = cKDTree(self.source_xyz)
        # Local spacing: chord to the fourth nearest neighbour (fewer if the
        # input is tiny), converted to an angle.
        k = min(5, len(self.lon))
        chord = self.source_tree.query(self.source_xyz, k=k)[0][:, k - 1]
        self.source_spacing = 2 * np.arcsin(np.clip(chord / 2, 0, 1))
        # Charts use a spherical indexing cover for both Earth models; the
        # actual output cell positions still use the caller's Earth model.
        ids = np.arange(12 * 4 ** region_level, dtype=np.uint64)
        cl, ca = healpix_geo.nested.healpix_to_lonlat(ids, region_level, ellipsoid="sphere")
        self.center_lon, self.center_lat = coordinates(cl, ca)
        self.centers = xyz(self.center_lon, self.center_lat)
        self.center_tree = cKDTree(self.centers)
        self.patches = {}

    def _patch(self, index):
        if index in self.patches:
            return self.patches[index]
        from healpix_resample.clough_tocher import (
            _gnomonic_tangent_frame, _gnomonic_project, _build_gradient_operators,
        )
        selected = np.array(sorted(self.source_tree.query_ball_point(
            self.centers[index], 2 * math.sin((self.core + self.halo) / 2))), dtype=np.int64)
        selected = selected[np.lexsort((self.lat[selected], self.lon[selected]))]
        patch = None
        if selected.size >= 3:
            t, east, north = _gnomonic_tangent_frame(
                self.center_lon[index:index+1], self.center_lat[index:index+1])
            x, y, _ = _gnomonic_project(self.lon[selected], self.lat[selected], t, east, north, self.radius)
            points = np.column_stack([x, y])
            try:
                tri, hull = Delaunay(points), ConvexHull(points)
            except QhullError:
                pass  # Unusable charts contribute no weights; coverage reports it.
            else:
                pt = torch.as_tensor(points, dtype=self.dtype, device=self.device)
                gradient = _build_gradient_operators(pt, tri, self.device, self.dtype,
                                                     det_floor_rel=self.grad_det_floor_rel)
                # Each projected hull edge is a great-circle halfspace in XYZ.
                equations = hull.equations
                normals = (self.radius * equations[:, :1] * east
                           + self.radius * equations[:, 1:2] * north
                           + equations[:, 2:3] * t)
                normals /= np.linalg.norm(normals, axis=1, keepdims=True)
                patch = (selected, t, east, north, pt, tri, gradient, normals)
        self.patches[index] = patch
        return patch

    @torch.no_grad()
    def matrix(self, lon, lat):
        from healpix_resample.clough_tocher import _gnomonic_project, _assemble_M
        lon, lat = coordinates(lon, lat)
        unique, inverse = np.unique(np.column_stack([lon, lat]), axis=0, return_inverse=True)
        lon, lat = unique[:, 0], unique[:, 1]
        queries = xyz(lon, lat)
        count = len(lon)
        qtree = cKDTree(queries)
        nearest_chord, nearest = self.source_tree.query(queries)
        nearest_angle = 2 * np.arcsin(np.clip(nearest_chord / 2, 0, 1))
        halo = np.maximum(self.halo, self.source_spacing[nearest])
        relevant = sorted({i for group in self.center_tree.query_ball_point(
            queries, 2 * math.sin(self.core / 2)) for i in group})
        total = np.zeros(count)
        supported = np.zeros(count, dtype=bool)
        patch_count = np.zeros(count, dtype=np.int64)
        row_parts, col_parts, value_parts = [], [], []
        unusable = 0
        for index in relevant:
            patch = self._patch(index)
            if patch is None:
                unusable += 1
                continue
            selected, t, east, north, points, tri, gradient, normals = patch
            qi = np.array(sorted(qtree.query_ball_point(self.centers[index],
                                                        2 * math.sin(self.core / 2))), dtype=np.int64)
            x, y, _ = _gnomonic_project(lon[qi], lat[qi], t, east, north, self.radius)
            simplex = tri.find_simplex(np.column_stack([x, y]))
            # Multiplication of smooth edge tapers avoids the nondifferentiable
            # minimum-distance corners of a single "distance to hull" taper.
            weights = np.maximum(1 - (angles(queries[qi], self.centers[index]) / self.core) ** 2, 0) ** 2
            certified = np.ones(len(qi), dtype=bool)
            for normal in normals:
                distance = np.arcsin(np.clip(-(queries[qi] @ normal), -1, 1))
                s = np.clip(distance / self.halo, 0, 1)
                weights *= s * s * (3 - 2 * s)
                certified &= distance >= halo[qi]
            valid = (simplex >= 0) & (weights > 0)
            if not valid.any():
                continue
            qi, weights, certified = qi[valid], weights[valid], certified[valid]
            local = _assemble_M(points, tri, simplex[valid], x[valid], y[valid],
                                len(selected), len(qi), *gradient[2:], self.device, self.dtype).to_sparse_coo().coalesce()
            if not bool(torch.isfinite(local.values()).all()):
                raise RuntimeError("Regional CT produced nonfinite interpolation weights; chart geometry is numerically unresolved")
            ii = local.indices()
            row_parts.append(torch.as_tensor(selected, device=self.device)[ii[0]])
            col_parts.append(torch.as_tensor(qi, device=self.device)[ii[1]])
            value_parts.append(local.values().double() * torch.as_tensor(weights, device=self.device)[ii[1]])
            total[qi] += weights
            supported[qi] |= certified
            patch_count[qi] += 1
        covered = total > 0
        supported &= nearest_angle <= halo
        if row_parts:
            rows, cols = torch.cat(row_parts), torch.cat(col_parts)
            values = torch.cat(value_parts) / torch.as_tensor(total, device=self.device)[cols]
            matrix = torch.sparse_coo_tensor(torch.stack([rows, cols]), values,
                                             (len(self.lon), count), device=self.device).coalesce()
            # Keep zero coefficients out of the stencil: sparse 0 * NaN must
            # not introduce an unrelated missing-data dependency.
            final_values = matrix.values().to(self.dtype)
            nonzero = final_values != 0
            matrix = torch.sparse_coo_tensor(matrix.indices()[:, nonzero],
                                             final_values[nonzero],
                                             matrix.shape, device=self.device).coalesce().to_sparse_csr()
        else:
            matrix = torch.sparse_coo_tensor(torch.empty((2, 0), dtype=torch.long, device=self.device),
                                             torch.empty(0, dtype=self.dtype, device=self.device),
                                             (len(self.lon), count)).coalesce().to_sparse_csr()
        diagnostics = dict(covered=covered, halo_supported=covered & supported,
                           patch_count=patch_count, unusable_charts=unusable,
                           nearest_sample_angle_rad=nearest_angle,
                           effective_halo_angle_rad=halo,
                           halo_resolutions=self.halo_resolutions, halo_angle_rad=self.halo,
                           region_level=self.region_level)
        matrix = matrix.to_sparse_coo().index_select(
            1, torch.as_tensor(inverse, device=self.device)).coalesce().to_sparse_csr()
        for key in DIAGNOSTIC_ARRAYS:
            diagnostics[key] = diagnostics[key][inverse]
        return matrix, diagnostics
