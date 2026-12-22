"""Read-only PSF convergence assessment; never changes a solver iterate."""
import warnings
import math

import torch


class PSFConvergenceWarning(RuntimeWarning):
    """A PSF solver stage failed its numerical convergence checks."""


def _norm(value, weight):
    squared = value.double().square()
    if weight is not None:
        squared = squared * weight.double()
    return squared.sum(dim=-1).sqrt().reshape(-1)


def cg_convergence(A_mv, b, x, history, weight, tol, niters, max_iter,
                   stop_reason, bad_curvature, roundoff_scale=None):
    """Assess fresh residuals with a scale-aware 32-epsilon roundoff allowance."""
    ax = A_mv(x)
    residual = _norm(b.double() - ax.double(), weight)
    limit = float(tol) * _norm(b, weight)
    limit += 32 * torch.finfo(b.dtype).eps * (_norm(b, weight) + _norm(ax, weight))
    if roundoff_scale is not None:
        limit += 32 * torch.finfo(b.dtype).eps * _norm(roundoff_scale, weight)
    hist = history.reshape(history.shape[0], -1)
    finite = (torch.isfinite(x).all(dim=-1).reshape(-1)
              & torch.isfinite(b).all(dim=-1).reshape(-1)
              & torch.isfinite(ax).all(dim=-1).reshape(-1)
              & torch.isfinite(hist).all(dim=0)
              & torch.isfinite(residual) & torch.isfinite(limit))
    accepted = finite & (residual <= limit)
    bad = ~accepted
    growth = torch.zeros_like(bad)
    if hist.shape[0] >= 4:
        # CG residuals need not decrease monotonically. Require deterioration
        # across the final three iterates, and reject it only if the fresh
        # residual also fails. A transient rise during a successful solve is OK.
        growth = bad & finite & (hist[-3:].amin(dim=0) > 10 * hist.amin(dim=0))
    return {
        "reasons": {
            "nonfinite": ~finite,
            "breakdown": bad & finite & ((stop_reason == "breakdown") | bad_curvature.reshape(-1)),
            "iteration_limit": bad & finite & (niters >= max_iter),
            "residual_growth": growth,
            "unconverged": bad & finite & (stop_reason not in ("breakdown", "iteration_limit")),
        },
        "residual": residual, "limit": limit,
    }


def bounded_convergence(b, x, residual, lower, upper, kkt_tol, n_outer, max_outer, roundoff_scale=None):
    """Projected gradient/KKT check, not an unconstrained residual test."""
    pg = torch.where(x <= lower, residual.clamp(min=0),
                     torch.where(x >= upper, residual.clamp(max=0), residual))
    pg = torch.where(lower == upper, torch.zeros_like(pg), pg)
    norm = pg.double().abs().amax(dim=-1)
    ax = b - residual
    allowance = 32 * torch.finfo(b.dtype).eps * (b.double().abs().amax(dim=-1)
                                                + ax.double().abs().amax(dim=-1))
    limit = kkt_tol.reshape(-1).double() + allowance
    if roundoff_scale is not None:
        limit += 32 * torch.finfo(b.dtype).eps * roundoff_scale.double().abs().amax(dim=-1)
    finite = (torch.isfinite(x).all(-1) & torch.isfinite(residual).all(-1)
              & torch.isfinite(norm) & torch.isfinite(limit))
    feasible = ((x >= lower) & (x <= upper)).all(-1)
    bad = ~finite | ~feasible | (norm > limit)
    return {"reasons": {"nonfinite": ~finite,
                        "kkt_not_satisfied": bad & finite,
                        "outer_iteration_limit": bad & finite & (n_outer >= max_outer)},
            "residual": norm, "limit": limit}


class PSFConvergenceMonitor:
    """Collect failures from all PSF subsolves and warn once per public call."""
    def __init__(self, requested_tol, effective_tol, max_iter, max_outer):
        self.requested_tol = requested_tol
        self.effective_tol = effective_tol
        self.max_iter = max_iter
        self.max_outer = max_outer
        self.entries = []
        # appended to the warning when a bounded stage failed (#182): set by
        # the caller for an undamped bounded fit
        self.bounded_hint = None

    def add(self, info, stage, rows, active_rows=None):
        if "convergence" in info:
            self.entries.append((stage, info["convergence"], rows, active_rows))
        for stats in info.get("cg_diagnostics", []):
            self.entries.append((stage + ".cg", stats, rows, active_rows))
        if "bounded_convergence" in info:
            self.entries.append((stage + ".kkt", info["bounded_convergence"], rows, active_rows))

    def field(self, values, rows):
        finite = torch.isfinite(values).all(dim=-1)
        self.entries.append(("output", {"reasons": {"nonfinite": ~finite},
                                        "residual": torch.zeros_like(finite, dtype=torch.float64),
                                        "limit": torch.zeros_like(finite, dtype=torch.float64)}, rows, None))

    def _constraint_metrics(self, actual, target, magnitude):
        residual = (actual.double() - target.double()).abs().reshape(-1)
        limit = (float(self.effective_tol) * target.double().abs()
                 + 32 * torch.finfo(actual.dtype).eps * (target.double().abs() + magnitude.double())).reshape(-1)
        finite = torch.isfinite(residual) & torch.isfinite(limit)
        return residual, limit, finite

    def needs_constraint(self, actual, target, magnitude):
        residual, limit, finite = self._constraint_metrics(actual, target, magnitude)
        return ~finite | (residual > limit)

    def constraint(self, actual, target, magnitude, rows):
        residual, limit, finite = self._constraint_metrics(actual, target, magnitude)
        self.entries.append(("conservation.constraint", {
            "reasons": {"nonfinite": ~finite, "constraint_not_satisfied": finite & (residual > limit)},
            "residual": residual, "limit": limit}, rows, None))

    def warn(self):
        groups = {}
        for stage, stats, rows, active_rows in self.entries:
            original = rows.detach().cpu().reshape(-1).tolist()
            active = ([True] * len(original) if active_rows is None
                      else active_rows.detach().cpu().reshape(-1).tolist())
            residual = stats["residual"].detach().cpu().reshape(-1).tolist()
            limits = stats["limit"].detach().cpu().reshape(-1).tolist()
            for reason, mask in stats["reasons"].items():
                for i, failed in enumerate(mask.detach().cpu().reshape(-1).tolist()):
                    if not failed:
                        continue
                    # A conservation direction may be shared by all batch rows.
                    affected = ([row for row, needed in zip(original, active) if needed]
                                if len(residual) == 1 else ([original[i]] if active[i] else []))
                    if not affected:
                        continue
                    group = groups.setdefault((stage, reason), {"rows": set(), "count": 0,
                                                                "residual": 0., "limit": 0.})
                    group["rows"].update(affected)
                    group["count"] += 1
                    group["residual"] = (float("nan") if math.isnan(residual[i]) or math.isnan(group["residual"])
                                         else max(group["residual"], residual[i]))
                    group["limit"] = (float("nan") if math.isnan(limits[i]) or math.isnan(group["limit"])
                                      else max(group["limit"], limits[i]))
        if not groups:
            return
        details = []
        for (stage, reason), group in list(groups.items())[:12]:
            rows = sorted(group["rows"])
            display = str(rows[:10]) + (f" (+{len(rows)-10} more)" if len(rows) > 10 else "")
            details.append(f"{stage}: {reason}, rows={display}, failed_checks={group['count']}, "
                           f"residual={group['residual']:.6g}, limit={group['limit']:.6g}")
        if len(groups) > 12:
            details.append(f"{len(groups)-12} additional stage/reason groups")
        hint = ""
        if self.bounded_hint and any(stage.startswith("bounded") for stage, _ in groups):
            hint = " " + self.bounded_hint
        warnings.warn(
            f"PSF convergence checks failed (requested_tol={self.requested_tol}, "
            f"effective_tol={self.effective_tol}, max_iter={self.max_iter}, "
            f"max_outer={self.max_outer}): " + "; ".join(details)
            + ". Returned values are unchanged by diagnostics. Numerical convergence does not certify physical validity."
            + hint,
            PSFConvergenceWarning, stacklevel=5,
        )
