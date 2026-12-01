"""Shared per-row bounds for resampler clipping APIs."""
import math
from typing import Tuple

import torch


def _clip_bounds(clip, y, valid) -> Tuple[torch.Tensor, torch.Tensor]:
    """Turn ``resample(..., clip=(lo, hi))`` into per-row bounds, each (B, 1).

    Each side is ``None`` (not constrained: -inf or +inf), a number, or
    ``"input"`` (the min or max of the row's valid samples).
    """
    if not (isinstance(clip, (tuple, list)) and len(clip) == 2):
        raise ValueError(
            "clip must be None or a pair (lo, hi); use None for a side that "
            f"is not constrained, e.g. clip=(0.0, None). Got {clip!r}."
        )
    B = y.shape[0]
    out = []
    for side, value, fill, reduce in (
        ("lo", clip[0], float("-inf"), torch.amin),
        ("hi", clip[1], float("inf"), torch.amax),
    ):
        if value is None:
            bound = torch.full((B, 1), fill, device=y.device, dtype=y.dtype)
        elif isinstance(value, str):
            if value != "input":
                raise ValueError(
                    f"clip {side} must be None, a number or 'input', got {value!r}."
                )
            masked = torch.where(valid, y, torch.full_like(y, -fill))
            bound = reduce(masked, dim=-1, keepdim=True)
            # a row without valid sample has nothing to bound it: leave it
            # unconstrained (the row is returned as NaN by resample)
            has_data = valid.any(dim=-1, keepdim=True)
            bound = torch.where(has_data, bound, torch.full_like(bound, fill))
        else:
            value = float(value)
            if math.isnan(value):
                raise ValueError(f"clip {side} must not be nan.")
            bound = torch.full((B, 1), value, device=y.device, dtype=y.dtype)
        out.append(bound)
    lo, hi = out
    if bool((lo > hi).any()):
        raise ValueError(f"clip lower bound is above the upper bound: {clip!r}.")
    return lo, hi

