"""CPU replay of the regional operator from the optional #146 NPZ cache.

Generate the cache using reproduce_issue_114_pangeo.py --save-inputs inputs.npz.
Only summary metrics are written; third-party arrays stay in the local cache.
"""
import argparse
import json
from pathlib import Path
import time
import warnings

import numpy as np
import torch

from healpix_resample import CloughTocherResampler
from healpix_resample.clough_tocher import InsufficientHaloWarning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-npz", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--level", type=int, default=11)
    parser.add_argument("--halo-resolutions", type=float, default=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.input_npz) as inputs:
        lon, lat, values, ids = (inputs[name] for name in ("lon", "lat", "values", "cell_ids"))
    rows = np.unique(np.minimum([0, 21, 24, 100], len(values) - 1))
    started = time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InsufficientHaloWarning)
        op = CloughTocherResampler(lon, lat, level=args.level, ellipsoid="sphere",
                                   regional=True, halo_resolutions=args.halo_resolutions,
                                   out_cell_ids=ids, device="cpu", verbose=False)
        result = op.resample(values[rows])
    diagnostics = op.regional_diagnostics
    report = dict(dataset="Reconstructed Pangeo-FISH #277 tide inputs",
                  samples=op.N, output_cells=op.K, selected_hour_indices=rows.tolist(),
                  covered=int(diagnostics["covered"].sum()),
                  halo_supported=int(diagnostics["halo_supported"].sum()),
                  halo_resolutions=diagnostics["halo_resolutions"],
                  halo_angle_rad=diagnostics["halo_angle_rad"],
                  region_level=diagnostics["region_level"],
                  charts_built=len(op._regional_model.patches),
                  construction_and_four_rows_seconds=time.monotonic() - started,
                  sparse_nonzero=op.M.values().numel(),
                  uncovered_nan=bool(np.isnan(result.cell_data[:, ~diagnostics["covered"]]).all()),
                  finite_covered=bool(np.isfinite(result.cell_data[:, diagnostics["covered"]]).all()),
                  minimum_covered=float(np.nanmin(result.cell_data)),
                  torch=torch.__version__, numpy=np.__version__,
                  warning_messages=[str(w.message) for w in caught if isinstance(w.message, InsufficientHaloWarning)])
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
