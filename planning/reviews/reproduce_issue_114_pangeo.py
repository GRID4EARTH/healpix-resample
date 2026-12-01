"""Replay the public PR #277 tide inputs without its negative-value workaround.

Optional analysis dependencies: xarray, pandas, h5netcdf, h5py, tqdm.
See issue-114-pangeo-reproduction.md for downloads and the pinned source commit.
No Pangeo-FISH package import, network access or clipping is performed here.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from numpy.linalg import lstsq
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from tqdm import tqdm

from healpix_resample import BilinearResampler, CloughTocherResampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pangeo-tide-source", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-inputs", type=Path,
                        help="optional local NPZ for the regional replay; do not redistribute model arrays")
    args = parser.parse_args()
    torch.set_num_threads(1)
    names = {"convert_lon_360_to_180", "datalikelihood_tide_only_full_normalized",
             "lssinfit", "tide_behav_extr", "time_step_min", "prepare_pressure",
             "detect_tide", "tide_pdf"}
    source = args.pangeo_tide_source.read_text(encoding="utf-8")
    definitions = [n for n in ast.parse(source).body
                   if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in definitions} != names:
        raise ValueError("The source must contain the pinned PR #277 tide helpers")
    # Execute just the original numerical definitions, avoiding the package's
    # unrelated HMM/storage imports. This is source replay, not a reimplementation.
    namespace = dict(globals(), DT_TARGET=10, TIDE_PARAMS=dict(
        tideFL=10, tideLV=[.42, .85, .6], behavFL=16, behavLV=[.42, .70, .2]))
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(args.pangeo_tide_source), "exec"), namespace)
    paths = {name: args.data_dir / name for name in ("tide.nc", "dst.csv", "tagging_events.csv")}
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    with xr.open_dataset(paths["tide.nc"]) as model:
        data = namespace["convert_lon_360_to_180"](model, {
            "latitude": [47, 55], "longitude": [-7, 5]}).load()
    events = pd.read_csv(paths["tagging_events.csv"]).set_index("event_name")
    frame = pd.read_csv(paths["dst.csv"])
    frame["time"] = pd.to_datetime(frame["time"], utc=True).dt.tz_localize(None)
    start = pd.Timestamp(events.loc["release", "time"]).tz_localize(None)
    stop = pd.Timestamp(events.loc["fish_death", "time"]).tz_localize(None)
    tag = xr.Dataset.from_dataframe(frame.set_index("time").loc[start:stop])
    detected = namespace["detect_tide"](tag, "A19124")
    pdf = namespace["tide_pdf"](detected, data)
    lon, lat = np.meshgrid(data.lon.values, data.lat.values)
    mask = data["mask"].values.astype(bool).ravel()
    ocean_lon, ocean_lat = lon.ravel()[mask].astype(float), lat.ravel()[mask].astype(float)
    values = pdf.pdf.values.reshape(len(pdf.time), -1)[:, mask]
    bilinear = BilinearResampler(lon.ravel().astype(float), lat.ravel().astype(float),
                                level=11, ellipsoid="sphere", threshold=-1,
                                ring_search_max=8, verbose=False)
    ocean_weight = bilinear.resample(mask.astype(float)).cell_data
    reports = []
    for dtype in (torch.float32, torch.float64):
        options = dict(level=11, ellipsoid="sphere", dtype=dtype, verbose=False)
        op = CloughTocherResampler(ocean_lon, ocean_lat, **options)
        result = op.resample(values).cell_data
        equivalent = CloughTocherResampler(ocean_lon % 360, ocean_lat, **options).resample(values)
        np.testing.assert_array_equal(op.cell_ids, equivalent.cell_ids)
        np.testing.assert_allclose(result, equivalent.cell_data, rtol=0, atol=0, equal_nan=True)
        bounded = op.resample(values, clip=(0., None)).cell_data
        np.testing.assert_allclose(bounded, np.maximum(result, 0), rtol=0, atol=0, equal_nan=True)
        _, ci, bi = np.intersect1d(op.cell_ids, bilinear.cell_ids, return_indices=True)
        ci = ci[ocean_weight[bi] >= .5]
        daily = xr.DataArray(result[:, ci], dims=["time", "cells"],
                             coords={"time": pdf.time.values}).resample(time="1D").mean().values
        reports.append(dict(dtype=str(dtype), samples=op.N, cells=op.K,
                            nonfinite=int((~np.isfinite(result)).sum()),
                            minimum=float(np.nanmin(result)), maximum=float(np.nanmax(result)),
                            raw_negative_count=int((result < 0).sum()),
                            ocean_daily_minimum=float(np.nanmin(daily)),
                            longitude_invariance="exact, including missing values",
                            explicit_clip="exact maximum(raw, 0), including missing values"))
    report = dict(pangeo_commit="611bcfab0b4596d8f7b35c9c17148d58607bed43",
                  input_sha256=hashes, source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  torch=torch.__version__, numpy=np.__version__, hours=len(pdf.time),
                  tide_hours=int(pdf.tide_found.sum()), measurements=reports,
                  limitations=["Reconstructed PR #277 run, not the reporter's frozen failing store.",
                               "Raw CT before gap fallback, negative replacement or clipping.",
                               "Ocean summaries exclude land using the wrapper's 0.5 mask threshold.",
                               "Float64 is a precision control, not a positivity guarantee."])
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.save_inputs is not None:
        np.savez_compressed(args.save_inputs, lon=ocean_lon, lat=ocean_lat,
                            values=values, cell_ids=op.get_cell_ids())


if __name__ == "__main__":
    main()
