"""PSFResampler on CPU: Rust kernels against the torch code, end to end.

A synthetic patch shaped like a Sentinel-2 tile cut: n x n samples every
10 m, on a grid rotated by 8 degrees (as UTM is against the HEALPix cells),
default settings (float32, Npt=9, the default solver). Prints operator
build, solve and total time per backend, and checks that both backends give
the same cells, links and map.

    python benchmarks/psf_benchmark.py --threads 4 --n 500 --level 19
"""

import argparse
import platform
import time

import numpy as np
import torch

from healpix_resample import PSFResampler
from healpix_resample import _backend

R = 6371000.0


def patch(n, step_m=10.0, lat0=45.0, lon0=5.0, angle_deg=8.0):
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    th = np.radians(angle_deg)
    x = (j * np.cos(th) - i * np.sin(th)) * step_m
    y = (j * np.sin(th) + i * np.cos(th)) * step_m
    lat = lat0 + np.degrees(y / R)
    lon = lon0 + np.degrees(x / (R * np.cos(np.radians(lat))))
    val = np.sin(x / 300.0) * np.cos(y / 170.0)
    return lon.ravel(), lat.ravel(), val.ravel().astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--n", type=int, default=500, help="samples per side")
    p.add_argument("--level", type=int, default=19)
    p.add_argument("--repeat", type=int, default=5, help="best of")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    lon, lat, val = patch(args.n)
    backends = ["torch"] + (["rust"] if _backend._rust is not None else [])
    PSFResampler(lon[:1000], lat[:1000], args.level, backend="torch")  # imports, first calls

    print(f"{lon.size} samples, level {args.level}, {args.threads} CPU threads ({platform.machine()}), "
          f"Rust extension: {'yes' if _backend._rust is not None else 'no'}\n")
    print("| backend | build (s) | solve (s) | total (s) | CG iterations |")
    print("|---|---|---|---|---|")
    res = {}
    for be in backends:
        tb, ts = [], []
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            op = PSFResampler(lon, lat, args.level, backend=be)
            t1 = time.perf_counter()
            out = op.resample(val)
            ts.append(time.perf_counter() - t1)
            tb.append(t1 - t0)
        res[be] = (op, out)
        print(f"| {be} | {min(tb):.3f} | {min(ts):.3f} | {min(tb) + min(ts):.3f} | {int(out.cg_niters)} |")
    if len(res) == 2:
        (a, ra), (b, rb) = res["torch"], res["rust"]
        same = (
            torch.equal(a.cell_ids, b.cell_ids) and torch.equal(a.hi, b.hi) and torch.equal(a.d_m, b.d_m)
            and np.array_equal(np.asarray(ra.cell_data), np.asarray(rb.cell_data), equal_nan=True)
        )
        print(f"\nsame cells, links, distances and map: {same}")


if __name__ == "__main__":
    main()
