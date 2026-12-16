"""Timing of ScanResampler on a synthetic orbit.

One orbit of a nadir profiler: ``--n`` samples every ``--spacing`` metres
along an inclined great circle (125 000 samples at 350 m: 20 Hz at about
7 km/s), a smooth signal, with 1 level and with ``--levels`` levels.

    python benchmarks/scan_benchmark.py                    # CPU
    python benchmarks/scan_benchmark.py --device cuda      # CPU and GPU

Prints a Markdown table: operator build, solve with 1 level, solve with all
levels (median of ``--repeat`` runs after a warm-up), per backend.
"""

from __future__ import annotations

import argparse
import platform
import time

import numpy as np
import torch

from healpix_resample import ScanResampler
from healpix_resample.scan import EARTH_RADIUS_M


def orbit(n, spacing_m, lat0=-60.0, lon0=10.0, az_deg=80.0, ground_speed_m_s=7000.0):
    """Ground track of a circular orbit: a great circle in the inertial frame,
    shifted west by the Earth's rotation, so that a track longer than one
    orbit does not pass over the same cells again."""
    d = np.arange(n) * spacing_m / EARTH_RADIUS_M
    az, la0, lo0 = np.radians(az_deg), np.radians(lat0), np.radians(lon0)
    lat = np.arcsin(np.sin(la0) * np.cos(d) + np.cos(la0) * np.sin(d) * np.cos(az))
    lon = lo0 + np.arctan2(np.sin(az) * np.sin(d) * np.cos(la0), np.cos(d) - np.sin(la0) * np.sin(lat))
    a = np.arange(n) * spacing_m
    lon = lon - 2 * np.pi * (a / ground_speed_m_s) / 86164.0
    return np.degrees(lon), np.degrees(lat), a


def timed(fn, repeat):
    fn()  # warm-up
    ts = []
    for _ in range(repeat):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def run(case, device, dtype, levels, repeat, quality, backend="torch"):
    lon, lat, a = case
    t0 = time.perf_counter()
    op = ScanResampler(lon, lat, level=args.level, device=device, dtype=dtype, backend=backend)
    t_build = time.perf_counter() - t0
    sig = np.sin(2 * np.pi * a / 50e3) + 0.3 * np.sin(2 * np.pi * a / 3e3)
    one = sig.astype(np.float32 if dtype == torch.float32 else np.float64)
    many = (one[:, None] * np.linspace(1.0, 2.0, levels)[None, :]).astype(one.dtype)
    # inputs already on the device, as a GPU pipeline would hold them
    one_t = torch.as_tensor(one, device=device)
    many_t = torch.as_tensor(many, device=device)
    t1 = timed(lambda: op.resample(one_t, quality=quality), repeat)
    tL = timed(lambda: op.resample(many_t, quality=quality), repeat)
    return op, t_build, t1, tL


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--n", type=int, default=125_000)
    p.add_argument("--spacing", type=float, default=350.0)
    p.add_argument("--level", type=int, default=15)
    p.add_argument("--levels", type=int, default=200)
    p.add_argument("--device", default="cpu", help="cpu, or cuda to time both")
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--no-quality", action="store_true", help="skip the quality layer")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    dtype = getattr(torch, args.dtype)
    case = orbit(args.n, args.spacing)
    from healpix_resample import scan as _scan

    runs = [("torch", "cpu")]
    if _scan._rust is not None:
        runs.insert(0, ("rust", "cpu"))
    if args.device != "cpu":
        runs.append(("torch", args.device))
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-"
    print(
        f"{args.n} samples every {args.spacing:g} m, level {args.level}, {args.dtype}, "
        f"{args.threads} CPU threads ({platform.processor() or platform.machine()}), GPU: {gpu}, "
        f"quality layer: {'no' if args.no_quality else 'yes'}\n"
    )
    print(f"| backend | K cells | operator build (s) | solve 1 level (s) | solve {args.levels} levels (s) | per level (ms) |")
    print("|---|---|---|---|---|---|")
    ref = None
    diffs = []
    for backend, dev in runs:
        op, tb, t1, tL = run(case, dev, dtype, args.levels, args.repeat, not args.no_quality, backend)
        print(f"| {backend} {dev} | {op.K} | {tb:.2f} | {t1:.3f} | {tL:.2f} | {1e3 * tL / args.levels:.1f} |")
        x = np.sin(case[2] / 7e3).astype(np.float32 if dtype == torch.float32 else np.float64)
        r = op.resample(torch.as_tensor(x, device=dev)).cell_data.cpu().numpy()
        if ref is None:
            ref, ref_name = r, f"{backend} {dev}"
        else:
            ok = np.isfinite(ref)
            rel = np.max(np.abs(r[ok] - ref[ok])) / np.max(np.abs(ref[ok]))
            diffs.append(f"max |{backend} {dev} - {ref_name}| / max |{ref_name}| = {rel:.2e}")
    print("\n" + "\n".join(diffs))
