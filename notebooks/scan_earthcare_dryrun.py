"""Dry run of notebooks/scan_earthcare_cpr_atlid.ipynb on fake products.

Writes two small HDF5 files shaped like CPR_NOM_1B and ATL_NOM_1B (synthetic
values, same dataset names as the notebook expects), then executes every code
cell of the notebook with EARTHCARE_INPUT / EARTHCARE_OUTPUT set to local
folders. Usage: python dryrun.py <notebook> <workdir>
"""
import json
import os
import sys

if os.environ.get("HR_SRC"):  # checkout under test first
    sys.path.insert(0, os.environ["HR_SRC"])

import h5py
import matplotlib

matplotlib.use("Agg")
import numpy as np

nb_path, work = sys.argv[1], sys.argv[2]
inp, out = os.path.join(work, "input"), os.path.join(work, "runs", "x-scanresampler-earthcare")
os.makedirs(inp, exist_ok=True)
os.makedirs(out, exist_ok=True)

R = 6371008.8


def track(n, step_m, lat0=-40.0, lon0=20.0, az=-12.0):
    d = np.arange(n) * step_m / R
    a, la, lo = np.radians(az), np.radians(lat0), np.radians(lon0)
    lat = np.arcsin(np.sin(la) * np.cos(d) + np.cos(la) * np.sin(d) * np.cos(a))
    lon = lo + np.arctan2(np.sin(a) * np.sin(d) * np.cos(la), np.cos(d) - np.sin(la) * np.sin(lat))
    return np.degrees(lon), np.degrees(lat), np.arange(n) * step_m


rng = np.random.default_rng(0)
# CPR: 1 km integration every ~500 m, 218 bins
n, nb = 6000, 218
lon, lat, x = track(n, 500.0)
z = np.linspace(-1000, 20000, nb)
refl = 10 * np.sin(x[:, None] / 30e3) * np.exp(-z[None, :] / 8000) - 20 + rng.normal(0, 1.0, (n, nb))
refl[:, :10] = -9999.0  # below the surface: fill value
dop = 2 * np.cos(x[:, None] / 11e3) * np.ones(nb)[None, :]
with h5py.File(os.path.join(inp, "ECA_JXAA_CPR_NOM_1B_20260101T0000_FAKE.h5"), "w") as f:
    g = f.create_group("ScienceData")
    g["latitude"], g["longitude"] = lat, lon
    g["profileTime"] = np.arange(n) * 0.0714
    g["binHeight"] = z
    d = g.create_dataset("radarReflectivityFactor", data=refl.astype(np.float32))
    d.attrs["_FillValue"] = np.float32(-9999.0)
    g["dopplerVelocity"] = dop.astype(np.float32)
# ATLID: every ~280 m, 254 heights
n, nh = 10000, 254
lon, lat, x = track(n, 280.0)
h = np.linspace(-500, 40000, nh)
with h5py.File(os.path.join(inp, "ECA_EXAA_ATL_NOM_1B_20260101T0000_FAKE.h5"), "w") as f:
    g = f.create_group("ScienceData")
    g["latitude"], g["longitude"] = lat, lon
    g["time"] = np.arange(n) * 0.04
    g["sample_altitude"] = h
    for k, s in (("mie", 1e-6), ("rayleigh", 3e-6), ("crosspolar", 2e-7)):
        g[f"{k}_attenuated_backscatter"] = (
            s * (1.5 + np.sin(x[:, None] / 23e3)) * np.exp(-h[None, :] / 9000)
        ).astype(np.float32)

os.environ["EARTHCARE_INPUT"] = inp
os.environ["EARTHCARE_OUTPUT"] = out
nb = json.load(open(nb_path, encoding="utf-8"))
ns = {}
import matplotlib.pyplot as plt

plt.show = lambda *a, **k: plt.close("all")
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    print(f"--- cell {i}")
    exec(compile(src, f"cell{i}", "exec"), ns)
print("DRYRUN-OK")
