"""Fresh-process masked-fit timing and memory measurements on explicit code roots.

Synthetic results are engineering measurements, not real-swath validation.
An optional --compare-root can point at a production checkout. Each worker
imports that root explicitly and reports its path and Git revision.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def worker(args):
    import importlib.metadata
    import time
    import numpy as np
    import torch
    import healpix_resample
    from healpix_resample import PSFResampler

    imported=Path(healpix_resample.__file__).resolve()
    if args.root.resolve() not in imported.parents:
        raise RuntimeError(f"Imported {imported}, expected code under {args.root}")
    torch.set_num_threads(1)
    if args.device=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but hardware is unavailable")
        torch.cuda.reset_peak_memory_stats()
    def synchronize():
        if args.device=="cuda":torch.cuda.synchronize()
    side=args.side
    x,y=(a.ravel()*500 for a in np.meshgrid(np.arange(side),np.arange(side)))
    radius=6371000.
    lon=3+np.degrees(x/(radius*np.cos(np.radians(45))))
    lat=45+np.degrees(y/radius)
    values=300+5*np.sin(x/(side*500))*np.cos(y/(side*500))
    batch=np.broadcast_to(values,(args.batch,len(values))).copy()
    if args.worker=="masked":batch[-1,x>np.median(x)]=np.nan
    synchronize();start=time.perf_counter()
    op=PSFResampler(lon,lat,level=14,Npt=14,sigma_m=700,threshold=.1,
                    device=args.device,dtype=torch.float32,verbose=False)
    synchronize();construction=time.perf_counter()-start
    paths={"plain":{},"jacobi":{"jacobi":True},"conservative":{"conservative":True},
           "combined":{"jacobi":True,"conservative":True,"clip":("input","input")}}
    timings=[]
    for _ in range(args.repeats):
        synchronize();start=time.perf_counter()
        result=op.resample(batch,lam=.1,tol=1e-7,max_iter=300,**paths[args.path])
        synchronize();timings.append(time.perf_counter()-start)
    try:
        import resource
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes=int(rss*(1 if sys.platform=="darwin" else 1024))
    except ImportError:
        rss_bytes=None
    revision=subprocess.check_output(["git","-C",str(args.root),"rev-parse","HEAD"],text=True).strip()
    return {"mode":args.worker,"path":args.path,"root":str(args.root.resolve()),
            "imported_module":str(imported),"git_revision":revision,
            "device":args.device,"torch_threads":torch.get_num_threads(),
            "samples":op.N,"cells":op.K,"batch":args.batch,"repeats":args.repeats,
            "construction_seconds":construction,"solve_seconds":timings,
            "solve_seconds_median":float(np.median(timings)),
            "process_peak_rss_bytes":rss_bytes,
            "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated() if args.device=="cuda" else None,
            "finite_outputs":int(np.isfinite(result.cell_data).sum()),
            "cg_niters":int(result.cg_niters),
            "versions":{name:importlib.metadata.version(name) for name in ("torch","numpy","scipy","healpix-geo")}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--compare-root",type=Path)
    p.add_argument("--side",type=int,default=100)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--path",choices=["plain","jacobi","conservative","combined"],default="plain")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--output",type=Path)
    p.add_argument("--worker",choices=["full","masked"])
    args=p.parse_args()
    if args.side<2 or args.batch<1 or args.repeats<1:p.error("Need side>=2 and positive batch/repeats")
    if args.worker:
        print(json.dumps(worker(args),allow_nan=False));return
    if args.output is None:p.error("--output is required")
    results=[]
    for root in [args.root]+([args.compare_root] if args.compare_root else []):
        for mode in ("full","masked"):
            env={**os.environ,"PYTHONPATH":str(root.resolve()),"PYTHONUTF8":"1",
                 "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
            cmd=[sys.executable,str(Path(__file__).resolve()),"--worker",mode,"--root",str(root.resolve()),
                 "--side",str(args.side),"--batch",str(args.batch),"--repeats",str(args.repeats),
                 "--path",args.path,"--device",args.device]
            completed=subprocess.run(cmd,env=env,cwd=root,capture_output=True,text=True,encoding="utf-8",check=True)
            results.append(json.loads(completed.stdout))
    report={"measurements":results,"limitations":[
        "Synthetic geometry and one fixed kernel; no real-swath or production-scale claim",
        "Fresh worker process for every root/mask case; median includes first-solve setup costs",
        "RSS is the process high-water mark including interpreter, imports, geometry and solves; not a tensor allocation estimate",
        "RSS is unavailable on Windows; GPU numbers require an actual CUDA run",
        "Different code roots may return different masks/values; timings do not establish numerical equivalence",
        "Settings: float32, level 14, Npt=14, sigma_m=700, threshold=.1, lam=.1, tol=1e-7, max_iter=300"]}
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":main()
