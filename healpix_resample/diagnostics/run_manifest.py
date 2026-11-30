"""Record file provenance and explicit parameters without claiming an experiment ran."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path


def _file_record(path):
    path=Path(path)
    digest=hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda:source.read(1024*1024),b""):
            digest.update(block)
    return {"path":str(path),"bytes":path.stat().st_size,"sha256":digest.hexdigest()}


def manifest(parameters, inputs, outputs):
    """Hash existing inputs/outputs and record supplied settings and versions.

    Missing files are errors. Settings are supplied by the caller, not inferred
    from static notebook expressions. This function does not run a reconstruction.
    """
    revision=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True)
    versions={}
    for name in ("healpix-resample","healpix-geo","torch","numpy","scipy"):
        try:
            versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name]=None
    result={"kind":"file-provenance","parameters":parameters,
            "git_revision":revision.stdout.strip() if revision.returncode==0 else None,
            "python":platform.python_version(),"platform":platform.platform(),
            "versions":versions,"inputs":[_file_record(p) for p in inputs],
            "outputs":[_file_record(p) for p in outputs],
            "experiment_execution_verified":False}
    json.dumps(result,allow_nan=False)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters",type=Path,required=True,help="JSON with explicit run settings")
    parser.add_argument("--inputs",type=Path,nargs="+",required=True)
    parser.add_argument("--outputs",type=Path,nargs="+",required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    args=parser.parse_args()
    parameters=json.loads(args.parameters.read_text(encoding="utf-8"))
    result=manifest(parameters,args.inputs,args.outputs)
    args.manifest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
