"""One Linux batch. Timings are serialized before the two FP16 workers."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from checks import p, read
from deploy import sha
from evidence import require
from phase2 import pin, digest
from timing import summarize

ROOT = p.ROOT/"reviewer1_phase2"/"remaining_v1"
GROUPS = (("gemma2","qwen05"),("smollm","qwen15"))


def run(script,*args,gpu=0):
    cmd=[sys.executable,"-B","-u","reviewer1/"+script,*map(str,args),"--execute"]
    print("GPU",gpu,*cmd,flush=True)
    subprocess.run(cmd,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)))


def verify(folder,key,stage,archive):
    rows=[]
    for name in (["convert"] if stage=="convert" else ["fp16","q4","q5","sg"]):
        method="fp16" if name=="convert" else name
        kind="build_commands" if name=="convert" else "artifacts"
        expected=read(archive/f"manifests/{kind}/{key}/{method}.json")["artifact_sha256"]
        measures=[]
        for i in range(4):
            stem=folder/key/f"{name}_{i}"
            r=read(stem.with_suffix(".json"))
            require((r["model"],r["operation"],r["repeat"],r["warmup"])==(key,name,i,i==0)
                    and r["artifact_sha256"]==expected and r["log_sha256"]==sha(stem.with_suffix(".log")),
                    f"Invalid timing: {stem}")
            if i:
                measures.append(r)
        rows.append(dict(model=key,stage=stage,method=method,**summarize(measures)))
    return rows


def measure(key,stage,a):
    folder=ROOT/"timing"/key/stage
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/"verified.json"
    if receipt.exists():
        attempt=folder/read(receipt)["attempt"]
    else:
        attempt=Path(tempfile.mkdtemp(dir=folder))/"result"
        options=[]
        for field in ("repo","python","artifacts"):
            if getattr(a,field):
                options.extend(["--"+field,getattr(a,field)])
        run("timing.py",a.archive,attempt,"--models",key,"--stage",stage,"--repeats",3,*options)
    rows=verify(attempt,key,stage,a.archive)
    pin(receipt,dict(attempt=str(attempt.relative_to(folder)),rows=rows,
                     files={str(f.relative_to(attempt)):sha(f) for f in attempt.rglob("*")
                            if f.is_file() and f.suffix in (".json",".csv",".log")}))
    return rows


def batch(a):
    errors=[]
    timings=[]
    def attempt(fn,*args):
        try:
            return fn(*args)
        except Exception as e:
            msg=f"{args[:2]} {e}"
            print("FAILED",msg,flush=True)
            errors.append(msg)
    for stage in ("convert","load"):
        for key in p.MODEL_SPECS:
            timings.extend(attempt(measure,key,stage,a) or [])
    if len(timings)==20:
        tmp=ROOT/"timing.csv.tmp"
        with tmp.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(timings[0]))
            writer.writeheader()
            writer.writerows(timings)
        tmp.replace(ROOT/"timing.csv")
    run("sensitivity.py")
    def worker(gpu):
        for key in GROUPS[gpu]:
            attempt(infer,key,gpu)
    def infer(key,gpu):
        run("sensitivity.py","--model",key,gpu=gpu)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(worker,range(2)))
    run("sensitivity.py","--report")
    require(not errors,"Partial batch. Fix failed stages and resume: "+str(errors))
    print("ALL VERIFIED",ROOT/"timing.csv",ROOT.parent/"v2/grid_v1/report",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=Path("experiments/deployment_gguf/outputs"))
    for opt in ("repo","python","artifacts"):
        parser.add_argument("--"+opt,type=Path)
    parser.add_argument("--execute",action="store_true")
    a=parser.parse_args()
    if not a.execute:
        print("Preview: 4 conversions, 16 loads, one warmup plus three repeats each; FP16",GROUPS)
        sys.exit()
    import fcntl
    require(Path.cwd()==p.ROOT,"Run from repository root")
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"batch.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pin(ROOT/"protocol.json",{n:digest(Path(__file__).with_name(n)) for n in
                                  ("remaining.py","timing.py","load_probe.cpp","sensitivity.py")})
        batch(a)
