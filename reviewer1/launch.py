"""Preview by default. --execute runs only missing Reviewer 1 jobs, one seed at a time."""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from checks import p
from plan import pending


def run(models, execute):
    if Path.cwd().resolve() != p.ROOT:
        raise RuntimeError("Change to the v4 repository root")
    if execute:
        import preflight
        preflight.verify(local=True)

    def step(args):
        cmd = [sys.executable, "-u", "reviewer1/server.py", *args]
        print(shlex.join(cmd), flush=True)
        if execute:
            subprocess.run(cmd, check=True)

    for key in models:
        # Always revalidate prior splits and finish interrupted cleanup before allocating.
        step(["screen", key])
        for seed in p.CALIB_SEEDS:
            cleanup = ["cleanup", key, "--seed", str(seed)]
            if (p.ROOT/"reviewer1_runs"/"states"/key/str(seed)).exists():
                step(cleanup)
            for stage in ("allocation", "structured", "mcq"):
                for job in pending(key, stage, [seed]):
                    step(job)
            step([*cleanup, "--require-complete"])
    print("Reviewer 1 inference verified." if execute else
          "Preview only. Alternate allocations are resolved after each screen.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", nargs="+", choices=p.MODEL_SPECS, default=list(p.MODEL_SPECS))
    cli.add_argument("--execute", action="store_true", help="Check frozen inputs, then run the plan")
    args = cli.parse_args()
    if len(set(args.models)) != len(args.models):
        cli.error("Specify each model only once")
    run(args.models, args.execute)
