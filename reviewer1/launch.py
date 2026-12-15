"""Preview by default. --execute runs only missing Reviewer 1 jobs, one seed at a time."""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from checks import OUT, p, read
from plan import pending


def retained_seeds(key):
    """Snapshot before any child starts, so a resumed seed never loses old files."""
    from state_cleanup import PENDING
    return {seed for seed in p.CALIB_SEEDS
            if any((OUT / "states" / key / str(seed)).glob("*.pt"))
            or any(read(path)["action"] == PENDING for path in
                   (OUT / "lifecycle_receipts" / key / str(seed)).glob("*.json"))}


def run(models, execute, *, preserve_existing=False):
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
        keep = retained_seeds(key) if preserve_existing else set()
        if keep:
            print(f"[resume] {key} retaining states for seeds {sorted(keep)}", flush=True)
        # Screen spans all three seeds. Defer reclamation to the per-seed checks
        # if even one previously existing tensor or pending receipt is protected.
        step(["screen", key] + (["--keep-states"] if keep else []))
        for seed in p.CALIB_SEEDS:
            cleanup = ["cleanup", key, "--seed", str(seed)]
            if seed in keep:
                cleanup.append("--dry-run")
            if (OUT / "states" / key / str(seed)).exists():
                step(cleanup)
            for stage in ("allocation", "structured", "mcq"):
                for job in pending(key, stage, [seed]):
                    step([*job, "--keep-states"] if seed in keep else job)
            step([*cleanup, "--require-complete"])
    print("Reviewer 1 inference verified." if execute else
          "Preview only. Alternate allocations are resolved after each screen.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", nargs="+", choices=p.MODEL_SPECS, default=list(p.MODEL_SPECS))
    cli.add_argument("--execute", action="store_true", help="Check frozen inputs, then run the plan")
    cli.add_argument("--preserve-existing", action="store_true",
                     help="Verify only, never delete states in seeds with pre-existing tensors or pending receipts")
    args = cli.parse_args()
    if len(set(args.models)) != len(args.models):
        cli.error("Specify each model only once")
    run(args.models, args.execute, preserve_existing=args.preserve_existing)
