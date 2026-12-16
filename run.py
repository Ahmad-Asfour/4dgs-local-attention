import argparse
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".envs/timeformer/bin/python"
CATALOG = json.loads((ROOT / "scenes.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=sorted(CATALOG))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--storage", type=Path, required=True, help="Persistent backup and dataset cache directory")
    parser.add_argument("--full", action="store_true", help="40k steps per model and held-out evaluation")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**31:
        parser.error("Seed must be in [0, 2**31).")
    if not args.dry_run and not PYTHON.is_file():
        parser.error("First run bash scripts/setup_colab.sh on a Linux GPU machine.")
    store = args.storage.expanduser().resolve()
    spec = CATALOG[args.scene]
    source = ROOT / "data" / spec["dataset"] / spec["folder"]
    hyper = spec["dataset"] == "HyperNeRF"
    cache = "hyper-local-v1" if hyper else "local-scenes-v1"
    name = "4DGS-Local-v2"
    rel = Path() if args.full else Path("smoke")
    rel = rel / args.scene / f"seed{args.seed}"
    suite = ROOT / "experiments" / name / rel
    backup = store / "4DGS-results" / name / rel
    if suite == backup or suite in backup.parents or backup in suite.parents:
        parser.error("Choose a backup location separate from the training directory.")

    def run(script, *arguments):
        cmd = [str(PYTHON), "-B", "-u", "scripts/" + script] + list(map(str, arguments))
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)

    run("scenes.py", args.scene, store / "4DGS-data" / cache)
    flags = [] if args.full else ["--smoke"]
    run("prepare_base.py", "--source", source, "--suite", suite, "--backup", backup,
        "--seed", args.seed, "--resolution", 2 if hyper else 1, *flags)
    run("train_base.py", "--suite", suite, "--variant", "T")
    if not args.full:
        run("train_base.py", "--suite", suite, "--variant", "T+L", "--stop-after", 100)
    run("train_base.py", "--suite", suite, "--variant", "T+L")
    if args.full:
        run("paired.py", suite)
    elif not args.dry_run:
        summary = suite / "runs/TL/checkpoints/iteration_00000200/training_summary.json"
        if not json.loads(summary.read_text())["local_nonzero_gradient_observed"]:
            raise RuntimeError("The local block received no nonzero gradients.")
        print("Both smoke runs and the local gradient check passed.")
    print("Backup path", backup)


if __name__ == "__main__":
    main()
