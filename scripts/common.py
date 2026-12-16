import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "external" / "TimeFormer"
PIN = "d085f21c0d00af98dd7b9693b22541f73956f0ca"
URL = "https://github.com/PatrickDDj/TimeFormer-Code.git"


def command(args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True, stderr=subprocess.STDOUT).strip()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_external():
    commit = command(["git", "rev-parse", "HEAD"], EXTERNAL)
    if commit != PIN:
        raise RuntimeError(f"Expected TimeFormer {PIN}; found {commit}. Run bootstrap_repo.py.")
    status = command(["git", "status", "--porcelain", "--untracked-files=no"], EXTERNAL)
    if status:
        raise RuntimeError(
            "TimeFormer has tracked edits. Establish the clean T baseline first.\n" + status
        )
    return commit


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, value):
        self.terminal.write(value)
        self.log.write(value)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return False
