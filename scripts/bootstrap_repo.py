import subprocess
from common import ROOT, EXTERNAL, PIN, URL, check_external


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


if __name__ == "__main__":
    if not EXTERNAL.exists():
        EXTERNAL.parent.mkdir(exist_ok=True)
        run("git", "clone", URL, str(EXTERNAL))
        run("git", "-C", str(EXTERNAL), "checkout", PIN)
    check_external()
    run("git", "-C", str(EXTERNAL), "submodule", "update", "--init", "--recursive")
    check_external()
    print("Public TimeFormer checkout pinned:", PIN)
