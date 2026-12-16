import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid
from common import ROOT, PIN, sha256

LABELS = {"T": "T", "T+L": "TL"}


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_drive(path):
    path = Path(path)
    drive = Path("/content/drive")
    if (path == drive or drive in path.parents) and not os.path.ismount(drive):
        raise RuntimeError("Mount Google Drive first; refusing a local folder masquerading as Drive")
    path.mkdir(parents=True, exist_ok=True)
    probe = path / (".probe-" + uuid.uuid4().hex)
    try:
        data = os.urandom(64)
        with probe.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if probe.read_bytes() != data:
            raise IOError("Drive write/read probe failed")
    finally:
        probe.unlink(missing_ok=True)


def copy_verified(source, destination):
    source, destination = Path(source), Path(destination)
    expected = sha256(source)
    if destination.is_file() and sha256(destination) == expected:
        return expected
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + ".partial")
    with source.open("rb") as src, temp.open("wb") as dst:
        shutil.copyfileobj(src, dst, 2**20)
        dst.flush()
        os.fsync(dst.fileno())
    if sha256(temp) != expected:
        raise IOError(f"Backup readback failed: {destination}")
    temp.replace(destination)
    return expected


def seal_bundle(folder, identity):
    folder = Path(folder)
    if (folder / "manifest.json").exists():
        raise FileExistsError(f"Immutable bundle already sealed: {folder}")
    files = {}
    for p in sorted(folder.rglob("*")):
        if p.is_symlink():
            raise ValueError("Bundles cannot contain symlinks")
        if p.is_file():
            if p.name.endswith(".partial"):
                raise RuntimeError(f"Unfinished file in bundle: {p}")
            files[p.relative_to(folder).as_posix()] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    dump(folder / "manifest.json", {"identity": identity, "files": files, "sealed_at": time.time()})
    return verify_bundle(folder)


def verify_bundle(folder, expected_identity=None):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    if expected_identity is not None and manifest["identity"] != expected_identity:
        raise ValueError(f"Experiment identity mismatch: {folder}")
    if not manifest["files"]:
        raise ValueError("Empty checkpoint bundle")
    for relative, record in manifest["files"].items():
        p = folder / relative
        if Path(relative).is_absolute() or ".." in Path(relative).parts or p.is_symlink():
            raise ValueError("Unsafe bundle path")
        if not p.is_file() or p.stat().st_size != record["bytes"] or sha256(p) != record["sha256"]:
            raise IOError(f"Missing or corrupted saved file: {p}")
    return manifest


def sync_bundle(source, destination):
    """Manifest is committed LAST. An interrupted copy is never resumable."""
    source, destination = Path(source), Path(destination)
    manifest = verify_bundle(source)
    if (destination / "manifest.json").exists():
        existing = verify_bundle(destination)
        if existing["identity"] != manifest["identity"] or existing["files"] != manifest["files"]:
            raise FileExistsError(f"Different committed bundle already exists: {destination}")
        return destination
    for relative in manifest["files"]:
        copy_verified(source / relative, destination / relative)
    copy_verified(source / "manifest.json", destination / "manifest.json")
    verify_bundle(destination, manifest["identity"])
    return destination


def latest_checkpoint(run):
    choices = sorted(
        p
        for p in (Path(run) / "checkpoints").glob("iteration_*")
        if len(p.name) == 18 and p.name[10:].isdigit() and (p / "manifest.json").is_file()
    )
    return choices[-1] if choices else None


def archive_incomplete(folder):
    """Keep interrupted local output for inspection; never overwrite a commit."""
    folder = Path(folder)
    if folder.exists() and not (folder / "manifest.json").exists():
        folder.rename(folder.with_name(folder.name + ".interrupted-" + uuid.uuid4().hex[:8]))


def cpu_tree(value):
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def save_torch(path, value):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    torch.save(cpu_tree(value), temporary)
    temporary.replace(path)


GAUSSIAN_PARAMETERS = ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity")
GAUSSIAN_BUFFERS = ("max_radii2D", "xyz_gradient_accum", "denom")


def capture_gaussians(model):
    return {
        "parameters": {name: getattr(model, name) for name in GAUSSIAN_PARAMETERS},
        "buffers": {name: getattr(model, name) for name in GAUSSIAN_BUFFERS},
        "active_sh_degree": model.active_sh_degree,
        "spatial_lr_scale": model.spatial_lr_scale,
        "optimizer": model.optimizer.state_dict(),
    }


def restore_gaussians(model, state, args, device="cuda"):
    import torch

    for name, value in state["parameters"].items():
        setattr(model, name, torch.nn.Parameter(value.to(device).requires_grad_(True)))
    model.training_setup(args)
    for name, value in state["buffers"].items():
        setattr(model, name, value.to(device))
    model.active_sh_degree = state["active_sh_degree"]
    model.spatial_lr_scale = state["spatial_lr_scale"]
    model.optimizer.load_state_dict(state["optimizer"])


def capture_rng():
    import random
    import numpy as np
    import torch

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    import random
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])


def seed_all(seed):
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def environment():
    import subprocess
    import sys
    import torch

    return {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory
        if torch.cuda.is_available()
        else None,
        "timeformer_commit": PIN,
        "source_hashes": source_hashes(),
        "pip_freeze": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
    }


def source_hashes():
    return {
        p.relative_to(ROOT).as_posix(): sha256(p)
        for directory in ("extensions", "scripts")
        for p in sorted((ROOT / directory).glob("*"))
        if p.suffix in (".py", ".sh")
    }
