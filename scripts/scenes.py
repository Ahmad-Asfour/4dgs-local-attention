import sys, json, zipfile, argparse, time, urllib.request
from pathlib import Path
from common import ROOT, EXTERNAL, sha256
from experiment import (
    check_drive,
    copy_verified,
    fingerprint,
    archive_incomplete,
    sync_bundle,
    verify_bundle,
)
import numpy as np

sys.path[:0] = [str(ROOT), str(EXTERNAL)]


def read(p):
    return json.loads(Path(p).read_text())


CAT = read(ROOT / "scenes.json")
URL = "https://github.com/JokerYan/NeRF-DS/releases/download/v0.1-pre-release/NeRF-DS.dataset.zip"


def required(split):
    train, test = split["train_ids"], split["val_ids"]
    assert len(set(train + test)) == len(train) + len(test)
    assert all(Path(f).name == f and f not in (".", "..") for f in train + test)
    main = ["dataset.json", "points.npy", "scene.json", "metadata.json"] + [
        item for f in train + test for item in ("camera/" + f + ".json", "rgb/1x/" + f + ".png")
    ]
    return main, ["mask/1x/" + f + ".png.png" for f in test]


def inspect_scene(source):
    source = Path(source)
    if source.parent.name == "HyperNeRF":
        import hypernerf
        return hypernerf.inspect_scene(source)
    expected = next(item for item in CAT.values() if item["folder"] == source.name)
    assert source.parent.name == "NeRF-DS"
    split = read(source / "dataset.json")
    main, masks = required(split)
    for group, files in [("main", main), ("masks", masks)]:
        if fingerprint({f: sha256(source / f) for f in files}) != expected[group]:
            raise IOError(f"{source.name} {group} differ from the validated NeRF-DS v0.1 release")
    train, test = split["train_ids"], split["val_ids"]
    meta = read(source / "metadata.json")
    assert len(train) == len(test) == expected["n"] and all(
        meta[i]["time_id"] == meta[j]["time_id"] for i, j in zip(train, test)
    )
    return dict(
        scene=source.name,
        dataset_sha256=expected["main"],
        mask_sha256=expected["masks"],
        train_ids=train,
        test_ids=test,
        train_count=len(train),
        test_count=len(test),
        point_count=len(np.load(source / "points.npy", allow_pickle=False)),
        width=expected["size"][0],
        height=expected["size"][1],
    )


def download(archive):
    if archive.is_file():
        return
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_suffix(archive.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(URL, headers={"Range": f"bytes={offset}-"} if offset else {})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206:
            offset = 0
        elif not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise IOError("Server resumed at an unexpected offset")
        size = int(response.headers.get("Content-Length", 0))
        total = offset + size if size else 0
        downloaded = offset
        last = time.monotonic()
        with partial.open("ab" if offset else "wb") as stream:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                stream.write(chunk)
                downloaded += len(chunk)
                if time.monotonic() - last > 3:
                    print(
                        f"Dataset download: {downloaded / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True
                    )
                    last = time.monotonic()
    if total and downloaded != total:
        raise IOError("Dataset download incomplete; rerun to resume")
    if not zipfile.is_zipfile(partial):
        raise IOError("Downloaded file is not a ZIP archive")
    partial.replace(archive)


def data_view(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if item.name.lower() == "points3d.ply":
            continue
        target = destination / item.name
        if target.is_symlink() and target.resolve() == item.resolve():
            continue
        target.symlink_to(item.resolve(), target_is_directory=item.is_dir())
    return destination


def load_cameras(source, manifest, split, args):
    if "interior_ids" in manifest:
        import hypernerf
        return hypernerf.load_cameras(source, manifest, split, args)
    from scene.dataset_readers import readNerfiesCameras
    from utils.camera_utils import cameraList_from_camInfos

    if split not in ("train", "test"):
        raise ValueError(split)
    infos, n, _, _ = readNerfiesCameras(str(source))
    chosen = infos[:n] if split == "train" else infos[n:]
    if [c.image_name for c in chosen] != manifest[split + "_ids"]:
        raise ValueError("Upstream camera order and official IDs disagree")
    if split == "test":
        chosen.sort(key=lambda c: (c.fid, c.image_name))
    args.data_device, args.load2gpu_on_the_fly = "cpu", True
    cams = cameraList_from_camInfos(chosen, 1.0, args)
    if any((c.image_width, c.image_height) != (manifest["width"], manifest["height"]) for c in cams):
        raise ValueError("Expected full-resolution matched cameras")
    return cams


def restore(local, remote, expected=None):
    """Restore only manifest-committed data. Never use a half copied directory."""
    if (local / "manifest.json").is_file():
        verify_bundle(local, expected)
        sync_bundle(local, remote)
    elif (remote / "manifest.json").is_file():
        verify_bundle(remote, expected)
        archive_incomplete(local)
        sync_bundle(remote, local)
    else:
        return False
    return True


def fetch(scene, cache):
    if CAT[scene]["dataset"] == "HyperNeRF":
        import hypernerf
        return hypernerf.fetch(scene, cache)
    name = CAT[scene]["folder"]
    target = ROOT / "data" / "NeRF-DS" / name
    check_drive(cache)
    saved = cache / (name + "-v1.zip")
    archive = ROOT / "downloads/NeRF-DS.dataset.zip"
    local = archive.parent / saved.name
    archive.parent.mkdir(parents=True, exist_ok=True)
    try:
        info = inspect_scene(target)
    except (ValueError, FileNotFoundError, IOError, AssertionError):
        packed = archive
        if saved.exists():
            copy_verified(saved, local)
            packed = local
        else:
            download(archive)
        with zipfile.ZipFile(packed) as z:
            ids = json.loads(z.read(name + "/dataset.json"))
            main, mask = required(ids)
            for f in main + mask:
                dst = target / f
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(dst.suffix + ".partial")
                tmp.write_bytes(z.read(name + "/" + f))
                tmp.replace(dst)
        info = inspect_scene(target)
    if not saved.exists():
        main, mask = required(read(target / "dataset.json"))
        with zipfile.ZipFile(local, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for f in main + mask:
                z.write(target / f, name + "/" + f)
        copy_verified(local, saved)
    print(name, "verified", info["train_count"], "pairs and", info["point_count"], "initial points")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("scene", choices=list(CAT))
    cli.add_argument("cache", type=Path)
    a = cli.parse_args()
    fetch(a.scene, a.cache)
