
from http.client import IncompleteRead
import sys
import numpy as np
from common import ROOT, EXTERNAL
sys.path[:0] = [str(ROOT), str(EXTERNAL)]
import json
from pathlib import Path, PurePosixPath
import shutil
import time
import urllib.request
import zipfile
from common import sha256
from experiment import check_drive, copy_verified, dump, fingerprint


def read(path):
    return json.loads(Path(path).read_text())

CAT = {k:v for k,v in read(ROOT / "scenes.json").items() if v["dataset"] == "HyperNeRF"}
BASE = "https://github.com/google/hypernerf/releases/download/v0.1/"

def safe_relative(name):
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name:
        raise ValueError(f"Unsafe ZIP member: {name}")
    return p


def selected(relative):
    p = safe_relative(relative)
    return (str(p) in ("dataset.json", "metadata.json", "scene.json", "points.npy") or
            (len(p.parts) == 2 and p.parts[0] == "camera" and p.suffix == ".json") or
            (len(p.parts) == 3 and p.parts[:2] == ("rgb", "2x") and p.suffix == ".png"))


def extract_scene(archive, destination):
    destination = Path(destination)
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if not n.startswith("__MACOSX/")]
        roots = [n[:-len("dataset.json")] for n in names if PurePosixPath(n).name == "dataset.json"]
        if len(roots) != 1:
            raise ValueError(f"Expected one dataset root in scene ZIP, found {roots}")
        prefix = roots[0]
        written = set()
        for info in z.infolist():
            safe_relative(info.filename)
            if not info.filename.startswith(prefix) or info.is_dir():
                continue
            relative = info.filename[len(prefix):]
            if not selected(relative):
                continue
            if relative in written or ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError("Duplicate or symlink ZIP member")
            written.add(relative)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out, 2**20)  # zipfile verifies CRC when consumed
    return written


def inspect_scene(source, key=None):
    import numpy as np
    from PIL import Image
    source = Path(source)
    if key is None:
        key = next(k for k,v in CAT.items() if v["folder"] == source.name)
    spec = CAT[key]
    dataset = json.loads((source / "dataset.json").read_text())
    metadata = json.loads((source / "metadata.json").read_text())
    scene = json.loads((source / "scene.json").read_text())
    ids = dataset["ids"]
    if len(ids) != len(set(ids)) or len(ids) < 16:
        raise ValueError("Invalid/too small HyperNeRF frame list")
    train, test = ids[::4], ids[2::4]  # EXACT pinned TimeFormer interp loader policy
    max_time = max(metadata[i]["time_id"] for i in train + test)
    min_time = min(metadata[i]["time_id"] for i in train + test)
    candidates = [i for i in ids[1::8] if min_time <= metadata[i]["time_id"] <= max_time]
    validation = [candidates[i] for i in np.linspace(0, len(candidates)-1, min(24, len(candidates)), dtype=int)]
    if not validation or set(train) & set(test) or set(validation) & set(train + test):
        raise ValueError("Train, validation and test must be disjoint and nonempty")
    points = np.load(source / "points.npy", allow_pickle=False)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Invalid initial point cloud")
    shapes = set()
    files = [source / n for n in ("dataset.json", "metadata.json", "scene.json", "points.npy")]
    for frame_id in ids:
        safe_relative(frame_id)
        if "/" in frame_id:
            raise ValueError("Unexpected nested frame ID")
        camera = source / "camera" / (frame_id + ".json")
        image = source / "rgb/2x" / (frame_id + ".png")
        calibration = json.loads(camera.read_text())
        with Image.open(image) as im:
            shapes.add(im.size)
            expected = tuple(round(v * .5) for v in calibration["image_size"])
            if im.size != expected:
                raise ValueError(f"Calibration/image scale mismatch: {frame_id}, {im.size}, {expected}")
        if not (float(calibration["focal_length"]) > 0):
            raise ValueError("Invalid focal length")
        files += [camera, image]
    if len(shapes) != 1 or float(scene["scale"]) <= 0 or max_time <= 0:
        raise ValueError("Unexpected HyperNeRF dimensions, scale or times")
    result = {"scene": spec["folder"], "key": key, "upstream_url": BASE + spec["folder"] + ".zip", "train_ids": train, "validation_ids": validation,
        "test_ids": test, "point_count": len(points), "image_size_2x": list(next(iter(shapes))),
        "time_normalization_max": max_time, "scene_center": scene["center"], "scene_scale": scene["scale"],
        "split_protocol": "pinned TimeFormer interp: ids[::4] train; ids[2::4] test; separate unused odd IDs for validation",
        "evaluation_scope": "interleaved held-out frames at supplied poses; camera and time both vary",
        "camera_model": "released TimeFormer pinhole loader; inherited distortion/principal-point approximation"}
    hashes = {p.relative_to(source).as_posix(): sha256(p) for p in files}
    result["dataset_sha256"] = fingerprint(hashes)
    times = [metadata[i]["time_id"] for i in train]
    inside = [i for i in test if min(times) < metadata[i]["time_id"] < max(times)]
    if (result["dataset_sha256"] != spec["dataset_sha256"] or
            [len(train), len(test), len(inside)] != [spec["train"], spec["n"], spec["interior"]]):
        raise IOError(f"{key} differs from the expected HyperNeRF release")
    result.update(train_count=len(train), test_count=len(test), interior_ids=inside,
                  width=spec["size"][0]//2, height=round(spec["size"][1]/2))
    return result

def camera_infos(source, ids, max_time):
    """Same pinhole camera math as readNerfiesCameras; explicit frame IDs."""
    import numpy as np
    from PIL import Image
    from scene.dataset_readers import CameraInfo
    from utils.camera_utils import camera_nerfies_from_JSON
    from utils.graphics_utils import focal2fov
    source = Path(source)
    meta = json.loads((source / "metadata.json").read_text())
    scene = json.loads((source / "scene.json").read_text())
    infos = []
    for index, frame_id in enumerate(ids):
        camera = camera_nerfies_from_JSON(str(source / "camera" / (frame_id + ".json")), .5)
        position = (camera["position"] - scene["center"]) * scene["scale"]
        rotation = camera["orientation"].T
        translation = -position @ rotation
        path = source / "rgb/2x" / (frame_id + ".png")
        with Image.open(path) as image:
            image = image.convert("RGB").copy()
        infos.append(CameraInfo(uid=index, R=rotation, T=translation,
            FovX=focal2fov(camera["focal_length"], image.width),
            FovY=focal2fov(camera["focal_length"], image.height),
            image=image, image_path=str(path), image_name=frame_id, width=image.width, height=image.height,
            fid=meta[frame_id]["time_id"] / max_time))
    return infos


def load_cameras(source, manifest, split, args):
    from utils.camera_utils import cameraList_from_camInfos
    ids = manifest[split + "_ids"]
    infos = camera_infos(source, ids, manifest["time_normalization_max"])
    args.data_device, args.load2gpu_on_the_fly = "cpu", True
    cams = cameraList_from_camInfos(infos, 1., args)
    if [c.image_name for c in cams] != ids:
        raise ValueError("Camera IDs and manifest disagree")
    if any((c.image_width,c.image_height) != (manifest["width"],manifest["height"]) for c in cams):
        raise ValueError("Inconsistent render resolution")
    return cams


def download(spec, destination):
    """Resume an interrupted archive and check its size and hash before extraction."""
    url = BASE + spec["folder"] + ".zip"
    size = spec["archive_bytes"]
    partial = destination.with_suffix(".zip.partial")
    if destination.exists():
        if destination.stat().st_size == size and sha256(destination) == spec["archive_sha256"]:
            return
        raise IOError(f"Unexpected local archive at {destination}. Move it aside and rerun.")
    for attempt in range(4):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset >= size:
                if offset == size and sha256(partial) == spec["archive_sha256"]:
                    partial.replace(destination)
                    return
                partial.unlink()
                offset = 0
            headers = {"User-Agent":"HyperNeRF-local-attention"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(url if attempt == 0 else url + "?download=1", headers=headers)
            with urllib.request.urlopen(req,timeout=100) as r:
                if r.status != 206:
                    offset = 0
                elif not r.headers.get("Content-Range","").startswith(f"bytes {offset}-"):
                    raise IOError("Unexpected download range")
                with partial.open("ab" if offset else "wb") as out:
                    last = time.monotonic()
                    while chunk := r.read(2**20):
                        out.write(chunk)
                        if time.monotonic() - last > 5:
                            print(spec["folder"], f"{out.tell()/1e6:.0f}/{size/1e6:.0f} MB", flush=True)
                            last = time.monotonic()
            if partial.stat().st_size != size:
                raise IOError("Incomplete download")
            if sha256(partial) != spec["archive_sha256"]:
                partial.unlink()
                raise IOError("Archive checksum mismatch")
            partial.replace(destination)
            return
        except (OSError, EOFError, IncompleteRead) as err:
            if attempt == 3:
                raise
            print("Retrying", spec["folder"], str(err)[:160], flush=True)
            time.sleep(2**attempt)


def fetch(key, cache):
    spec = CAT[key]
    check_drive(cache)
    parent = ROOT / "data" / "HyperNeRF"
    parent.mkdir(exist_ok=True, parents=True)
    source = parent / spec["folder"]
    zip_name = spec["folder"] + "-rgb2x.zip"
    saved = cache / zip_name
    receipt = saved.with_suffix(".receipt.json")
    compact = parent / zip_name
    upstream = parent / (spec["folder"] + ".zip")
    cached = saved.is_file() and receipt.is_file()
    if cached:
        record = read(receipt)
        if record["dataset_sha256"] != spec["dataset_sha256"]:
            raise IOError(f"Cache is from a different dataset: {saved}")
    if not source.exists():
        work = source.with_name(source.name + ".extracting")
        if work.exists():
            shutil.rmtree(work)
        work.mkdir()
        if cached:
            print("Restoring", saved, flush=True)
            if copy_verified(saved,compact) != record["cache_sha256"]:
                raise IOError(f"Damaged Drive cache. Move {saved} and its receipt aside and rerun.")
            chosen = compact
        else:
            print("Downloading",spec["folder"],flush=True)
            download(spec, upstream)
            chosen = upstream
        extract_scene(chosen, work)
        detail = inspect_scene(work, key)
        work.rename(source)
    else:
        detail = inspect_scene(source,key)
    if not cached:
        with zipfile.ZipFile(compact,"w",compression=zipfile.ZIP_STORED) as z:
            for file in sorted(source.rglob("*")):
                if file.is_file() and selected(file.relative_to(source).as_posix()):
                    z.write(file,file.relative_to(source))
        digest = copy_verified(compact,saved)
        dump(receipt,dict(cache_sha256=digest,dataset_sha256=detail["dataset_sha256"],
                          archive_sha256=spec["archive_sha256"],upstream_url=detail["upstream_url"]))
    dump(source / "scene_manifest.json",detail)
    # Only temporary downloads are removed after a verified extraction and backup.
    compact.unlink(missing_ok=True)
    upstream.unlink(missing_ok=True)
    print(key, "verified", detail["train_count"], "train,", detail["test_count"],
          "test,",len(detail["interior_ids"]),"strictly interior,",detail["point_count"],"points")
    return source


