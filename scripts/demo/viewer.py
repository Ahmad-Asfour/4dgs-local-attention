import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, EXTERNAL, sha256, check_external

WEIGHTS = ["point_cloud.ply", "deform.pth"]
FILES = WEIGHTS + ["model.json", "cameras.json"]


def read(path):
    return json.loads(path.read_text())


def export(checkpoint, storage, output):
    suite = checkpoint.parents[3]
    data = read(suite / "shared/dataset_manifest.json")
    recipe = read(suite / "shared/recipe.json")
    scene = recipe["scene"]
    key = "hand" if scene.startswith("interp_hand") else next(
        k for k, spec in read(ROOT / "scenes.json").items() if spec["folder"] == scene)
    spec = read(ROOT / "scenes.json")[key]
    hyper = spec["dataset"] == "HyperNeRF"
    manifest = read(checkpoint / "manifest.json")
    identity = manifest["identity"]
    variant = identity["experiment"]["variant"]
    if identity["iteration"] != 40000 or variant not in ("T","T+L"):
        raise ValueError("Choose a 40k T or T+L checkpoint")
    if identity["experiment"]["suite"] != read(suite / "shared/manifest.json")["identity"]:
        raise ValueError("Mismatched checkpoint and camera suite")
    for file in WEIGHTS:
        if sha256(checkpoint/file) != manifest["files"][file]["sha256"]:
            raise ValueError(f"Damaged checkpoint file {file}")
    cache = storage / "4DGS-data"
    name = spec["folder"]
    paths = [cache/"hyper-local-v1"/(name+"-rgb2x.zip")] if hyper else [
        cache/"local-scenes-v1"/(name+"-v1.zip"), cache/(name+"-rgb1x.zip")]
    if key == "hand":
        paths.append(cache/"hand-rgb2x.zip")
    archive = next((p for p in paths if p.is_file()), None)
    if archive is None:
        import scenes
        scenes.fetch(key,paths[0].parent)
        archive = paths[0]
    cameras = calibration(archive, spec, data)
    size = [v//2 if hyper else v for v in spec["size"]]
    model = dict(scene=key, variant=variant, iteration=40000, size=size,
                 points_initial=read(suite/"shared/initialization.json")["point_count"])
    output.parent.mkdir(parents=True,exist_ok=True)
    part = output.with_suffix(".partial")
    with zipfile.ZipFile(part,"w",zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for name in WEIGHTS:
            z.write(checkpoint/name,name)
        z.writestr("model.json",json.dumps(model))
        z.writestr("cameras.json",json.dumps(cameras))
    with zipfile.ZipFile(part) as z:
        if z.testzip():
            raise IOError("Export verification failed")
    part.replace(output)
    print(output,model,output.stat().st_size,"bytes")


def calibration(archive, spec, data=None):
    # Read only calibration. Do not include reference images or training data.
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp)/"data.zip"
        shutil.copyfile(archive, local)
        with zipfile.ZipFile(local) as z:
            prefix, = [n[:-len("dataset.json")] for n in z.namelist()
                       if n.endswith("dataset.json") and "__MACOSX" not in n]
            def get(file):
                return json.loads(z.read(prefix+file))
            if data is None:
                ids = get("dataset.json")["ids"]
                data = dict(train_ids=ids[::4], test_ids=ids[2::4])
            meta, space = get("metadata.json"), get("scene.json")
            last = max(meta[i]["time_id"] for i in data["train_ids"] + data["test_ids"])
            cameras = []
            for frame in data["test_ids"]:
                cam = get("camera/"+frame+".json")
                center = (np.asarray(cam["position"])-space["center"])*space["scale"]
                w,h = cam["image_size"]
                f = cam["focal_length"]
                cameras.append(dict(center=center.tolist(), axes=cam["orientation"],
                    fx=2*math.atan(w/(2*f)), fy=2*math.atan(h/(2*f)),
                    time=meta[frame]["time_id"]/last, frame=frame))
    cameras.sort(key=lambda c:(c["time"],c["frame"]))
    if len(cameras)!=spec["n"]:
        raise ValueError("Unexpected number of test views")
    return cameras


def prepare_hand(bundle, storage):
    from hypernerf import CAT, download
    spec = CAT["hand"]
    cache = bundle.parent / "hand-cameras.json"
    if not cache.exists():
        archives = [storage/"4DGS-data/hand-rgb2x.zip",
                    storage/"4DGS-data/hyper-local-v1/interp_hand-rgb2x.zip"]
        archive = next((a for a in archives if a.is_file()), None)
        if archive is None:
            archive = ROOT / "interp_hand.zip"
            print("Getting camera poses from the official HyperNeRF Hand archive", flush=True)
            download(spec, archive)
        cameras = calibration(archive, spec)
        part = cache.with_suffix(".partial")
        part.write_text(json.dumps(cameras, allow_nan=False))
        part.replace(cache)
    cameras = read(cache)
    if len(cameras) != spec["n"]:
        raise ValueError("Expected 433 Hand poses")
    with zipfile.ZipFile(bundle) as src, zipfile.ZipFile(ROOT/"current-scene.zip","w") as dst:
        info = json.loads(src.read("model.json"))
        for name in WEIGHTS:
            payload = src.read(name)
            if hashlib.sha256(payload).hexdigest() != info["sha256"][name]:
                raise ValueError("Damaged Hand file " + name)
            dst.writestr(name,payload)
        dst.writestr("model.json", json.dumps(info))
        dst.writestr("cameras.json", json.dumps(cameras))
    print("Prepared Hand with", len(cameras), "poses")


def pose(cam, yaw, pitch, zoom, distance):
    # Orbit around a point on the original optical axis. Rows are right, down, forward.
    axes = np.array(cam["axes"],dtype=float)
    center = np.array(cam["center"],dtype=float)
    y,p = np.radians([yaw,pitch])
    cy,sy,cp,sp = np.cos(y),np.sin(y),np.cos(p),np.sin(p)
    turn = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    tilt = np.array([[1,0,0],[0,cp,sp],[0,-sp,cp]])
    moved = tilt @ turn @ axes
    eye = center + distance*(axes[2]-moved[2])
    fovs = [2*math.atan(math.tan(cam[k]/2)/zoom) for k in ("fx","fy")]
    return moved.T, -moved @ eye, fovs


def serve(bundle):
    check_external()
    sys.path.insert(0,str(EXTERNAL))
    import torch
    from scene.cameras import Camera
    from paired import model, render_one, image
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(bundle) as z:
            for name in FILES:
                (root/name).write_bytes(z.read(name))
        info=read(root/"model.json")
        cameras=read(root/"cameras.json")
        trained=model(root)
    w,h=info["size"]
    xyz=trained[0].get_xyz
    blank=torch.zeros(3,h,w,device="cuda")
    print("READY",len(cameras),flush=True)
    with torch.no_grad():
        for line in sys.stdin:
            try:
                q=json.loads(line)
                cam=cameras[q["index"]]
                axis=xyz.new_tensor(cam["axes"][2])
                depths=(xyz-xyz.new_tensor(cam["center"])) @ axis
                positive=depths[depths>0]
                distance=float(positive.median()) if len(positive) else 1.
                R,T,fov=pose(cam,q["yaw"],q["pitch"],q["zoom"],distance*q["focus"])
                camera=Camera(0,R,T,*fov,blank,None,cam["frame"],0,
                              data_device="cuda",fid=q["time"])
                image(render_one(trained,camera).clamp(0,1)).save(ROOT/"preview.png")
                print("DONE",flush=True)
            except Exception as e:
                print("ERROR",str(e).replace("\n"," "),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("bundle",type=Path)
    cli.add_argument("--checkpoint",type=Path)
    cli.add_argument("--storage",type=Path)
    a=cli.parse_args()
    if a.bundle.name == "hand-weights.zip":
        prepare_hand(a.bundle, a.storage)
    elif a.checkpoint:
        export(a.checkpoint,a.storage,a.bundle)
    else:
        serve(a.bundle)
