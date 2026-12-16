import argparse, statistics, time, math
from pathlib import Path
import torch, numpy as np
from PIL import Image, ImageDraw
import imageio.v2 as imageio
from scenes import read, restore, load_cameras, inspect_scene
from common import check_external, sha256
from experiment import dump, check_drive, verify_bundle, seal_bundle, sync_bundle, archive_incomplete
from train_base import write_csv


def model(root):
    from scene import GaussianModel, DeformModel

    gs = GaussianModel(3)
    gs.load_ply(
        str(root / "point_cloud.ply"), og_number_points=read(root / "model.json")["points_initial"]
    )
    gs.active_sh_degree = 3
    net = DeformModel(False, False).deform
    net.load_state_dict(torch.load(root / "deform.pth", map_location="cpu", weights_only=True))
    return gs, net.eval()


def render_one(m, cam, t=None):
    from gaussian_renderer import render

    gs, net = m
    xyz = gs.get_xyz
    t = cam.fid if t is None else t
    changes = net(xyz.detach(), t.reshape(1, 1).expand(len(xyz), 1))
    pipe = argparse.Namespace(compute_cov3D_python=False, convert_SHs_python=False, debug=False)
    return render(cam, gs, pipe, xyz.new_zeros(3), *changes, False)["render"]


def rgb8(x):
    return (x * 255 + 0.5).clamp(0, 255).to(torch.uint8)


def image(x):
    return Image.fromarray(rgb8(x).permute(1, 2, 0).cpu().numpy())


def tile(pic, label):
    out = Image.new("RGB", (pic.width, pic.height + 26), "#152032")
    out.paste(pic, (0, 26))
    ImageDraw.Draw(out).text((11, 5), label, fill="white", font_size=15)
    return out


def panel(pics, cols):
    w, h = pics[0].size
    out = Image.new("RGB", (cols * w, math.ceil(len(pics) / cols) * h), "#152032")
    for i, pic in enumerate(pics):
        out.paste(pic, ((i % cols) * w, (i // cols) * h))
    return out


@torch.no_grad()
def benchmark(m, cams):
    for cam in cams:
        cam.load2device("cuda")

    def predict(cam):
        return render_one(m, cam)

    for i in range(20):
        predict(cams[i % len(cams)])
    torch.cuda.synchronize()
    measured = []
    for repeat in range(2):
        for i, c in enumerate(cams):
            start = time.perf_counter()
            predict(c)
            torch.cuda.synchronize()
            measured.append({"camera": i, "pass": repeat, "ms": (time.perf_counter() - start) * 1000})
    for cam in cams:
        cam.load2device("cpu")
    avg = statistics.mean(x["ms"] for x in measured)
    return dict(
        fps=1000 / avg,
        mean_ms=avg,
        median_ms=statistics.median(x["ms"] for x in measured),
        gpu=torch.cuda.get_device_name(),
        warmup=20,
        measured=len(measured),
        scope="resident inputs, base deformation + SH splatting, synchronized, no I/O or metrics",
    ), measured


def metrics(pred, gt, net, packed=None):
    from utils.loss_utils import ssim
    from utils.image_utils import psnr

    x, y = rgb8(pred).float()[None] / 255, rgb8(gt).float()[None] / 255
    x, y = x.contiguous(), y.contiguous()
    result = {
        "psnr": float(psnr(x, y).mean()),
        "ssim": float(ssim(x, y)),
        "lpips_vgg": float(net(x, y, normalize=True).item()),
        "lpips_vgg_release_01": float(net(x, y, normalize=False).item()),
    }
    if packed is not None:
        luminance = y[0, 0] * 0.2126 + y[0, 1] * 0.7152 + y[0, 2] * 0.0722
        roi = torch.from_numpy(np.unpackbits(packed).reshape(luminance.shape).astype(bool)).to(gt.device)
        err = (x[0] - y[0])[:, roi]
        idx = luminance[roi].topk(max(1, err.shape[1] // 20)).indices
        bright = err.abs().mean(0)[idx].mean()
        result.update(foreground_psnr=float(-10 * err.square().mean().clamp_min(1e-12).log10()),
                      foreground_mae=float(err.abs().mean()), bright5_mae=float(bright))
    return result


@torch.no_grad()
def evaluate(suite):
    check_external()
    runtime = read(suite / "runtime_paths.json")
    src, backup = Path(runtime["source"]), Path(runtime["backup"])
    check_drive(backup)
    data = inspect_scene(src)
    shared = verify_bundle(suite / "shared")["identity"]
    recipe = read(suite / "shared/recipe.json")
    assert data["dataset_sha256"] == read(suite / "shared/dataset_manifest.json")["dataset_sha256"]
    assert recipe["train"]["iterations"] == 40000 and recipe["purpose"] == "paired_40k"
    identity = dict(shared=shared)
    roots = {}
    for name in ("T", "T+L"):
        rel = Path("runs") / name.replace("+", "") / "checkpoints/iteration_00040000"
        root = suite / rel
        assert restore(
            root, backup / rel, dict(experiment=dict(suite=shared, variant=name), iteration=40000)
        )
        roots[name] = root
        identity[name] = sha256(root / "manifest.json")
    out = suite / "report"
    if restore(out, backup / "report", identity):
        print("Verified prior report", backup / "report")
        return
    import lpips

    archive_incomplete(out)
    out.mkdir()
    cams = load_cameras(src, data, "test", argparse.Namespace(resolution=recipe["train"]["resolution"]))
    models = {k: model(r) for k, r in roots.items()}
    n = len(cams)
    assert n == data["test_count"]
    net = lpips.LPIPS(net="vgg").cuda().eval()

    def writer(name):
        return imageio.get_writer(
            str(out / name),
            fps=30,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_params=["-threads", "2"],
            ffmpeg_log_level="error",
        )

    hyper = "interior_ids" in data
    interior = set(data.get("interior_ids", []))
    rows = []
    with writer("heldout.mp4") as vid:
        for i, c in enumerate(cams):
            c.load2device("cuda")
            gt = c.original_image[:3]
            row = dict(index=i, frame=c.image_name, time=float(c.fid))
            if hyper:
                row["strict_interior"] = c.image_name in interior
                packed = None
            else:
                mask = (
                    np.asarray(Image.open(src / "mask/1x" / (c.image_name + ".png.png")).convert("L")) < 128
                )
                assert mask.any()
                packed = np.packbits(mask)
            pics = [tile(image(gt), "Reference")]
            for name, m in models.items():
                pred = render_one(m, c).clamp(0, 1)
                vals = metrics(pred, gt, net, packed)
                assert all(math.isfinite(v) for v in vals.values())
                row.update({name + "_" + k: v for k, v in vals.items()})
                pics.append(tile(image(pred), name + "   %.2f dB" % vals["psnr"]))
            fields = list(vals)
            for k in fields:
                row["delta_" + k] = row["T+L_" + k] - row["T_" + k]
            rows.append(row)
            frame = panel(pics, 3)
            vid.append_data(np.asarray(frame))
            if i in [0, n // 4, n // 2, 3 * n // 4, n - 1]:
                frame.save(out / f"frame_{i:04d}.png")
            c.load2device("cpu")
            if i % 100 == 0:
                print("Evaluated", i + 1, "of", n)
    write_csv(out / "paired_frames.csv", rows)
    c = cams[0]
    c.load2device("cuda")
    with writer("fixed_camera.mp4") as vid:
        for t in np.linspace(rows[0]["time"], rows[-1]["time"], 150):
            vid.append_data(
                np.asarray(
                    panel(
                        [
                            tile(image(render_one(m, c, c.fid.new_tensor([float(t)]))), k)
                            for k, m in models.items()
                        ],
                        2,
                    )
                )
            )
    c.load2device("cpu")
    del net
    results = []
    for k, r in roots.items():
        timing, raw = benchmark(models[k], cams)
        write_csv(out / (k + "_times.csv"), raw)
        stats = read(r / "training_summary.json")
        results.append(
            dict(
                scene=data["scene"],
                seed=recipe["seed"],
                variant=k,
                frames=n, width=data["width"], height=data["height"],
                **{a: statistics.mean(row[k + "_" + a] for row in rows) for a in fields},
                gaussians=len(models[k][0].get_xyz),
                fps=timing["fps"],
                gpu=timing["gpu"],
                compute_min=stats["training_compute_wall_seconds"] / 60,
                peak_GiB=stats["peak_train_allocated_bytes"] / 2**30,
                deployed_MiB=sum((r / f).stat().st_size for f in ("point_cloud.ply", "deform.pth"))
                / 2**20,
            )
        )
        dump(out / (k + "_timing.json"), timing)
    write_csv(out / "models.csv", results)
    diff = {}
    for k in fields:
        a = np.array([r["delta_" + k] for r in rows])
        wins = (a > 0) if k in ("psnr", "ssim", "foreground_psnr") else (a < 0)
        diff[k] = dict(mean=float(a.mean()), median=float(np.median(a)), wins=int(wins.sum()), frames=n)
    dump(out / "deltas.json", diff)
    if hyper:
        inside = [row for row in rows if row["strict_interior"]]
        assert len(inside) == len(interior) > 0
        summary = []
        for subset, examples in [("all", rows), ("strict_interior", inside)]:
            for metric in fields:
                a = np.asarray([v["delta_"+metric] for v in examples])
                better = a > 0 if metric in ("psnr","ssim") else a < 0
                summary.append(dict(scene=data["key"], seed=recipe["seed"], subset=subset,
                    frames=len(examples), metric=metric, T=statistics.mean(v["T_"+metric] for v in examples),
                    TL=statistics.mean(v["T+L_"+metric] for v in examples), delta=float(a.mean()),
                    median_delta=float(np.median(a)), wins=int(better.sum())))
        write_csv(out / "by_split.csv",summary)
        dump(
            out / "protocol.json",
            dict(
                scene=data["key"], seed=recipe["seed"], dataset_sha256=data["dataset_sha256"],
                split="HyperNeRF interp, TimeFormer train ids[::4], test ids[2::4], supplied poses",
                strict_interior="test time strictly inside the training time range",
                interior_count=len(inside), excluded_ids=[r["frame"] for r in rows if not r["strict_interior"]],
                size=[data["width"], data["height"]],
                metrics="round to RGB8, VGG normalize=True, separate release score",
                identity=identity,
            ),
        )
    else:
        dump(
            out / "protocol.json",
            dict(
                split="right camera, native resolution, all paired times",
                metrics="round to RGB8, VGG normalize=True, separate release score",
                mask="official dark pixels, may include hands",
                identity=identity,
            ),
        )
    seal_bundle(out, identity)
    sync_bundle(out, backup / "report")
    print("Verified on Drive", backup / "report", diff["psnr"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("suite", type=Path)
    evaluate(cli.parse_args().suite)
