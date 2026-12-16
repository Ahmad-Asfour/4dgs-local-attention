import argparse
from pathlib import Path
import random
import shutil
import sys
import zipfile
from common import ROOT, EXTERNAL, PIN, check_external, sha256
from experiment import (
    dump,
    fingerprint,
    check_drive,
    seal_bundle,
    verify_bundle,
    sync_bundle,
    seed_all,
    save_torch,
    capture_gaussians,
    capture_rng,
    source_hashes,
    environment,
    archive_incomplete,
)


def make_schedule(count, iterations, batch, seed):
    import numpy as np

    if count < batch:
        raise ValueError("Not enough training cameras for batch")
    rng = random.Random(seed + 193)
    rows, intervals, stack = [], [], []
    for _ in range(iterations):
        if len(stack) < batch:
            stack = list(range(count))
        intervals.append(1 / len(stack))
        rows.append([stack.pop(rng.randrange(len(stack))) for _ in range(batch)])
    noises = np.random.RandomState(seed + 194).normal(size=(iterations, batch, 2)).astype(np.float32)
    return np.asarray(rows, dtype=np.int32), np.asarray(intervals, dtype=np.float32), noises


def build_recipe(iterations, batch, resolution, seed, smoke):
    from arguments import ModelParams, OptimizationParams, PipelineParams

    parser = argparse.ArgumentParser()
    ModelParams(parser)
    OptimizationParams(parser)
    PipelineParams(parser)
    args = parser.parse_args([])
    args.source_path = "assigned_at_runtime"
    args.model_path = "assigned_at_runtime"
    args.eval = True
    args.is_blender = False
    args.resolution = resolution
    args.data_device = "cpu"
    args.load2gpu_on_the_fly = True
    args.iterations = 200 if smoke else iterations
    args.batch = batch
    args.n_layer = 4
    args.weight_t = 0.8
    args.weight_reg = 0.0001
    args.quiet = False
    args.detect_anomaly = False
    if smoke:
        args.warm_up = 50
        args.densify_from_iter = 50
        args.densify_until_iter = 150
        args.densification_interval = 50
    interval = 100 if smoke else 5000
    checkpoints = sorted(set(list(range(interval, args.iterations + 1, interval)) + [args.iterations]))
    if args.iterations <= args.warm_up or args.iterations % 10 or batch < 2:
        raise ValueError("Need batch >=2 and iterations a multiple of 10 above warm-up")
    return {
        "schema": 1,
        "scene": "assigned_at_runtime",
        "seed": seed,
        "purpose": "smoke_only" if smoke else "paired_40k",
        "train": vars(args),
        "checkpoint_iterations": checkpoints,
        "validation_iterations": [],
        "runtime": {
            "sdpa_backend": "MATH",
            "deformation_activation_checkpointing": True,
            "profile_every": 101,
            "require_backup": True,
        },
        "local": {
            "neighbors": 16,
            "heads": 4,
            "query_chunk": 2048,
            "refresh_every": 50,
            "checkpoint_chunks": True,
            "knn_workers": 1,
        },
        "method": "TimeFormer T and T+L from shared initialization",
        "deployed_branch": "base only; all auxiliary modules removed",
        "training_compatibility": [
            "released base L1 + 0.8 auxiliary L1 + 0.0001 offset L1 after warm-up",
            "released LR schedules, last-camera densification stats, inactive opacity-reset and final-step policy retained",
            "GUI removed; CPU-resident images transferred for each batch and all returned after backward",
            "shared explicit camera and timestamp-noise schedules; same sampling policy with independent RNG",
            "checkpoints committed after the iteration; no held-out model selection",
            "activation checkpointing and MATH attention applied to the parent",
        ],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--suite", type=Path, required=True)
    p.add_argument("--backup", type=Path, required=True)
    p.add_argument("--iterations", type=int, default=40000)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--resolution", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    cli = p.parse_args()
    check_external()
    check_drive(cli.backup)
    sys.path[:0] = [str(ROOT), str(EXTERNAL)]
    import numpy as np
    import torch
    from scenes import inspect_scene
    from scene import Scene, GaussianModel, DeformModel
    from TimeFormer import TimeFormer
    from scenes import data_view

    if not torch.cuda.is_available() or torch.__version__.split("+")[0] != "2.5.1":
        raise RuntimeError("Use the notebook's NVIDIA / PyTorch 2.5.1 environment")
    recipe = build_recipe(cli.iterations, cli.batch, cli.resolution, cli.seed, cli.smoke)
    manifest = inspect_scene(cli.source)
    recipe["scene"] = manifest["scene"]
    hyper = "interior_ids" in manifest
    assert cli.resolution == (2 if hyper else 1)
    recipe["dataset"] = "HyperNeRF" if hyper else "NeRF-DS"
    recipe["image_size"] = [manifest["width"], manifest["height"]]
    identity = fingerprint(
        {
            "recipe": recipe,
            "dataset": manifest["dataset_sha256"],
            "source": source_hashes(),
            "upstream": PIN,
        }
    )
    shared, saved = cli.suite / "shared", cli.backup / "shared"
    cli.suite.mkdir(parents=True, exist_ok=True)
    if (saved / "manifest.json").exists() and not (shared / "manifest.json").exists():
        archive_incomplete(shared)
        sync_bundle(saved, shared)
        print("Restored matching initialization and schedules from Drive")
    if (shared / "manifest.json").exists():
        verify_bundle(shared, identity)
        sync_bundle(shared, saved)
        dump(
            cli.suite / "runtime_paths.json",
            {"source": str(cli.source.resolve()), "backup": str(cli.backup.resolve())},
        )
        print("Verified existing suite; initialization unchanged:", cli.suite)
        return
    archive_incomplete(shared)
    shared.mkdir(parents=True)
    seed_all(cli.seed)
    args = argparse.Namespace(**recipe["train"])
    initial_work = cli.suite / "work" / "initial"
    view = data_view(cli.source, initial_work / recipe["dataset"] / recipe["scene"])
    # A previous interrupted prepare may have generated a PLY under this work
    # directory. Rebuild it using this seed, never reuse an unverified cloud.
    (view / "points3d.ply").unlink(missing_ok=True)
    args.source_path, args.model_path = str(view.resolve()), str(initial_work / "model")
    Path(args.model_path).mkdir(parents=True, exist_ok=True)
    gaussians = GaussianModel(args.sh_degree)
    deform = DeformModel(args.is_blender, args.is_6dof)
    deform.train_setting(args)
    aux = TimeFormer(input_dims=4, multires=4, nhead=4, hidden_dims=36, num_layer=args.n_layer).cuda()
    aux.train_setting(args)
    scene = Scene(args, gaussians, shuffle=False)
    gaussians.training_setup(args)
    if any((c.image_width, c.image_height) != tuple(recipe["image_size"])
           for c in scene.getTrainCameras() + scene.getTestCameras()):
        raise RuntimeError("Unexpected training camera dimensions")
    assert [c.image_name for c in scene.getTrainCameras()] == manifest["train_ids"]
    assert [c.image_name for c in scene.getTestCameras()] == manifest["test_ids"]
    state = {
        "gaussians": capture_gaussians(gaussians),
        "deform": deform.deform.state_dict(),
        "deform_optimizer": deform.optimizer.state_dict(),
        "auxiliary": aux.state_dict(),
        "auxiliary_optimizer": aux.optimizer.state_dict(),
        "rng": capture_rng(),
        "scene_extent": float(scene.cameras_extent),
        "canonical_center": gaussians.get_xyz.detach().mean(0),
    }
    save_torch(shared / "initial_state.pt", state)
    shutil.copy2(Path(args.model_path) / "input.ply", shared / "input.ply")
    schedule, intervals, noises = make_schedule(
        len(manifest["train_ids"]), args.iterations, args.batch, cli.seed
    )
    np.save(shared / "camera_schedule.npy", schedule)
    np.save(shared / "time_intervals.npy", intervals)
    np.save(shared / "timestamp_noise.npy", noises)
    dump(shared / "recipe.json", recipe)
    dump(shared / "dataset_manifest.json", manifest)
    dump(shared / "environment.json", environment())
    dump(
        shared / "initialization.json",
        {
            "identity": identity,
            "point_count": len(gaussians.get_xyz),
            "input_ply_sha256": sha256(shared / "input.ply"),
            "model_state_sha256": sha256(shared / "initial_state.pt"),
            "camera_schedule_sha256": sha256(shared / "camera_schedule.npy"),
            "timeformer_commit": PIN,
            "source_hashes": source_hashes(),
        },
    )
    with zipfile.ZipFile(shared / "source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT / "run.py", "run.py")
        z.write(ROOT / "scenes.json", "scenes.json")
        for directory in ("scripts", "extensions", "tests", "docs"):
            for f in sorted((ROOT / directory).rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    z.write(f, f.relative_to(ROOT))
        if (ROOT / "README.md").is_file():
            z.write(ROOT / "README.md", "README.md")
    seal_bundle(shared, identity)
    sync_bundle(shared, saved)
    dump(
        cli.suite / "runtime_paths.json",
        {"source": str(cli.source.resolve()), "backup": str(cli.backup.resolve())},
    )
    print(
        "VERIFIED ON DRIVE: shared initialization, input PLY, frame schedule, data hashes and source:",
        saved,
    )


if __name__ == "__main__":
    main()
